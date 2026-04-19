"""Parse ATLAS Interactive exports into standardised susceptibility records.

ATLAS Interactive (atlas-surveillance.com) exports Excel files with a specific
structure per species query:
  - Rows 1-2: title header ("Percentage Susceptibility", report date)
  - Row 4: column headers (Antibacterial, N, Susc., Int., Res., breakpoints)
  - Rows 5+: antibiotic susceptibility data (until a blank row)
  - Below: metadata sections (Species, Year, Country, Specimen Source, etc.)

The species is extracted from the metadata section. Year breakdown is extracted
to weight priors. Each file represents one species query from the ATLAS site.

Output schema (per row):
    year, region, pathogen, drug, n_tested, n_susceptible, pct_susceptible
"""

from pathlib import Path

import pandas as pd

# ATLAS drug names → our canonical names
_DRUG_NORMALISATION = {
    "Amoxy/clav": "amoxicillin_clavulanate",
    "Amoxycillin clavulanate": "amoxicillin_clavulanate",
    "Amoxicillin clavulanate": "amoxicillin_clavulanate",
    "Amoxicillin-clavulanate": "amoxicillin_clavulanate",
    "Amoxicillin/Clavulanate": "amoxicillin_clavulanate",
    "Ceftriaxone": "ceftriaxone",
    "Pip/taz": "piperacillin_tazobactam",
    "Piperacillin tazobactam": "piperacillin_tazobactam",
    "Piperacillin-tazobactam": "piperacillin_tazobactam",
    "Piperacillin/Tazobactam": "piperacillin_tazobactam",
    "Meropenem": "meropenem",
    "Vancomycin": "vancomycin",
    "Ciprofloxacin": "ciprofloxacin",
    "Levofloxacin": "levofloxacin",
    "Gentamicin": "gentamicin",
    "Amikacin": "amikacin",
    "Ampicillin": "ampicillin",
    "Ampicillin sulbactam": "ampicillin_sulbactam",
    "Aztreonam": "aztreonam",
    "Aztreonam avibactam": "aztreonam_avibactam",
    "Cefepime": "cefepime",
    "Cefiderocol": "cefiderocol",
    "Ceftaroline": "ceftaroline",
    "Ceftazidime": "ceftazidime",
    "Ceftazidime avibactam": "ceftazidime_avibactam",
    "Ceftibuten": "ceftibuten",
    "Ceftolozane tazobactam": "ceftolozane_tazobactam",
    "Colistin": "colistin",
    "Imipenem": "imipenem",
    "Meropenem vaborbactam": "meropenem_vaborbactam",
    "Tigecycline": "tigecycline",
    "Trimethoprim sulfa": "trimethoprim_sulfa",
    "Clindamycin": "clindamycin",
    "Daptomycin": "daptomycin",
    "Erythromycin": "erythromycin",
    "Linezolid": "linezolid",
    "Oxacillin": "oxacillin",
    "Teicoplanin": "teicoplanin",
    "Penicillin": "penicillin",
    "Clarithromycin": "clarithromycin",
    "Azithromycin": "azithromycin",
    "Moxifloxacin": "moxifloxacin",
    "Cefoperazone/sulbactam": "cefoperazone_sulbactam",
}

# ATLAS species names → our canonical names
_SPECIES_NORMALISATION = {
    "Escherichia coli": "Escherichia coli",
    "Staphylococcus aureus": "Staphylococcus aureus",
    "Streptococcus pneumoniae": "Streptococcus pneumoniae",
    "Klebsiella pneumoniae": "Klebsiella pneumoniae",
    "Pseudomonas aeruginosa": "Pseudomonas aeruginosa",
}

# Antibiotics in scope for this project
IN_SCOPE_DRUGS = {
    "amoxicillin_clavulanate",
    "ceftriaxone",
    "ceftazidime",  # proxy for ceftriaxone where ceftriaxone not tested
    "piperacillin_tazobactam",
    "meropenem",
    "vancomycin",
    "ciprofloxacin",
    "levofloxacin",  # proxy for ciprofloxacin if needed
    "gentamicin",
}

IN_SCOPE_SPECIES = set(_SPECIES_NORMALISATION.values())


def _normalise_drug(name: str) -> str:
    """Normalise antibiotic name to canonical form."""
    name = name.strip()
    return _DRUG_NORMALISATION.get(name, name.lower().replace(" ", "_").replace("-", "_").replace("/", "_"))


def _normalise_species(name: str) -> str:
    """Normalise species name."""
    name = name.strip()
    return _SPECIES_NORMALISATION.get(name, name)


def _extract_species_from_metadata(raw_df: pd.DataFrame) -> str:
    """Extract species name from the metadata section of an ATLAS export."""
    for i, row in raw_df.iterrows():
        val = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        if val == "Species":
            # Next row with data after "Species" header row contains the species
            for j in range(i + 1, min(i + 5, len(raw_df))):
                next_row = raw_df.iloc[j]
                # Skip the sub-header row ("Species | Frequency | ...")
                cell = str(next_row.iloc[0]).strip() if pd.notna(next_row.iloc[0]) else ""
                if cell and cell != "Species" and "Frequency" not in cell:
                    return _normalise_species(cell)
    return "Unknown"


def _extract_year_breakdown(raw_df: pd.DataFrame) -> list[dict]:
    """Extract year distribution from the metadata section."""
    years = []
    in_year_section = False
    for i, row in raw_df.iterrows():
        val = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        if val == "Year":
            in_year_section = True
            continue
        if in_year_section:
            # Skip the sub-header row
            if "Frequency" in val or "Year" in val:
                continue
            # Empty row ends the section
            if not val:
                break
            try:
                year = int(float(val))
                freq = int(float(row.iloc[1])) if pd.notna(row.iloc[1]) else 0
                years.append({"year": year, "n_isolates": freq})
            except (ValueError, TypeError):
                break
    return years


def _extract_country_breakdown(raw_df: pd.DataFrame) -> list[dict]:
    """Extract country distribution from the metadata section."""
    countries = []
    in_country_section = False
    for i, row in raw_df.iterrows():
        val = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        if val == "Country":
            in_country_section = True
            continue
        if in_country_section:
            if "Frequency" in val or "Country" in val:
                continue
            if not val:
                break
            try:
                freq = int(float(row.iloc[1])) if pd.notna(row.iloc[1]) else 0
                countries.append({"country": val, "n_isolates": freq})
            except (ValueError, TypeError):
                break
    return countries


def parse_atlas_excel(filepath: Path) -> pd.DataFrame:
    """Parse a single ATLAS Interactive Excel export.

    Each file contains data for one species, with susceptibility data in the
    top section and metadata (species, year, country) below.

    Returns:
        DataFrame with columns:
            region, pathogen, drug, n_tested, n_susceptible, pct_susceptible,
            pct_intermediate, pct_resistant
    """
    raw_df = pd.read_excel(filepath, header=None)

    # Extract species from metadata section
    pathogen = _extract_species_from_metadata(raw_df)

    # Extract year breakdown for reference
    years = _extract_year_breakdown(raw_df)
    year_min = min(y["year"] for y in years) if years else None
    year_max = max(y["year"] for y in years) if years else None

    # Find the header row (contains "Antibacterial" or "N" + "Susc.")
    header_row = None
    for i, row in raw_df.iterrows():
        val = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
        if val in ("Antibacterial", "Antimicrobial"):
            header_row = i
            break

    if header_row is None:
        raise ValueError(f"Could not find header row in {filepath}")

    # Parse susceptibility table
    rows = []
    for i in range(header_row + 1, len(raw_df)):
        row = raw_df.iloc[i]
        drug_name = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""

        # Empty drug name = end of susceptibility table
        if not drug_name:
            break

        # Skip disclaimer rows
        if drug_name.startswith("In vitro") or drug_name.startswith("Table cells") or drug_name.startswith("CLSI"):
            break

        n_tested = pd.to_numeric(row.iloc[1], errors="coerce")
        pct_susc = pd.to_numeric(row.iloc[2], errors="coerce")
        pct_int = pd.to_numeric(row.iloc[3], errors="coerce")
        pct_res = pd.to_numeric(row.iloc[4], errors="coerce")

        if pd.isna(n_tested) or pd.isna(pct_susc):
            continue

        n_susceptible = round(pct_susc / 100 * n_tested)

        rows.append({
            "pathogen": pathogen,
            "drug": _normalise_drug(drug_name),
            "drug_original": drug_name,
            "n_tested": int(n_tested),
            "n_susceptible": int(n_susceptible),
            "pct_susceptible": float(pct_susc),
            "pct_intermediate": float(pct_int) if pd.notna(pct_int) else None,
            "pct_resistant": float(pct_res) if pd.notna(pct_res) else None,
            "region": "Oceania",
            "year_min": year_min,
            "year_max": year_max,
            "source_file": filepath.name,
        })

    if not rows:
        raise ValueError(f"No susceptibility data found in {filepath}")

    return pd.DataFrame(rows)


def parse_atlas_csv(
    filepath: Path,
    region_override: str | None = None,
) -> pd.DataFrame:
    """Parse a single ATLAS Interactive CSV export (legacy tabular format)."""
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(filepath, sep=sep, encoding="utf-8-sig")
            if len(df.columns) > 1:
                break
        except Exception:
            continue
    else:
        raise ValueError(f"Could not parse {filepath} with any common delimiter")

    # Rename columns
    col_aliases = {
        "Species": "pathogen", "Organism": "pathogen",
        "Antibiotic": "drug", "Antimicrobial": "drug",
        "Region": "region", "Country": "region",
        "Year": "year",
        "Number of Isolates": "n_tested", "N": "n_tested",
        "% Susceptible": "pct_susceptible", "Susc.": "pct_susceptible",
    }
    df = df.rename(columns={k: v for k, v in col_aliases.items() if k in df.columns})

    if "drug" in df.columns:
        df["drug"] = df["drug"].apply(_normalise_drug)
    if "pathogen" in df.columns:
        df["pathogen"] = df["pathogen"].apply(_normalise_species)

    if region_override:
        df["region"] = region_override
    elif "region" not in df.columns:
        df["region"] = "Unknown"

    df["n_tested"] = pd.to_numeric(df.get("n_tested"), errors="coerce")
    df["pct_susceptible"] = pd.to_numeric(df.get("pct_susceptible"), errors="coerce")

    if "n_susceptible" not in df.columns and "pct_susceptible" in df.columns and "n_tested" in df.columns:
        df["n_susceptible"] = (df["pct_susceptible"] / 100 * df["n_tested"]).round().astype("Int64")

    if "source" not in df.columns:
        df["source"] = "All"

    output_cols = ["year", "region", "pathogen", "drug", "source", "n_tested", "n_susceptible", "pct_susceptible"]
    available = [c for c in output_cols if c in df.columns]
    df = df[available].copy()

    critical = [c for c in ["pathogen", "drug", "n_tested", "pct_susceptible"] if c in df.columns]
    df = df.dropna(subset=critical)

    return df


def parse_atlas_file(filepath: Path, region_override: str | None = None) -> pd.DataFrame:
    """Auto-detect format and parse an ATLAS export (Excel or CSV)."""
    filepath = Path(filepath)
    if filepath.suffix in (".xlsx", ".xls"):
        return parse_atlas_excel(filepath)
    else:
        return parse_atlas_csv(filepath, region_override=region_override)


def parse_atlas_directory(
    directory: Path,
    region_override: str = "Oceania",
    filter_in_scope: bool = True,
) -> pd.DataFrame:
    """Parse all ATLAS files (CSV or Excel) in a directory.

    Args:
        directory: Path to directory containing ATLAS exports.
        region_override: Default region if not in the file.
        filter_in_scope: If True, keep only in-scope drugs and species.

    Returns:
        Combined DataFrame of all parsed files.
    """
    frames = []
    data_files = sorted(
        list(directory.glob("*.csv"))
        + list(directory.glob("*.xlsx"))
        + list(directory.glob("*.xls"))
    )

    # Exclude snapshot date files
    data_files = [f for f in data_files if "SNAPSHOT" not in f.name.upper()]

    if not data_files:
        raise FileNotFoundError(f"No CSV/Excel files found in {directory}")

    for f in data_files:
        try:
            df = parse_atlas_file(f, region_override=region_override)
            if "source_file" not in df.columns:
                df["source_file"] = f.name
            frames.append(df)
        except Exception as e:
            print(f"Warning: could not parse {f.name}: {e}")

    if not frames:
        raise ValueError("No files could be parsed")

    combined = pd.concat(frames, ignore_index=True)

    if filter_in_scope:
        if "drug" in combined.columns:
            combined = combined[combined["drug"].isin(IN_SCOPE_DRUGS)]
        if "pathogen" in combined.columns:
            combined = combined[combined["pathogen"].isin(IN_SCOPE_SPECIES)]

    return combined


def summarise_for_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate parsed ATLAS data into per-pathogen-drug summaries.

    Returns:
        DataFrame with columns:
            pathogen, drug, n_tested_total, n_susceptible_total,
            mu_atlas, year_min, year_max
    """
    # Use n_tested and n_susceptible directly (already aggregated across years
    # in the ATLAS export format — each row is the total across the query period)
    grouped = df.groupby(["pathogen", "drug"]).agg(
        n_tested_total=("n_tested", "sum"),
        n_susceptible_total=("n_susceptible", "sum"),
    ).reset_index()

    # Year range from metadata if available
    if "year_min" in df.columns:
        year_info = df.groupby(["pathogen", "drug"]).agg(
            year_min=("year_min", "min"),
            year_max=("year_max", "max"),
        ).reset_index()
        grouped = grouped.merge(year_info, on=["pathogen", "drug"], how="left")
    elif "year" in df.columns:
        year_info = df.groupby(["pathogen", "drug"]).agg(
            year_min=("year", "min"),
            year_max=("year", "max"),
        ).reset_index()
        grouped = grouped.merge(year_info, on=["pathogen", "drug"], how="left")

    grouped["mu_atlas"] = grouped["n_susceptible_total"] / grouped["n_tested_total"]

    if "year_min" in grouped.columns and "year_max" in grouped.columns:
        grouped["year_range"] = grouped["year_min"].astype(str) + "-" + grouped["year_max"].astype(str)
    else:
        grouped["year_range"] = "unknown"

    return grouped


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_atlas.py <path_to_atlas_directory_or_file>")
        sys.exit(1)

    target = Path(sys.argv[1])
    if target.is_file():
        df = parse_atlas_file(target)
        print(f"Parsed {len(df)} rows from {target.name}")
    else:
        df = parse_atlas_directory(target)
        print(f"Parsed {len(df)} rows from {df['source_file'].nunique()} files")

    print(f"Pathogens: {sorted(df['pathogen'].unique())}")
    print(f"Drugs: {sorted(df['drug'].unique())}")
    print(f"\nAll data:")
    print(df[["pathogen", "drug", "n_tested", "pct_susceptible"]].to_string(index=False))
