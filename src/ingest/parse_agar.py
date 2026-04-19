"""Extract antibiogram data from AGAR (Australian Group on Antimicrobial Resistance) summaries.

AGAR publishes surveillance data through several programs:
- AGAR Enterobacterales Survey (E. coli, Klebsiella)
- AGAR Staphylococcus aureus Survey
- AGAR Pneumococcal Survey (S. pneumoniae)
- AGAR Pseudomonas Survey

These are typically published as PDF reports or tables on agargroup.org.au.
Like NSW Health reports, they require manual transcription into CSV.

Expected input CSV format (manually transcribed):
    pathogen, drug, year, n_tested, pct_susceptible, agar_program

Output: standardised DataFrame for Australian upweighting of ATLAS priors.
"""

from pathlib import Path

import pandas as pd

_AGAR_DRUG_NORMALISATION = {
    "Amoxycillin-clavulanate": "amoxicillin_clavulanate",
    "Amoxicillin-clavulanate": "amoxicillin_clavulanate",
    "Ceftriaxone": "ceftriaxone",
    "Cefotaxime": "ceftriaxone",
    "Piperacillin-tazobactam": "piperacillin_tazobactam",
    "Meropenem": "meropenem",
    "Vancomycin": "vancomycin",
    "Ciprofloxacin": "ciprofloxacin",
    "Gentamicin": "gentamicin",
}

_AGAR_SPECIES_NORMALISATION = {
    "E. coli": "Escherichia coli",
    "Escherichia coli": "Escherichia coli",
    "S. aureus": "Staphylococcus aureus",
    "Staphylococcus aureus": "Staphylococcus aureus",
    "S. pneumoniae": "Streptococcus pneumoniae",
    "Streptococcus pneumoniae": "Streptococcus pneumoniae",
    "K. pneumoniae": "Klebsiella pneumoniae",
    "Klebsiella pneumoniae": "Klebsiella pneumoniae",
    "P. aeruginosa": "Pseudomonas aeruginosa",
    "Pseudomonas aeruginosa": "Pseudomonas aeruginosa",
}


def parse_agar_csv(filepath: Path) -> pd.DataFrame:
    """Parse a manually transcribed AGAR summary CSV.

    Expected columns: pathogen, drug, year, n_tested, pct_susceptible
    Optional: agar_program
    """
    df = pd.read_csv(filepath, encoding="utf-8-sig")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    if "pathogen" in df.columns:
        df["pathogen"] = df["pathogen"].map(
            lambda x: _AGAR_SPECIES_NORMALISATION.get(x, x)
        )
    if "drug" in df.columns:
        df["drug"] = df["drug"].map(
            lambda x: _AGAR_DRUG_NORMALISATION.get(x, x.lower().replace(" ", "_").replace("-", "_"))
        )

    df["n_tested"] = pd.to_numeric(df.get("n_tested"), errors="coerce")
    df["pct_susceptible"] = pd.to_numeric(df.get("pct_susceptible"), errors="coerce")

    if "n_susceptible" not in df.columns:
        df["n_susceptible"] = (df["pct_susceptible"] / 100 * df["n_tested"]).round().astype("Int64")

    df["region"] = "Australia"
    df["source"] = df.get("agar_program", "AGAR")

    return df


def parse_agar_directory(directory: Path) -> pd.DataFrame:
    """Parse all AGAR CSVs in a directory."""
    frames = []
    for f in sorted(directory.glob("*.csv")):
        try:
            df = parse_agar_csv(f)
            df["source_file"] = f.name
            frames.append(df)
        except Exception as e:
            print(f"Warning: could not parse {f.name}: {e}")

    if not frames:
        raise FileNotFoundError(f"No parseable CSV files in {directory}")

    return pd.concat(frames, ignore_index=True)


def summarise_agar(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate AGAR data to per-pathogen-drug Australian susceptibility estimates."""
    grouped = df.groupby(["pathogen", "drug"]).agg(
        n_tested_total=("n_tested", "sum"),
        n_susceptible_total=("n_susceptible", "sum"),
        year_min=("year", "min"),
        year_max=("year", "max"),
    ).reset_index()

    grouped["mu_aus"] = grouped["n_susceptible_total"] / grouped["n_tested_total"]
    grouped["year_range"] = grouped["year_min"].astype(str) + "-" + grouped["year_max"].astype(str)
    grouped["source"] = "AGAR"

    return grouped


def combine_australian_sources(
    nsw_summary: pd.DataFrame | None = None,
    agar_summary: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine NSW Health and AGAR data into a single Australian estimate.

    Where both sources exist for a pathogen x drug combination,
    pool the isolates (sum n_tested and n_susceptible).
    """
    frames = []
    if nsw_summary is not None and not nsw_summary.empty:
        frames.append(nsw_summary[["pathogen", "drug", "n_tested_total", "n_susceptible_total"]])
    if agar_summary is not None and not agar_summary.empty:
        frames.append(agar_summary[["pathogen", "drug", "n_tested_total", "n_susceptible_total"]])

    if not frames:
        return pd.DataFrame(columns=["pathogen", "drug", "mu_aus", "n_tested_aus", "source"])

    combined = pd.concat(frames, ignore_index=True)
    pooled = combined.groupby(["pathogen", "drug"]).agg(
        n_tested_aus=("n_tested_total", "sum"),
        n_susceptible_aus=("n_susceptible_total", "sum"),
    ).reset_index()

    pooled["mu_aus"] = pooled["n_susceptible_aus"] / pooled["n_tested_aus"]

    sources = []
    if nsw_summary is not None and not nsw_summary.empty:
        sources.append("NSW")
    if agar_summary is not None and not agar_summary.empty:
        sources.append("AGAR")
    pooled["source"] = "+".join(sources)

    return pooled


# --- Template for manual transcription ---

AGAR_CSV_TEMPLATE = """pathogen,drug,year,n_tested,pct_susceptible,agar_program
E. coli,Ceftriaxone,2023,,,AGAR Enterobacterales
E. coli,Amoxycillin-clavulanate,2023,,,AGAR Enterobacterales
E. coli,Gentamicin,2023,,,AGAR Enterobacterales
E. coli,Ciprofloxacin,2023,,,AGAR Enterobacterales
E. coli,Piperacillin-tazobactam,2023,,,AGAR Enterobacterales
E. coli,Meropenem,2023,,,AGAR Enterobacterales
S. aureus,Vancomycin,2023,,,AGAR Staph aureus
S. pneumoniae,Ceftriaxone,2023,,,AGAR Pneumococcal
K. pneumoniae,Ceftriaxone,2023,,,AGAR Enterobacterales
K. pneumoniae,Meropenem,2023,,,AGAR Enterobacterales
P. aeruginosa,Piperacillin-tazobactam,2023,,,AGAR Pseudomonas
P. aeruginosa,Meropenem,2023,,,AGAR Pseudomonas
P. aeruginosa,Gentamicin,2023,,,AGAR Pseudomonas
P. aeruginosa,Ciprofloxacin,2023,,,AGAR Pseudomonas
"""


def write_template(output_path: Path) -> None:
    """Write a blank CSV template for manual transcription from AGAR reports."""
    output_path.write_text(AGAR_CSV_TEMPLATE)
    print(f"Template written to {output_path}")
    print("Fill in n_tested and pct_susceptible columns from the AGAR report.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python parse_agar.py template <output_path>")
        print("  python parse_agar.py parse <csv_directory>")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "template":
        write_template(Path(sys.argv[2]) if len(sys.argv) > 2 else Path("agar_template.csv"))
    elif cmd == "parse":
        df = parse_agar_directory(Path(sys.argv[2]))
        summary = summarise_agar(df)
        print(summary.to_string(index=False))
