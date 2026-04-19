"""Extract antibiogram data from NSW Health AMR surveillance reports.

NSW Health publishes annual AMR surveillance reports (PDF) via health.nsw.gov.au
and the Centre for Infectious Diseases and Microbiology (CIDM). These contain
antibiogram tables showing % susceptible per pathogen x antibiotic for NSW.

Since the reports are PDFs, extraction requires either:
1. Manual transcription into CSV (recommended for accuracy)
2. PDF table extraction (pdfplumber/tabula — fragile)

This module handles the standardised CSV format after manual transcription.

Expected input CSV format (manually transcribed from NSW Health reports):
    pathogen, drug, year, n_tested, pct_susceptible, report_source

Output: standardised DataFrame matching the ATLAS parser output schema.
"""

from pathlib import Path

import pandas as pd

# Drug name normalisation (NSW reports may use Australian generic names)
_NSW_DRUG_NORMALISATION = {
    "Amoxycillin-clavulanate": "amoxicillin_clavulanate",
    "Amoxicillin-clavulanate": "amoxicillin_clavulanate",
    "Amoxycillin/clavulanate": "amoxicillin_clavulanate",
    "Augmentin": "amoxicillin_clavulanate",
    "Ceftriaxone": "ceftriaxone",
    "Cefotaxime": "ceftriaxone",  # same CLSI breakpoints; proxy
    "Piperacillin-tazobactam": "piperacillin_tazobactam",
    "Piperacillin/tazobactam": "piperacillin_tazobactam",
    "Tazocin": "piperacillin_tazobactam",
    "Meropenem": "meropenem",
    "Vancomycin": "vancomycin",
    "Ciprofloxacin": "ciprofloxacin",
    "Norfloxacin": "ciprofloxacin",  # urinary fluoroquinolone proxy
    "Gentamicin": "gentamicin",
}

_NSW_SPECIES_NORMALISATION = {
    "E. coli": "Escherichia coli",
    "Escherichia coli": "Escherichia coli",
    "S. aureus": "Staphylococcus aureus",
    "Staphylococcus aureus": "Staphylococcus aureus",
    "MSSA": "Staphylococcus aureus",
    "S. pneumoniae": "Streptococcus pneumoniae",
    "Streptococcus pneumoniae": "Streptococcus pneumoniae",
    "K. pneumoniae": "Klebsiella pneumoniae",
    "Klebsiella pneumoniae": "Klebsiella pneumoniae",
    "P. aeruginosa": "Pseudomonas aeruginosa",
    "Pseudomonas aeruginosa": "Pseudomonas aeruginosa",
}


def parse_nsw_csv(filepath: Path) -> pd.DataFrame:
    """Parse a manually transcribed NSW Health antibiogram CSV.

    Expected columns: pathogen, drug, year, n_tested, pct_susceptible
    Optional: report_source, region, specimen_type
    """
    df = pd.read_csv(filepath, encoding="utf-8-sig")

    # Strip whitespace from all string columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Normalise names
    if "pathogen" in df.columns:
        df["pathogen"] = df["pathogen"].map(
            lambda x: _NSW_SPECIES_NORMALISATION.get(x, x)
        )
    if "drug" in df.columns:
        df["drug"] = df["drug"].map(
            lambda x: _NSW_DRUG_NORMALISATION.get(x, x.lower().replace(" ", "_").replace("-", "_"))
        )

    # Ensure numeric
    df["n_tested"] = pd.to_numeric(df.get("n_tested"), errors="coerce")
    df["pct_susceptible"] = pd.to_numeric(df.get("pct_susceptible"), errors="coerce")

    # Compute n_susceptible
    if "n_susceptible" not in df.columns:
        df["n_susceptible"] = (df["pct_susceptible"] / 100 * df["n_tested"]).round().astype("Int64")

    df["region"] = df.get("region", "NSW")
    if "region" not in df.columns:
        df["region"] = "NSW"

    df["source"] = df.get("report_source", "NSW Health AMR Report")

    return df


def parse_nsw_directory(directory: Path) -> pd.DataFrame:
    """Parse all NSW Health CSVs in a directory."""
    frames = []
    for f in sorted(directory.glob("*.csv")):
        try:
            df = parse_nsw_csv(f)
            df["source_file"] = f.name
            frames.append(df)
        except Exception as e:
            print(f"Warning: could not parse {f.name}: {e}")

    if not frames:
        raise FileNotFoundError(f"No parseable CSV files in {directory}")

    return pd.concat(frames, ignore_index=True)


def summarise_nsw(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate NSW data to per-pathogen-drug Australian susceptibility estimates."""
    grouped = df.groupby(["pathogen", "drug"]).agg(
        n_tested_total=("n_tested", "sum"),
        n_susceptible_total=("n_susceptible", "sum"),
        year_min=("year", "min"),
        year_max=("year", "max"),
    ).reset_index()

    grouped["mu_aus"] = grouped["n_susceptible_total"] / grouped["n_tested_total"]
    grouped["year_range"] = grouped["year_min"].astype(str) + "-" + grouped["year_max"].astype(str)
    grouped["source"] = "NSW Health"

    return grouped


# --- Template for manual transcription ---

NSW_CSV_TEMPLATE = """pathogen,drug,year,n_tested,pct_susceptible,report_source
E. coli,Ceftriaxone,2023,,,NSW Health AMR 2023
E. coli,Amoxycillin-clavulanate,2023,,,NSW Health AMR 2023
E. coli,Gentamicin,2023,,,NSW Health AMR 2023
E. coli,Ciprofloxacin,2023,,,NSW Health AMR 2023
E. coli,Piperacillin-tazobactam,2023,,,NSW Health AMR 2023
E. coli,Meropenem,2023,,,NSW Health AMR 2023
S. aureus,Vancomycin,2023,,,NSW Health AMR 2023
S. pneumoniae,Ceftriaxone,2023,,,NSW Health AMR 2023
K. pneumoniae,Ceftriaxone,2023,,,NSW Health AMR 2023
P. aeruginosa,Piperacillin-tazobactam,2023,,,NSW Health AMR 2023
P. aeruginosa,Meropenem,2023,,,NSW Health AMR 2023
P. aeruginosa,Gentamicin,2023,,,NSW Health AMR 2023
P. aeruginosa,Ciprofloxacin,2023,,,NSW Health AMR 2023
"""


def write_template(output_path: Path) -> None:
    """Write a blank CSV template for manual transcription from NSW reports."""
    output_path.write_text(NSW_CSV_TEMPLATE)
    print(f"Template written to {output_path}")
    print("Fill in n_tested and pct_susceptible columns from the NSW Health report.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python parse_nsw_reports.py template <output_path>")
        print("  python parse_nsw_reports.py parse <csv_directory>")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "template":
        write_template(Path(sys.argv[2]) if len(sys.argv) > 2 else Path("nsw_template.csv"))
    elif cmd == "parse":
        df = parse_nsw_directory(Path(sys.argv[2]))
        summary = summarise_nsw(df)
        print(summary.to_string(index=False))
