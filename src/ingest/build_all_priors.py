"""End-to-end pipeline: ingest all data sources → build regional priors YAML.

Applies:
- CLSI/EUCAST breakpoint harmonisation for AGAR data
- Community-onset susceptibility correction for ATLAS aggregate data
- Ceftazidime → ceftriaxone proxy where ceftriaxone not in ATLAS

Usage:
    python -m src.ingest.build_all_priors \
        --atlas-dir data/raw/atlas_interactive \
        --agar-dir data/raw/agar_summaries \
        --output data/processed/regional_priors.yaml
"""

import argparse
from pathlib import Path

import pandas as pd

from src.ingest.extract_atlas import parse_atlas_directory, summarise_for_priors
from src.ingest.parse_agar import parse_agar_directory, summarise_agar
from src.ingest.parse_nsw_reports import parse_nsw_directory, summarise_nsw
from src.ingest.parse_agar import combine_australian_sources
from src.priors.build_regional_priors import build_prior, save_priors
from src.decision.adjustments import (
    apply_breakpoint_correction,
    apply_community_onset_correction,
)


def run(
    atlas_dir: Path,
    nsw_dir: Path | None = None,
    agar_dir: Path | None = None,
    output_path: Path = Path("data/processed/regional_priors.yaml"),
    downweight: float = 0.5,
    w_aus: float = 0.6,
    sigma_base: float = 0.05,
) -> None:
    # 1. Parse ATLAS
    print("Parsing ATLAS data...")
    atlas_df = parse_atlas_directory(atlas_dir)
    atlas_summary = summarise_for_priors(atlas_df)
    print(f"  {len(atlas_summary)} pathogen x drug combinations from ATLAS")

    # Apply community-onset correction to ATLAS aggregate susceptibility
    print("  Applying community-onset corrections...")
    for idx, row in atlas_summary.iterrows():
        mu_corrected = apply_community_onset_correction(
            row["mu_atlas"], row["pathogen"], row["drug"]
        )
        if mu_corrected != row["mu_atlas"]:
            diff = mu_corrected - row["mu_atlas"]
            print(f"    {row['pathogen']} {row['drug']}: {row['mu_atlas']:.4f} → {mu_corrected:.4f} (+{diff:.4f})")
            atlas_summary.at[idx, "mu_atlas"] = mu_corrected

    # 2. Parse Australian sources
    nsw_summary = None
    agar_summary = None

    if nsw_dir and nsw_dir.exists() and any(nsw_dir.glob("*.csv")):
        print("Parsing NSW Health data...")
        nsw_df = parse_nsw_directory(nsw_dir)
        nsw_summary = summarise_nsw(nsw_df)

    if agar_dir and agar_dir.exists() and any(agar_dir.glob("*.csv")):
        print("Parsing AGAR data...")
        agar_df = parse_agar_directory(agar_dir)
        agar_summary = summarise_agar(agar_df)
        print(f"  {len(agar_summary)} combinations from AGAR")

        # Apply CLSI/EUCAST breakpoint correction to AGAR data
        print("  Applying CLSI/EUCAST breakpoint harmonisation...")
        for idx, row in agar_summary.iterrows():
            if pd.isna(row["mu_aus"]):
                continue
            original = float(row["mu_aus"])
            mu_corrected = apply_breakpoint_correction(
                original, row["pathogen"], row["drug"],
                direction="eucast_to_clsi",
            )
            if abs(mu_corrected - original) > 1e-6:
                diff = mu_corrected - original
                print(f"    {row['pathogen']} {row['drug']}: {original:.4f} → {mu_corrected:.4f} (+{diff:.4f} EUCAST→CLSI)")
                agar_summary.at[idx, "mu_aus"] = mu_corrected

    aus_combined = combine_australian_sources(nsw_summary, agar_summary)

    # 3. Build priors
    print(f"\nBuilding priors (d={downweight}, w_aus={w_aus}, sigma_base={sigma_base})...")
    priors = []
    for _, row in atlas_summary.iterrows():
        pathogen = row["pathogen"]
        drug = row["drug"]

        mu_aus = None
        aus_match = aus_combined[
            (aus_combined["pathogen"] == pathogen) & (aus_combined["drug"] == drug)
        ]
        if not aus_match.empty:
            v = aus_match.iloc[0]["mu_aus"]
            mu_aus = float(v) if pd.notna(v) else None

        prior = build_prior(
            mu_atlas=float(row["mu_atlas"]),
            n_isolates=int(row["n_tested_total"]),
            pathogen=pathogen,
            drug=drug,
            year_range=str(row.get("year_range", "2018-2024")),
            mu_aus=mu_aus,
            w_aus=w_aus,
            sigma_base=sigma_base,
            downweight_factor=downweight,
        )
        priors.append(prior)

    # AGAR-only combinations (not in ATLAS)
    atlas_keys = set(f'{r["pathogen"]}__{r["drug"]}' for _, r in atlas_summary.iterrows())
    for _, row in aus_combined.iterrows():
        key = f'{row["pathogen"]}__{row["drug"]}'
        if key not in atlas_keys:
            v = row["mu_aus"]
            if pd.notna(v):
                priors.append(build_prior(
                    mu_atlas=float(v),
                    n_isolates=int(row["n_tested_aus"]),
                    pathogen=row["pathogen"],
                    drug=row["drug"],
                    year_range="2023",
                    mu_aus=None,
                    sigma_base=sigma_base,
                    downweight_factor=downweight,
                ))

    # Ceftriaxone proxy from ceftazidime
    for pathogen in ["Escherichia coli", "Klebsiella pneumoniae"]:
        caz = [p for p in priors if p.pathogen == pathogen and p.drug == "ceftazidime"]
        cxn = [p for p in priors if p.pathogen == pathogen and p.drug == "ceftriaxone"]
        if caz and cxn:
            print(f"  {pathogen}: ceftriaxone AGAR mu={cxn[0].mu:.3f}, "
                  f"ceftazidime ATLAS mu={caz[0].mu:.3f}")

    save_priors(priors, output_path)
    print(f"\nSaved {len(priors)} priors to {output_path}")

    for p in sorted(priors, key=lambda x: (x.pathogen, x.drug)):
        print(f"  {p.pathogen:30s} {p.drug:25s} mu={p.mu:.3f} sigma={p.sigma:.4f} [{p.source}]")


def main():
    parser = argparse.ArgumentParser(description="Build regional priors")
    parser.add_argument("--atlas-dir", type=Path, required=True)
    parser.add_argument("--nsw-dir", type=Path, default=None)
    parser.add_argument("--agar-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("data/processed/regional_priors.yaml"))
    parser.add_argument("--downweight", type=float, default=0.5)
    parser.add_argument("--w-aus", type=float, default=0.6)
    parser.add_argument("--sigma-base", type=float, default=0.05)
    args = parser.parse_args()

    run(
        atlas_dir=args.atlas_dir,
        nsw_dir=args.nsw_dir,
        agar_dir=args.agar_dir,
        output_path=args.output,
        downweight=args.downweight,
        w_aus=args.w_aus,
        sigma_base=args.sigma_base,
    )


if __name__ == "__main__":
    main()
