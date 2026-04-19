"""Generate key figures for the manuscript.

1. Shrinkage behaviour: posterior mean vs n_local
2. Temporal susceptibility trends from ATLAS data
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.bayesian.hierarchical_model import compute_posterior
from src.priors.build_regional_priors import load_priors


def plot_shrinkage(
    priors_path: Path,
    output_path: Path,
    pathogen: str = "Escherichia coli",
    drug: str = "ceftriaxone",
    local_susceptibility: float = 0.60,
    n_local_range: range = range(0, 301),
) -> None:
    """Plot posterior mean as a function of n_local, showing shrinkage.

    Demonstrates the smooth transition from prior-dominated (small n_local)
    to local-dominated (large n_local).
    """
    priors = load_priors(priors_path)
    key = f"{pathogen}__{drug}"
    if key not in priors:
        raise ValueError(f"No prior found for {key}")

    prior_data = priors[key]
    alpha_eff = prior_data["alpha_effective"]
    beta_eff = prior_data["beta_effective"]
    prior_mean = prior_data["mu"]

    ns = list(n_local_range)
    posterior_means = []
    cri_lowers = []
    cri_uppers = []
    prior_weights = []

    for n in ns:
        k = round(n * local_susceptibility)
        post = compute_posterior(pathogen, drug, alpha_eff, beta_eff, n, k)
        posterior_means.append(post.posterior_mean)
        cri_lowers.append(post.cri_lower)
        cri_uppers.append(post.cri_upper)
        prior_weights.append(post.prior_weight)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})

    # Top panel: posterior mean and CrI
    ax1.fill_between(ns, cri_lowers, cri_uppers, alpha=0.2, color="steelblue",
                     label="95% CrI")
    ax1.plot(ns, posterior_means, color="steelblue", linewidth=2,
             label="Posterior mean")
    ax1.axhline(prior_mean, color="firebrick", linestyle="--", linewidth=1,
                label=f"Regional prior mean ({prior_mean:.1%})")
    ax1.axhline(local_susceptibility, color="forestgreen", linestyle=":",
                linewidth=1, label=f"Local rate ({local_susceptibility:.0%})")

    ax1.set_ylabel("Susceptibility probability", fontsize=12)
    ax1.set_title(
        f"Bayesian shrinkage: {pathogen} — {drug}\n"
        f"(local susceptibility = {local_susceptibility:.0%}, "
        f"regional prior = {prior_mean:.1%})",
        fontsize=13,
    )
    ax1.legend(loc="right", fontsize=10)
    ax1.set_ylim(0.3, 1.0)

    # Annotate key n_local values
    for n_mark in [10, 30, 100]:
        if n_mark in ns:
            idx = ns.index(n_mark)
            ax1.annotate(
                f"n={n_mark}\n({posterior_means[idx]:.1%})",
                xy=(n_mark, posterior_means[idx]),
                xytext=(n_mark + 15, posterior_means[idx] + 0.03),
                fontsize=8, color="grey",
                arrowprops=dict(arrowstyle="->", color="grey", lw=0.5),
            )

    # Bottom panel: prior weight
    ax2.plot(ns, prior_weights, color="darkorange", linewidth=2)
    ax2.set_xlabel("Number of local isolates (n_local)", fontsize=12)
    ax2.set_ylabel("Prior weight", fontsize=12)
    ax2.set_ylim(0, 1)
    ax2.axhline(0.5, color="grey", linestyle=":", linewidth=0.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Shrinkage plot saved to {output_path}")


def plot_temporal_trends(
    atlas_dir: Path,
    output_path: Path,
) -> None:
    """Plot susceptibility trends over time from ATLAS data."""
    import pandas as pd
    from src.ingest.extract_atlas import parse_atlas_directory

    df = parse_atlas_directory(atlas_dir, filter_in_scope=True)

    # ATLAS export doesn't have per-year rows (aggregated across years)
    # But we have the year breakdown in the metadata. Let's check.
    if "year" not in df.columns and "year_min" in df.columns:
        print("ATLAS exports are aggregated across years — per-year trends "
              "not available from the interactive export format.")
        print("Temporal trend analysis requires Vivli isolate-level data "
              "or year-stratified queries from ATLAS Interactive.")

        # Create a summary figure showing the overall susceptibility with
        # the year range noted
        drugs_of_interest = ["ceftriaxone", "ciprofloxacin", "piperacillin_tazobactam",
                             "meropenem", "gentamicin", "amoxicillin_clavulanate"]
        drug_labels = {
            "ceftriaxone": "Ceftriaxone",
            "ciprofloxacin": "Ciprofloxacin",
            "piperacillin_tazobactam": "Pip-tazo",
            "meropenem": "Meropenem",
            "gentamicin": "Gentamicin",
            "amoxicillin_clavulanate": "Amox-clav",
        }

        plot_df = df[df["drug"].isin(drugs_of_interest)].copy()
        if plot_df.empty:
            print("No in-scope drugs found for trend plot")
            return

        fig, ax = plt.subplots(figsize=(12, 6))

        pathogens = plot_df["pathogen"].unique()
        x = range(len(drugs_of_interest))
        width = 0.15
        offsets = np.linspace(-width * len(pathogens) / 2, width * len(pathogens) / 2, len(pathogens))

        colors = plt.cm.Set2(np.linspace(0, 1, len(pathogens)))

        for i, pathogen in enumerate(sorted(pathogens)):
            pdata = plot_df[plot_df["pathogen"] == pathogen]
            vals = []
            for drug in drugs_of_interest:
                match = pdata[pdata["drug"] == drug]
                vals.append(match.iloc[0]["pct_susceptible"] if not match.empty else 0)

            positions = [xi + offsets[i] for xi in x]
            bars = ax.bar(positions, vals, width, label=pathogen.split()[-1],
                         color=colors[i], edgecolor="white", linewidth=0.5)

        ax.set_xticks(x)
        ax.set_xticklabels([drug_labels.get(d, d) for d in drugs_of_interest],
                          rotation=30, ha="right")
        ax.set_ylabel("% Susceptible", fontsize=12)
        ax.set_title("ATLAS Oceania Susceptibility by Pathogen and Antibiotic (2018-2024)",
                     fontsize=13)
        ax.legend(title="Pathogen (genus)", fontsize=9, title_fontsize=10)
        ax.set_ylim(0, 105)
        ax.axhline(80, color="grey", linestyle=":", linewidth=0.5, alpha=0.5)
        ax.axhline(90, color="grey", linestyle=":", linewidth=0.5, alpha=0.5)

        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Susceptibility overview saved to {output_path}")
        return

    # If per-year data is available (future: Vivli or year-stratified queries)
    print("Per-year trend analysis would go here with year-stratified data.")


if __name__ == "__main__":
    base = Path(__file__).parent.parent
    priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    atlas_dir = base.parent / "data" / "raw" / "atlas_interactive"
    fig_dir = base.parent / "results" / "figures"

    # Shrinkage plot: E. coli ceftriaxone (local rate 60% vs prior 87%)
    plot_shrinkage(
        priors_path, fig_dir / "shrinkage_ecoli_ceftriaxone.png",
        pathogen="Escherichia coli", drug="ceftriaxone",
        local_susceptibility=0.60,
    )

    # Shrinkage plot: E. coli ciprofloxacin (local rate 70% vs prior 83%)
    plot_shrinkage(
        priors_path, fig_dir / "shrinkage_ecoli_ciprofloxacin.png",
        pathogen="Escherichia coli", drug="ciprofloxacin",
        local_susceptibility=0.70,
    )

    # Susceptibility overview
    plot_temporal_trends(atlas_dir, fig_dir / "susceptibility_overview.png")
