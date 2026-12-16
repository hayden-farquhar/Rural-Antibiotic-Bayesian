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


def plot_susceptibility_overview(
    priors_path: Path,
    output_path: Path,
) -> None:
    """Plot regional prior susceptibility by pathogen and antibiotic.

    Uses the combined regional priors (ATLAS + AGAR) so that all
    pathogen-drug combinations are represented, including those
    where ATLAS alone has no data (e.g. E. coli ceftriaxone).
    """
    priors = load_priors(priors_path)

    drugs_of_interest = [
        "ceftriaxone", "ciprofloxacin", "piperacillin_tazobactam",
        "meropenem", "gentamicin", "amoxicillin_clavulanate",
    ]
    drug_labels = {
        "ceftriaxone": "Ceftriaxone",
        "ciprofloxacin": "Ciprofloxacin",
        "piperacillin_tazobactam": "Pip-tazo",
        "meropenem": "Meropenem",
        "gentamicin": "Gentamicin",
        "amoxicillin_clavulanate": "Amox-clav",
    }
    pathogen_order = [
        "Escherichia coli",
        "Klebsiella pneumoniae",
        "Pseudomonas aeruginosa",
        "Staphylococcus aureus",
        "Streptococcus pneumoniae",
    ]
    pathogen_labels = {
        "Escherichia coli": "E. coli",
        "Klebsiella pneumoniae": "K. pneumoniae",
        "Pseudomonas aeruginosa": "P. aeruginosa",
        "Staphylococcus aureus": "S. aureus",
        "Streptococcus pneumoniae": "S. pneumoniae",
    }
    colors = {
        "Escherichia coli": "#2ca02c",
        "Klebsiella pneumoniae": "#1f77b4",
        "Pseudomonas aeruginosa": "#ff7f0e",
        "Staphylococcus aureus": "#d62728",
        "Streptococcus pneumoniae": "#9467bd",
    }

    fig, ax = plt.subplots(figsize=(13, 6))

    n_drugs = len(drugs_of_interest)
    n_pathogens = len(pathogen_order)
    width = 0.14
    offsets = np.linspace(
        -width * (n_pathogens - 1) / 2,
        width * (n_pathogens - 1) / 2,
        n_pathogens,
    )

    for i, pathogen in enumerate(pathogen_order):
        vals = []
        has_data = []
        for drug in drugs_of_interest:
            key = f"{pathogen}__{drug}"
            if key in priors:
                vals.append(priors[key]["mu"] * 100)
                has_data.append(True)
            else:
                vals.append(0)
                has_data.append(False)

        positions = [xi + offsets[i] for xi in range(n_drugs)]
        # Only plot bars where data exists
        plot_vals = [v if h else np.nan for v, h in zip(vals, has_data)]
        ax.bar(
            positions, plot_vals, width,
            label=pathogen_labels[pathogen],
            color=colors[pathogen],
            edgecolor="white", linewidth=0.5,
        )

    # Reference lines
    ax.axhline(90, color="#555555", linestyle="--", linewidth=1.0, zorder=0)
    ax.axhline(80, color="#555555", linestyle=":", linewidth=1.0, zorder=0)
    ax.text(n_drugs - 0.5, 90.5, "90% threshold", fontsize=8, color="#555555",
            ha="right", va="bottom")
    ax.text(n_drugs - 0.5, 80.5, "80% threshold", fontsize=8, color="#555555",
            ha="right", va="bottom")

    ax.set_xticks(range(n_drugs))
    ax.set_xticklabels(
        [drug_labels[d] for d in drugs_of_interest],
        fontsize=11, rotation=0, ha="center",
    )
    ax.set_ylabel("% Susceptible (regional prior)", fontsize=12)
    ax.set_title(
        "Regional Prior Susceptibility by Pathogen and Antibiotic\n"
        "(ATLAS Oceania 2018\u20132024 + AGAR 2023, community-onset corrected)",
        fontsize=13,
    )
    ax.legend(
        title="Pathogen", fontsize=10, title_fontsize=11,
        loc="lower left", framealpha=0.9,
    )
    ax.set_ylim(70, 102)
    ax.set_xlim(-0.5, n_drugs - 0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Susceptibility overview saved to {output_path}")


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
    plot_susceptibility_overview(priors_path, fig_dir / "susceptibility_overview.png")
