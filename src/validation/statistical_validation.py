"""Additional statistical validation metrics for the Bayesian decision tool.

1. Decision curve analysis — net benefit across threshold probabilities
2. Brier score decomposition — reliability, resolution, uncertainty
3. Effective prior sample size — "your prior is worth N local isolates"
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from src.bayesian.hierarchical_model import compute_posterior
from src.priors.build_regional_priors import load_priors
from src.decision.expected_utility import load_syndrome_config


# ---------------------------------------------------------------------------
# 1. DECISION CURVE ANALYSIS
# ---------------------------------------------------------------------------

def decision_curve_analysis(
    n_scenarios: int = 5000,
    priors_path: Path | None = None,
    output_path: Path | None = None,
    seed: int = 42,
    n_local: int = 30,
    pathogen: str = "Escherichia coli",
    drug: str = "ceftriaxone",
) -> pd.DataFrame:
    """Decision curve analysis comparing three strategies.

    Strategies:
    1. Treat all — always use this antibiotic (assume susceptible)
    2. Bayesian — use the posterior to decide (treat if E[theta] > threshold)
    3. Local-only — use local data only (treat if k/n > threshold)

    Net benefit = (true positive rate) - (false positive rate) * w
    where w = threshold / (1 - threshold)

    In our context:
    - "positive" = recommend this antibiotic (E[susceptible] > threshold)
    - "true positive" = recommended AND actually susceptible
    - "false positive" = recommended AND actually resistant
    """
    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"

    priors = load_priors(priors_path)
    key = f"{pathogen}__{drug}"
    if key not in priors:
        raise ValueError(f"No prior for {key}")

    prior_data = priors[key]
    alpha_eff = prior_data["alpha_effective"]
    beta_eff = prior_data["beta_effective"]

    rng = np.random.default_rng(seed)

    # Simulate scenarios
    theta_true_arr = []
    bayesian_pred_arr = []
    local_pred_arr = []
    prior_pred_arr = []

    for _ in range(n_scenarios):
        theta_true = float(rng.beta(alpha_eff, beta_eff))
        theta_true = max(0.001, min(0.999, theta_true))
        k = int(rng.binomial(n_local, theta_true))

        bay = compute_posterior(pathogen, drug, alpha_eff, beta_eff, n_local, k)
        loc = compute_posterior(pathogen, drug, 1.0, 1.0, n_local, k)
        pri = compute_posterior(pathogen, drug, alpha_eff, beta_eff, 0, 0)

        theta_true_arr.append(theta_true)
        bayesian_pred_arr.append(bay.posterior_mean)
        local_pred_arr.append(loc.posterior_mean)
        prior_pred_arr.append(pri.posterior_mean)

    theta_true_arr = np.array(theta_true_arr)
    bayesian_pred_arr = np.array(bayesian_pred_arr)
    local_pred_arr = np.array(local_pred_arr)

    # Compute net benefit across thresholds
    thresholds = np.arange(0.50, 0.96, 0.01)
    rows = []

    for t in thresholds:
        w = t / (1 - t)

        # Treat all: always recommend
        tp_all = (theta_true_arr >= t).mean()
        fp_all = (theta_true_arr < t).mean()
        nb_all = tp_all - fp_all * w

        # Bayesian: recommend if posterior mean > threshold
        bay_positive = bayesian_pred_arr >= t
        tp_bay = (bay_positive & (theta_true_arr >= t)).mean()
        fp_bay = (bay_positive & (theta_true_arr < t)).mean()
        nb_bay = tp_bay - fp_bay * w

        # Local-only: recommend if local posterior mean > threshold
        loc_positive = local_pred_arr >= t
        tp_loc = (loc_positive & (theta_true_arr >= t)).mean()
        fp_loc = (loc_positive & (theta_true_arr < t)).mean()
        nb_loc = tp_loc - fp_loc * w

        # Treat none
        nb_none = 0.0

        rows.append({
            "threshold": t,
            "nb_treat_all": nb_all,
            "nb_bayesian": nb_bay,
            "nb_local_only": nb_loc,
            "nb_treat_none": nb_none,
        })

    df = pd.DataFrame(rows)

    # Plot
    if output_path:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(df["threshold"], df["nb_treat_all"], "k--", linewidth=1,
                label="Treat all", alpha=0.6)
        ax.plot(df["threshold"], df["nb_bayesian"], "steelblue", linewidth=2,
                label="Bayesian (prior + local)")
        ax.plot(df["threshold"], df["nb_local_only"], "forestgreen", linewidth=1.5,
                linestyle=":", label="Local data only")
        ax.axhline(0, color="grey", linewidth=0.5, label="Treat none")

        ax.set_xlabel("Susceptibility threshold for treatment", fontsize=12)
        ax.set_ylabel("Net benefit", fontsize=12)
        ax.set_title(
            f"Decision Curve Analysis: {pathogen} — {drug}\n"
            f"(n_local = {n_local}, {n_scenarios} simulated scenarios)",
            fontsize=13,
        )
        ax.legend(fontsize=10)
        ax.set_xlim(0.50, 0.95)
        y_min = min(df[["nb_treat_all", "nb_bayesian", "nb_local_only"]].min().min(), -0.1)
        ax.set_ylim(y_min, 1.05)

        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Decision curve saved to {output_path}")

    return df


# ---------------------------------------------------------------------------
# 2. BRIER SCORE DECOMPOSITION
# ---------------------------------------------------------------------------

def brier_score_analysis(
    n_scenarios: int = 10000,
    priors_path: Path | None = None,
    seed: int = 42,
    n_local: int = 30,
) -> dict:
    """Compute Brier score and decomposition for Bayesian vs local-only.

    Brier score = mean( (predicted_prob - actual_outcome)^2 )

    In our context, the "prediction" is the posterior E[theta] and the
    "outcome" is whether the pathogen is truly susceptible (theta_true > 0.5
    for binary framing, or we use the continuous Brier score against theta_true).

    We compute:
    - Continuous Brier: mean( (E[theta] - theta_true)^2 ) = MSE
    - Reliability: how well-calibrated are the predictions?
    - Sharpness: how far are predictions from the base rate?
    """
    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"

    priors = load_priors(priors_path)
    rng = np.random.default_rng(seed)

    bay_errors = []
    loc_errors = []
    pri_errors = []
    bay_preds = []
    loc_preds = []
    trues = []

    # Sample across all pathogen x drug combinations
    keys = list(priors.keys())
    for i in range(n_scenarios):
        key = keys[i % len(keys)]
        p = priors[key]
        pathogen, drug = p["pathogen"], p["drug"]
        ae, be = p["alpha_effective"], p["beta_effective"]
        if ae <= 0 or be <= 0:
            continue

        theta_true = float(rng.beta(ae, be))
        theta_true = max(0.001, min(0.999, theta_true))
        k = int(rng.binomial(n_local, theta_true))

        bay = compute_posterior(pathogen, drug, ae, be, n_local, k)
        loc = compute_posterior(pathogen, drug, 1.0, 1.0, n_local, k)
        pri = compute_posterior(pathogen, drug, ae, be, 0, 0)

        bay_errors.append((bay.posterior_mean - theta_true) ** 2)
        loc_errors.append((loc.posterior_mean - theta_true) ** 2)
        pri_errors.append((pri.posterior_mean - theta_true) ** 2)
        bay_preds.append(bay.posterior_mean)
        loc_preds.append(loc.posterior_mean)
        trues.append(theta_true)

    bay_errors = np.array(bay_errors)
    loc_errors = np.array(loc_errors)
    pri_errors = np.array(pri_errors)
    bay_preds = np.array(bay_preds)
    loc_preds = np.array(loc_preds)
    trues = np.array(trues)

    # Brier scores (= MSE for continuous predictions)
    brier_bay = bay_errors.mean()
    brier_loc = loc_errors.mean()
    brier_pri = pri_errors.mean()

    # Skill score: improvement of Bayesian over local
    # BSS = 1 - BS_model / BS_reference
    bss_vs_local = 1 - brier_bay / brier_loc
    bss_vs_prior = 1 - brier_bay / brier_pri

    # Reliability (calibration) — bin predictions and compare to observed
    n_bins = 10
    bay_reliability = _compute_reliability(bay_preds, trues, n_bins)
    loc_reliability = _compute_reliability(loc_preds, trues, n_bins)

    # Sharpness — variance of predictions (sharper = more spread from mean)
    bay_sharpness = bay_preds.var()
    loc_sharpness = loc_preds.var()

    results = {
        "brier_bayesian": brier_bay,
        "brier_local": brier_loc,
        "brier_prior": brier_pri,
        "brier_skill_vs_local": bss_vs_local,
        "brier_skill_vs_prior": bss_vs_prior,
        "reliability_bayesian": bay_reliability,
        "reliability_local": loc_reliability,
        "sharpness_bayesian": bay_sharpness,
        "sharpness_local": loc_sharpness,
        "n_scenarios": n_scenarios,
    }

    return results


def _compute_reliability(predictions, observations, n_bins=10):
    """Compute reliability (calibration error) as mean squared deviation
    of observed from predicted within bins."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    total_error = 0.0
    total_count = 0

    for i in range(n_bins):
        mask = (predictions >= bin_edges[i]) & (predictions < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        bin_pred_mean = predictions[mask].mean()
        bin_obs_mean = observations[mask].mean()
        total_error += mask.sum() * (bin_pred_mean - bin_obs_mean) ** 2
        total_count += mask.sum()

    return total_error / total_count if total_count > 0 else 0.0


# ---------------------------------------------------------------------------
# 3. EFFECTIVE PRIOR SAMPLE SIZE
# ---------------------------------------------------------------------------

def effective_prior_sample_size(
    priors_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Compute and visualise the effective prior sample size for each drug.

    The effective sample size of a Beta(alpha, beta) prior is alpha + beta.
    This tells clinicians: "the regional prior is equivalent to having
    observed N_eff local isolates."

    Also computes the crossover point: at what n_local does local data
    contribute more than the prior?
    """
    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"

    priors = load_priors(priors_path)

    rows = []
    for key, p in priors.items():
        ae = p["alpha_effective"]
        be = p["beta_effective"]
        n_eff = ae + be
        mu = p["mu"]

        # Crossover: n_local where prior_weight = 0.5
        # prior_weight = n_eff / (n_eff + n_local) = 0.5
        # => n_local = n_eff
        crossover_n = n_eff

        rows.append({
            "pathogen": p["pathogen"],
            "drug": p["drug"],
            "mu": mu,
            "alpha_eff": ae,
            "beta_eff": be,
            "effective_n": round(n_eff, 1),
            "crossover_n": round(crossover_n, 1),
            "interpretation": f"Prior ≈ {n_eff:.0f} isolates; local data dominates at n > {crossover_n:.0f}",
        })

    df = pd.DataFrame(rows).sort_values(["pathogen", "drug"])

    if output_path:
        # Plot
        fig, ax = plt.subplots(figsize=(12, 6))

        # Group by pathogen
        pathogens = df["pathogen"].unique()
        colors = plt.cm.Set2(np.linspace(0, 1, len(pathogens)))

        y_positions = range(len(df))
        labels = [f"{r['pathogen'].split()[-1]} — {r['drug']}" for _, r in df.iterrows()]

        bars = ax.barh(y_positions, df["effective_n"].values, color=[
            colors[list(pathogens).index(p)] for p in df["pathogen"]
        ], edgecolor="white", linewidth=0.5)

        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Effective prior sample size (equivalent local isolates)", fontsize=12)
        ax.set_title("How Many Local Isolates Is the Regional Prior Worth?", fontsize=13)

        # Add crossover annotation
        for i, (_, r) in enumerate(df.iterrows()):
            ax.text(r["effective_n"] + 0.5, i,
                    f"n={r['effective_n']:.0f}",
                    va="center", fontsize=8, color="grey")

        # Reference lines
        ax.axvline(30, color="firebrick", linestyle="--", linewidth=1, alpha=0.5)
        ax.text(31, len(df) - 1, "Typical rural\nquarterly volume", fontsize=8,
                color="firebrick", va="top")

        plt.tight_layout()
        fig_path = output_path.parent / "effective_prior_sample_size.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Figure saved to {fig_path}")

        # Save table
        df.to_csv(output_path, index=False)
        print(f"Table saved to {output_path}")

    return df


# ---------------------------------------------------------------------------
# 4. EXPECTED VALUE OF PERFECT INFORMATION (EVPI)
# ---------------------------------------------------------------------------

def compute_evpi(
    n_scenarios: int = 5000,
    priors_path: Path | None = None,
    syndrome_config_path: Path | None = None,
    utility_config_path: Path | None = None,
    output_path: Path | None = None,
    seed: int = 42,
    n_local: int = 30,
) -> pd.DataFrame:
    """Compute EVPI per syndrome — how much would perfect susceptibility
    knowledge improve the decision?

    EVPI = E[U(optimal with perfect info)] - E[U(optimal with posterior)]

    When EVPI is near zero, the tool's recommendation is robust to remaining
    uncertainty. When EVPI is high, more data would change the decision.
    """
    from src.decision.expected_utility import rank_regimens

    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    if utility_config_path is None:
        utility_config_path = base / "decision" / "utility_config.yaml"
    if syndrome_config_path is None:
        syndrome_config_path = base / "decision" / "syndrome_regimens.yaml"

    priors = load_priors(priors_path)
    syndrome_config = load_syndrome_config(syndrome_config_path)
    rng = np.random.default_rng(seed)

    rows = []
    for syndrome_key, syndrome in syndrome_config["syndromes"].items():
        syndrome_pathogens = syndrome["common_pathogens"]

        if "candidate_regimens" in syndrome:
            all_drugs = set()
            for reg in syndrome["candidate_regimens"]:
                all_drugs.update(reg["drugs"])
        else:
            all_drugs = set(syndrome.get("candidate_drugs", []))

        utilities_posterior = []
        utilities_perfect = []

        for _ in range(n_scenarios):
            # Generate true susceptibilities and local data
            posteriors_bay = {}
            posteriors_perfect = {}

            for pe in syndrome_pathogens:
                species = pe["species"]
                for drug in all_drugs:
                    key = f"{species}__{drug}"
                    p = priors.get(key)
                    if p is None:
                        continue
                    ae, be = p["alpha_effective"], p["beta_effective"]
                    if ae <= 0 or be <= 0:
                        continue

                    theta_true = float(rng.beta(ae, be))
                    theta_true = max(0.001, min(0.999, theta_true))
                    k = int(rng.binomial(n_local, theta_true))

                    # Bayesian posterior
                    posteriors_bay[key] = compute_posterior(
                        species, drug, ae, be, n_local, k)

                    # Perfect information: posterior concentrated at truth
                    # Use very large n so posterior ≈ theta_true
                    n_perfect = 10000
                    k_perfect = round(n_perfect * theta_true)
                    posteriors_perfect[key] = compute_posterior(
                        species, drug, ae, be, n_perfect, k_perfect)

            if not posteriors_bay:
                continue

            # Rank under Bayesian posterior
            rank_bay = rank_regimens(
                syndrome_key, posteriors_bay, [],
                weight_set_name="primary",
                utility_config_path=utility_config_path,
                syndrome_config_path=syndrome_config_path,
            )

            # Rank under perfect information
            rank_perfect = rank_regimens(
                syndrome_key, posteriors_perfect, [],
                weight_set_name="primary",
                utility_config_path=utility_config_path,
                syndrome_config_path=syndrome_config_path,
            )

            if rank_bay and rank_perfect:
                utilities_posterior.append(rank_bay[0].total_utility)
                utilities_perfect.append(rank_perfect[0].total_utility)

        if utilities_posterior:
            mean_u_posterior = np.mean(utilities_posterior)
            mean_u_perfect = np.mean(utilities_perfect)
            evpi = mean_u_perfect - mean_u_posterior

            rows.append({
                "syndrome": syndrome_key,
                "display_name": syndrome["display_name"],
                "mean_utility_posterior": round(mean_u_posterior, 4),
                "mean_utility_perfect": round(mean_u_perfect, 4),
                "evpi": round(evpi, 4),
                "evpi_pct_of_utility": round(100 * evpi / mean_u_perfect, 1) if mean_u_perfect > 0 else 0,
                "n_scenarios": len(utilities_posterior),
            })

    df = pd.DataFrame(rows)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"EVPI table saved to {output_path}")

        # Plot
        fig, ax = plt.subplots(figsize=(10, 5))
        y_pos = range(len(df))
        ax.barh(y_pos, df["evpi"].values, color="steelblue", edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df["display_name"].values, fontsize=9)
        ax.set_xlabel("Expected Value of Perfect Information (utility units)", fontsize=11)
        ax.set_title(f"EVPI by Syndrome (n_local = {n_local})", fontsize=13)

        for i, v in enumerate(df["evpi"].values):
            ax.text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=8, color="grey")

        plt.tight_layout()
        fig_path = output_path.parent.parent / "figures" / "evpi_by_syndrome.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"EVPI figure saved to {fig_path}")

    return df


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    base = Path(__file__).parent.parent
    priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    fig_dir = base.parent / "results" / "figures"
    table_dir = base.parent / "results" / "tables"

    # 1. Decision curve analysis
    print("=" * 60)
    print("1. DECISION CURVE ANALYSIS")
    print("=" * 60)
    dca_df = decision_curve_analysis(
        n_scenarios=5000,
        priors_path=priors_path,
        output_path=fig_dir / "decision_curve_ecoli_ceftriaxone.png",
        n_local=30,
        pathogen="Escherichia coli",
        drug="ceftriaxone",
    )
    # Also run for ciprofloxacin (more clinically variable)
    dca_df2 = decision_curve_analysis(
        n_scenarios=5000,
        priors_path=priors_path,
        output_path=fig_dir / "decision_curve_ecoli_ciprofloxacin.png",
        n_local=30,
        pathogen="Escherichia coli",
        drug="ciprofloxacin",
    )

    # 2. Brier score
    print("\n" + "=" * 60)
    print("2. BRIER SCORE ANALYSIS")
    print("=" * 60)
    for n in [10, 30, 100]:
        bs = brier_score_analysis(n_scenarios=5000, priors_path=priors_path, n_local=n)
        print(f"\n  n_local = {n}:")
        print(f"    Brier (Bayesian):  {bs['brier_bayesian']:.6f}")
        print(f"    Brier (Local):     {bs['brier_local']:.6f}")
        print(f"    Brier (Prior):     {bs['brier_prior']:.6f}")
        print(f"    Skill vs local:    {bs['brier_skill_vs_local']:.1%}")
        print(f"    Skill vs prior:    {bs['brier_skill_vs_prior']:.1%}")
        print(f"    Reliability (Bay): {bs['reliability_bayesian']:.6f}")
        print(f"    Reliability (Loc): {bs['reliability_local']:.6f}")
        print(f"    Sharpness (Bay):   {bs['sharpness_bayesian']:.6f}")
        print(f"    Sharpness (Loc):   {bs['sharpness_local']:.6f}")

    # 3. Effective prior sample size
    print("\n" + "=" * 60)
    print("3. EFFECTIVE PRIOR SAMPLE SIZE")
    print("=" * 60)
    eff_df = effective_prior_sample_size(
        priors_path=priors_path,
        output_path=table_dir / "effective_prior_sample_size.csv",
    )
    print("\n" + eff_df[["pathogen", "drug", "mu", "effective_n", "interpretation"]].to_string(index=False))

    # 4. EVPI
    print("\n" + "=" * 60)
    print("4. EXPECTED VALUE OF PERFECT INFORMATION")
    print("=" * 60)
    evpi_df = compute_evpi(
        n_scenarios=2000,
        priors_path=priors_path,
        output_path=table_dir / "evpi_by_syndrome.csv",
        n_local=30,
    )
    print("\n" + evpi_df[["display_name", "mean_utility_posterior", "evpi", "evpi_pct_of_utility"]].to_string(index=False))
