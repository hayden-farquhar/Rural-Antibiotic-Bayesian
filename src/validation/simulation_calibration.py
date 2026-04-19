"""Monte Carlo simulation-based calibration of the Bayesian decision tool.

Per pre-registration (OSF DOI: 10.17605/OSF.IO/GUCZN):
- 10,000 synthetic rural hospital scenarios
- n_local ~ Poisson(lambda=30)
- theta_true ~ Beta(alpha_region, beta_region) drawn from regional prior
- k_local ~ Binomial(n_local, theta_true)

This simulation validates the three things the app actually does:

1. POSTERIOR ACCURACY — Does Bayesian borrowing produce better susceptibility
   estimates than local-only or prior-only?  Measured by absolute error
   |E[theta] - theta_true| under each approach.

2. CREDIBLE INTERVAL CALIBRATION — Do the stated 95% CrIs contain the true
   value 93-97% of the time?

3. RECOMMENDATION IMPACT — How often does Bayesian borrowing change which
   regimen is ranked #1 compared to using local data alone or the prior alone?
   This directly measures whether the tool adds value.

Hypotheses tested:
  H1: Posterior differs from prior-only and local-only by >=10pp for at
      least one pathogen x drug combination.
  H2: Utility-ranked #1 regimen changes in >=15% of syndromes when
      posterior susceptibility + collateral factors are jointly optimised.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.bayesian.hierarchical_model import compute_posterior
from src.decision.expected_utility import rank_regimens, load_syndrome_config
from src.priors.build_regional_priors import load_priors


def _get_prior_params(priors: dict, pathogen: str, drug: str):
    key = f"{pathogen}__{drug}"
    if key in priors:
        p = priors[key]
        return p["alpha_effective"], p["beta_effective"]
    return None


def simulate_scenario(
    scenario_id: int,
    syndrome_key: str,
    priors: dict,
    syndrome_config: dict,
    utility_config_path: Path,
    syndrome_config_path: Path,
    rng: np.random.Generator,
    n_local: int,
) -> dict | None:
    """Simulate one rural hospital scenario and compare three approaches.

    Returns a dict with per-scenario metrics, or None if no valid data.
    """
    syndrome = syndrome_config["syndromes"][syndrome_key]
    syndrome_pathogens = syndrome["common_pathogens"]
    etg_first_line = syndrome.get("etg_first_line")

    # Support both new (candidate_regimens) and legacy (candidate_drugs) format
    if "candidate_regimens" in syndrome:
        # Collect all unique individual drugs across all regimens
        candidate_drugs = []
        seen = set()
        for reg in syndrome["candidate_regimens"]:
            for d in reg["drugs"]:
                if d not in seen:
                    candidate_drugs.append(d)
                    seen.add(d)
    else:
        candidate_drugs = syndrome["candidate_drugs"]

    bayesian_posteriors = {}
    local_posteriors = {}
    prior_posteriors = {}

    absolute_errors_bayesian = []
    absolute_errors_local = []
    absolute_errors_prior = []
    posterior_diffs_vs_prior = []
    posterior_diffs_vs_local = []
    calibration_hits = []
    calibration_hits_local = []
    prior_weights = []

    for pathogen_entry in syndrome_pathogens:
        species = pathogen_entry["species"]
        for drug in candidate_drugs:
            key = f"{species}__{drug}"
            params = _get_prior_params(priors, species, drug)
            if params is None:
                continue
            alpha_eff, beta_eff = params
            if alpha_eff <= 0 or beta_eff <= 0:
                continue

            # Draw ground truth from the prior (simulation assumption)
            theta_true = float(rng.beta(alpha_eff, beta_eff))
            theta_true = max(0.001, min(0.999, theta_true))

            # Draw observed local counts
            k_local = int(rng.binomial(n_local, theta_true))

            # --- Three approaches ---

            # 1. Bayesian posterior (prior + local)
            bay = compute_posterior(species, drug, alpha_eff, beta_eff, n_local, k_local)
            bayesian_posteriors[key] = bay
            prior_weights.append(bay.prior_weight)

            # 2. Local-only (Beta(1,1) + local)
            loc = compute_posterior(species, drug, 1.0, 1.0, n_local, k_local)
            local_posteriors[key] = loc

            # 3. Prior-only (no local data)
            pri = compute_posterior(species, drug, alpha_eff, beta_eff, 0, 0)
            prior_posteriors[key] = pri

            # --- Metrics ---

            # Absolute error vs ground truth
            absolute_errors_bayesian.append(abs(bay.posterior_mean - theta_true))
            absolute_errors_local.append(abs(loc.posterior_mean - theta_true))
            absolute_errors_prior.append(abs(pri.posterior_mean - theta_true))

            # How much does Bayesian differ from prior-only and local-only?
            posterior_diffs_vs_prior.append(abs(bay.posterior_mean - pri.posterior_mean))
            posterior_diffs_vs_local.append(abs(bay.posterior_mean - loc.posterior_mean))

            # Calibration: does 95% CrI contain theta_true?
            calibration_hits.append(bay.cri_lower <= theta_true <= bay.cri_upper)
            calibration_hits_local.append(loc.cri_lower <= theta_true <= loc.cri_upper)

    if not bayesian_posteriors:
        return None

    # --- Rank regimens under each approach ---
    bay_ranking = rank_regimens(
        syndrome_key, bayesian_posteriors, [],
        weight_set_name="primary",
        utility_config_path=utility_config_path,
        syndrome_config_path=syndrome_config_path,
    )
    loc_ranking = rank_regimens(
        syndrome_key, local_posteriors, [],
        weight_set_name="primary",
        utility_config_path=utility_config_path,
        syndrome_config_path=syndrome_config_path,
    )
    pri_ranking = rank_regimens(
        syndrome_key, prior_posteriors, [],
        weight_set_name="primary",
        utility_config_path=utility_config_path,
        syndrome_config_path=syndrome_config_path,
    )

    bay_top = bay_ranking[0].drug if bay_ranking else ""
    loc_top = loc_ranking[0].drug if loc_ranking else ""
    pri_top = pri_ranking[0].drug if pri_ranking else ""

    return {
        "scenario_id": scenario_id,
        "syndrome": syndrome_key,
        "n_local": n_local,
        # Recommendation comparison
        "bayesian_top": bay_top,
        "local_top": loc_top,
        "prior_top": pri_top,
        "bayesian_differs_from_local": bay_top != loc_top,
        "bayesian_differs_from_prior": bay_top != pri_top,
        "local_differs_from_prior": loc_top != pri_top,
        # Accuracy (mean absolute error across pathogen x drug combos)
        "mae_bayesian": np.mean(absolute_errors_bayesian),
        "mae_local": np.mean(absolute_errors_local),
        "mae_prior": np.mean(absolute_errors_prior),
        # Bayesian improvement over local
        "mae_improvement_vs_local": np.mean(absolute_errors_local) - np.mean(absolute_errors_bayesian),
        # How much posterior moved from prior / local
        "mean_diff_vs_prior": np.mean(posterior_diffs_vs_prior),
        "max_diff_vs_prior": np.max(posterior_diffs_vs_prior),
        "mean_diff_vs_local": np.mean(posterior_diffs_vs_local),
        "max_diff_vs_local": np.max(posterior_diffs_vs_local),
        # H1: any combination with >=10pp difference from both prior and local?
        "h1_any_10pp_vs_prior": any(d >= 0.10 for d in posterior_diffs_vs_prior),
        "h1_any_10pp_vs_local": any(d >= 0.10 for d in posterior_diffs_vs_local),
        # Calibration
        "calibration_bayesian": np.mean(calibration_hits),
        "calibration_local": np.mean(calibration_hits_local),
        # Prior weight
        "mean_prior_weight": np.mean(prior_weights),
    }


def run_simulation(
    n_scenarios: int = 10000,
    priors_path: Path | None = None,
    utility_config_path: Path | None = None,
    syndrome_config_path: Path | None = None,
    seed: int = 42,
    lam: float = 30.0,
    n_local_override: int | None = None,
) -> pd.DataFrame:
    base = Path(__file__).parent.parent
    if priors_path is None:
        priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    if utility_config_path is None:
        utility_config_path = base / "decision" / "utility_config.yaml"
    if syndrome_config_path is None:
        syndrome_config_path = base / "decision" / "syndrome_regimens.yaml"

    priors = load_priors(priors_path)
    syndrome_config = load_syndrome_config(syndrome_config_path)
    syndrome_keys = list(syndrome_config["syndromes"].keys())
    rng = np.random.default_rng(seed)

    rows = []
    for i in range(n_scenarios):
        syndrome_key = syndrome_keys[i % len(syndrome_keys)]

        if n_local_override is not None:
            n_local = n_local_override
        else:
            n_local = int(rng.poisson(lam))
            if n_local == 0:
                continue  # excluded per pre-registration

        result = simulate_scenario(
            scenario_id=i,
            syndrome_key=syndrome_key,
            priors=priors,
            syndrome_config=syndrome_config,
            utility_config_path=utility_config_path,
            syndrome_config_path=syndrome_config_path,
            rng=rng,
            n_local=n_local,
        )
        if result is not None:
            rows.append(result)

    return pd.DataFrame(rows)


def summarise_simulation(df: pd.DataFrame) -> dict:
    n = len(df)

    # H1: posterior differs from prior-only AND local-only by >=10pp
    h1_scenarios_vs_prior = df["h1_any_10pp_vs_prior"].sum()
    h1_scenarios_vs_local = df["h1_any_10pp_vs_local"].sum()

    # H2: recommendation changes (Bayesian vs prior-only)
    h2_pct = 100 * df["bayesian_differs_from_prior"].mean()

    summary = {
        "n_scenarios": n,
        # --- H1: Posterior divergence ---
        "h1_pct_scenarios_10pp_vs_prior": 100 * h1_scenarios_vs_prior / n,
        "h1_pct_scenarios_10pp_vs_local": 100 * h1_scenarios_vs_local / n,
        # --- H2: Recommendation changes ---
        "h2_bayesian_differs_from_prior_pct": h2_pct,
        "bayesian_differs_from_local_pct": 100 * df["bayesian_differs_from_local"].mean(),
        "local_differs_from_prior_pct": 100 * df["local_differs_from_prior"].mean(),
        # --- Accuracy ---
        "mae_bayesian_mean": df["mae_bayesian"].mean(),
        "mae_local_mean": df["mae_local"].mean(),
        "mae_prior_mean": df["mae_prior"].mean(),
        "mae_improvement_vs_local_mean": df["mae_improvement_vs_local"].mean(),
        "pct_bayesian_more_accurate_than_local": 100 * (df["mae_improvement_vs_local"] > 0).mean(),
        "pct_bayesian_more_accurate_than_prior": 100 * (df["mae_prior"] > df["mae_bayesian"]).mean(),
        # --- Calibration ---
        "calibration_bayesian_mean": 100 * df["calibration_bayesian"].mean(),
        "calibration_local_mean": 100 * df["calibration_local"].mean(),
        # --- Prior weight ---
        "mean_prior_weight": df["mean_prior_weight"].mean(),
        "mean_n_local": df["n_local"].mean(),
    }

    # Per-syndrome breakdown
    by_syndrome = {}
    for syn, grp in df.groupby("syndrome"):
        by_syndrome[syn] = {
            "n": len(grp),
            "bayesian_differs_from_prior_pct": 100 * grp["bayesian_differs_from_prior"].mean(),
            "bayesian_differs_from_local_pct": 100 * grp["bayesian_differs_from_local"].mean(),
            "mae_improvement": grp["mae_improvement_vs_local"].mean(),
        }
    summary["by_syndrome"] = by_syndrome

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Monte Carlo simulation")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lam", type=float, default=30.0)
    parser.add_argument("--n-local", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    print(f"Running {args.n} scenarios (seed={args.seed}, lambda={args.lam},"
          f" n_local={'Poisson' if args.n_local is None else args.n_local})...")
    df = run_simulation(
        n_scenarios=args.n, seed=args.seed, lam=args.lam,
        n_local_override=args.n_local,
    )
    s = summarise_simulation(df)

    print(f"\n{'='*70}")
    print(f"SIMULATION RESULTS ({s['n_scenarios']} scenarios)")
    print(f"{'='*70}")

    print(f"\n--- H1: Posterior Divergence ---")
    print(f"Scenarios with >=10pp shift vs prior-only:  {s['h1_pct_scenarios_10pp_vs_prior']:5.1f}%")
    print(f"Scenarios with >=10pp shift vs local-only:  {s['h1_pct_scenarios_10pp_vs_local']:5.1f}%")

    print(f"\n--- H2: Recommendation Changes ---")
    print(f"Bayesian #1 differs from prior-only #1:    {s['h2_bayesian_differs_from_prior_pct']:5.1f}%")
    print(f"Bayesian #1 differs from local-only #1:    {s['bayesian_differs_from_local_pct']:5.1f}%")
    print(f"Local-only #1 differs from prior-only #1:  {s['local_differs_from_prior_pct']:5.1f}%")

    print(f"\n--- Accuracy (MAE vs true susceptibility) ---")
    print(f"Bayesian MAE:   {s['mae_bayesian_mean']:.4f}")
    print(f"Local-only MAE: {s['mae_local_mean']:.4f}")
    print(f"Prior-only MAE: {s['mae_prior_mean']:.4f}")
    print(f"Bayesian more accurate than local: {s['pct_bayesian_more_accurate_than_local']:.1f}% of scenarios")
    print(f"Bayesian more accurate than prior: {s['pct_bayesian_more_accurate_than_prior']:.1f}% of scenarios")
    print(f"Mean MAE improvement vs local:     {s['mae_improvement_vs_local_mean']:+.4f}")

    print(f"\n--- Calibration (95% CrI coverage, target 93-97%) ---")
    print(f"Bayesian: {s['calibration_bayesian_mean']:.1f}%")
    print(f"Local:    {s['calibration_local_mean']:.1f}%")

    print(f"\n--- Prior Weight ---")
    print(f"Mean prior weight: {s['mean_prior_weight']:.3f}")
    print(f"Mean n_local:      {s['mean_n_local']:.1f}")

    print(f"\n--- Per Syndrome ---")
    for syn, data in s["by_syndrome"].items():
        print(f"  {syn:25s}: differs-prior {data['bayesian_differs_from_prior_pct']:5.1f}% | "
              f"differs-local {data['bayesian_differs_from_local_pct']:5.1f}% | "
              f"MAE improv {data['mae_improvement']:+.4f} (n={data['n']})")

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nResults saved to {args.output}")
