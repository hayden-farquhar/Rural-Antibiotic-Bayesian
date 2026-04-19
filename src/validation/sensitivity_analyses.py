"""Pre-registered sensitivity analyses.

Per OSF registration, run simulations varying:
1. ATLAS downweighting factor d = 0.25, 0.5, 1.0
2. Utility weight sets: Primary, A, B, C, D
3. Australian upweighting w_aus = 0.4, 0.6, 0.8
"""

from pathlib import Path

import pandas as pd

from src.validation.simulation_calibration import run_simulation, summarise_simulation
from src.priors.build_regional_priors import load_priors


def run_downweighting_sensitivity(
    n_scenarios: int = 2000,
    seed: int = 42,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Test sensitivity to ATLAS downweighting factor d."""
    results = []
    for d in [0.25, 0.5, 1.0]:
        # Rebuild priors with different d — we do this by modifying the
        # prior YAML directly. For simplicity, we manipulate the loaded priors.
        print(f"\n--- Downweighting d={d} ---")

        # Load base priors and scale alpha/beta
        base_priors_path = Path(__file__).parent.parent.parent / "data" / "processed" / "regional_priors.yaml"
        import yaml
        with open(base_priors_path) as f:
            base_priors = yaml.safe_load(f)

        # The stored priors use d=0.5 by default. Scale to desired d.
        scaled_path = Path(__file__).parent.parent.parent / "data" / "processed" / f"regional_priors_d{d}.yaml"
        scaled_priors = {}
        for key, p in base_priors.items():
            sp = dict(p)
            scale = d / 0.5  # relative to the stored d=0.5
            sp["alpha_effective"] = round(p["alpha_effective"] * scale, 4)
            sp["beta_effective"] = round(p["beta_effective"] * scale, 4)
            sp["downweight_factor"] = d
            scaled_priors[key] = sp

        with open(scaled_path, "w") as f:
            yaml.dump(scaled_priors, f, default_flow_style=False, sort_keys=False)

        df = run_simulation(n_scenarios=n_scenarios, seed=seed, priors_path=scaled_path)
        s = summarise_simulation(df)
        s["downweight_d"] = d
        results.append(s)

        print(f"  Calibration: {s['calibration_bayesian_mean']:.1f}%")
        print(f"  MAE Bayesian: {s['mae_bayesian_mean']:.4f}")
        print(f"  Bayesian > local: {s['pct_bayesian_more_accurate_than_local']:.1f}%")
        print(f"  Prior weight: {s['mean_prior_weight']:.3f}")

    summary_df = pd.DataFrame([
        {"d": r["downweight_d"],
         "calibration": r["calibration_bayesian_mean"],
         "mae_bayesian": r["mae_bayesian_mean"],
         "mae_local": r["mae_local_mean"],
         "pct_bayes_better": r["pct_bayesian_more_accurate_than_local"],
         "prior_weight": r["mean_prior_weight"],
         "differs_prior_pct": r["h2_bayesian_differs_from_prior_pct"],
         "differs_local_pct": r["bayesian_differs_from_local_pct"]}
        for r in results
    ])

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output_dir / "sensitivity_downweighting.csv", index=False)
        print(f"\nSaved to {output_dir / 'sensitivity_downweighting.csv'}")

    return summary_df


def run_weight_set_sensitivity(
    n_scenarios: int = 2000,
    seed: int = 42,
    output_dir: Path | None = None,
) -> pd.DataFrame:
    """Test sensitivity to utility weight sets A-D."""
    from src.validation.simulation_calibration import simulate_scenario
    from src.decision.expected_utility import load_syndrome_config, rank_regimens
    import numpy as np

    base = Path(__file__).parent.parent
    priors_path = base.parent / "data" / "processed" / "regional_priors.yaml"
    utility_config_path = base / "decision" / "utility_config.yaml"
    syndrome_config_path = base / "decision" / "syndrome_regimens.yaml"

    priors = load_priors(priors_path)
    syndrome_config = load_syndrome_config(syndrome_config_path)
    syndrome_keys = list(syndrome_config["syndromes"].keys())
    rng = np.random.default_rng(seed)

    weight_sets = ["primary", "A_pure_susceptibility", "B_cost_heavy",
                   "C_collateral_heavy", "D_equal"]

    # For each scenario, rank under all weight sets and compare
    results = {ws: {"matches_primary": 0, "total": 0} for ws in weight_sets}
    concordance_matrix = {ws1: {ws2: 0 for ws2 in weight_sets} for ws1 in weight_sets}

    for i in range(n_scenarios):
        syndrome_key = syndrome_keys[i % len(syndrome_keys)]
        n_local = int(rng.poisson(30))
        if n_local == 0:
            continue

        syndrome = syndrome_config["syndromes"][syndrome_key]
        syndrome_pathogens = syndrome["common_pathogens"]

        if "candidate_regimens" in syndrome:
            all_drugs = set()
            for reg in syndrome["candidate_regimens"]:
                all_drugs.update(reg["drugs"])
        else:
            all_drugs = set(syndrome.get("candidate_drugs", []))

        # Generate posteriors for this scenario
        posteriors = {}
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
                theta = float(rng.beta(ae, be))
                theta = max(0.001, min(0.999, theta))
                k = int(rng.binomial(n_local, theta))
                from src.bayesian.hierarchical_model import compute_posterior
                posteriors[key] = compute_posterior(species, drug, ae, be, n_local, k)

        if not posteriors:
            continue

        # Rank under each weight set
        top_by_ws = {}
        for ws in weight_sets:
            ranking = rank_regimens(
                syndrome_key, posteriors, [],
                weight_set_name=ws,
                utility_config_path=utility_config_path,
                syndrome_config_path=syndrome_config_path,
            )
            top_by_ws[ws] = ranking[0].display_name if ranking else ""
            results[ws]["total"] += 1

        # Concordance
        for ws1 in weight_sets:
            for ws2 in weight_sets:
                if top_by_ws[ws1] == top_by_ws[ws2]:
                    concordance_matrix[ws1][ws2] += 1

    # Normalise concordance
    for ws1 in weight_sets:
        total = results[ws1]["total"]
        if total > 0:
            for ws2 in weight_sets:
                concordance_matrix[ws1][ws2] = round(100 * concordance_matrix[ws1][ws2] / total, 1)

    conc_df = pd.DataFrame(concordance_matrix)
    print("\nWeight set concordance (% scenarios with same #1 recommendation):")
    print(conc_df.to_string())

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        conc_df.to_csv(output_dir / "sensitivity_weight_sets.csv")
        print(f"\nSaved to {output_dir / 'sensitivity_weight_sets.csv'}")

    return conc_df


if __name__ == "__main__":
    output_dir = Path("results/tables")

    print("=" * 60)
    print("SENSITIVITY ANALYSIS 1: ATLAS downweighting (d)")
    print("=" * 60)
    run_downweighting_sensitivity(n_scenarios=2000, output_dir=output_dir)

    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS 2: Utility weight sets")
    print("=" * 60)
    run_weight_set_sensitivity(n_scenarios=2000, output_dir=output_dir)
