"""Decision-theoretic expected utility ranking for empirical antibiotic regimens.

Utility formula (amended for severity, co-resistance, and pathogen uncertainty):
    U(r|s,A,sev) = E[P(susceptible to regimen r | syndrome s)] * w_susceptibility * severity_mult
                 - C_cost(r) * w_cost
                 - C_cdiff(r) * w_cdiff
                 - C_spectrum(r) * w_spectrum
                 - C_allergy(r, A) * w_allergy

For combination regimens (e.g. ceftriaxone + gentamicin):
    - Susceptibility: P(S_A and S_B) adjusted for co-resistance correlation
    - Cost/cdiff/spectrum: max of component drug scores
    - Allergy: triggered if patient is allergic to ANY component
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.bayesian.hierarchical_model import PosteriorSummary
from src.decision.adjustments import (
    get_co_resistance_rho,
    compute_joint_susceptibility_correlated,
    compute_or_susceptibility,
    get_severity_multiplier,
    get_severity_threshold,
    sigmoid_susceptibility_utility,
    update_pathogen_probabilities_gram_stain,
)


@dataclass
class UtilityBreakdown:
    """Detailed breakdown of expected utility for one regimen."""

    regimen_drugs: list[str]
    display_name: str
    expected_susceptibility: float
    susceptibility_contribution: float
    cost_penalty: float
    cdiff_penalty: float
    spectrum_penalty: float
    allergy_penalty: float
    total_utility: float
    is_etg_first_line: bool = False

    @property
    def drug(self) -> str:
        """Primary drug key (for backward compatibility)."""
        return self.regimen_drugs[0]

    @property
    def matches_etg_first_line(self) -> bool:
        return self.is_etg_first_line

    @matches_etg_first_line.setter
    def matches_etg_first_line(self, value: bool):
        self.is_etg_first_line = value


def load_utility_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_syndrome_config(config_path: Path) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def compute_expected_susceptibility(
    drug: str,
    syndrome_pathogens: list[dict],
    posteriors: dict[str, PosteriorSummary],
) -> float:
    """Weighted expected susceptibility for a single drug across pathogens."""
    total = 0.0
    for pathogen_entry in syndrome_pathogens:
        species = pathogen_entry["species"]
        prob = pathogen_entry["probability"]
        key = f"{species}__{drug}"
        if key in posteriors:
            total += prob * posteriors[key].posterior_mean
    return total


def compute_regimen_susceptibility(
    regimen_drugs: list[str],
    syndrome_pathogens: list[dict],
    posteriors: dict[str, PosteriorSummary],
) -> float:
    """Weighted expected susceptibility for a regimen (single or combination).

    For single drugs: standard weighted sum across pathogens.
    For combinations: uses OR model — P(at least one drug effective per
    pathogen), adjusted for co-resistance correlation. This captures the
    clinical intent of empirical combination therapy (redundancy/coverage).
    """
    total = 0.0
    for pathogen_entry in syndrome_pathogens:
        species = pathogen_entry["species"]
        prob = pathogen_entry["probability"]

        if len(regimen_drugs) == 1:
            key = f"{species}__{regimen_drugs[0]}"
            if key in posteriors:
                total += prob * posteriors[key].posterior_mean
        else:
            # Combination: collect per-drug susceptibilities
            drug_susceptibilities = {}
            for drug in regimen_drugs:
                key = f"{species}__{drug}"
                if key in posteriors:
                    drug_susceptibilities[drug] = posteriors[key].posterior_mean

            if not drug_susceptibilities:
                continue

            if len(drug_susceptibilities) == 1:
                total += prob * list(drug_susceptibilities.values())[0]
            else:
                # OR model: P(at least one effective) with co-resistance
                p_or = compute_or_susceptibility(drug_susceptibilities, species)
                total += prob * p_or

    return total


def _regimen_collateral_scores(
    regimen_drugs: list[str],
    drugs_config: dict,
    norm: float,
) -> tuple[float, float, float]:
    """Compute cost, cdiff, and spectrum scores for a regimen.

    For combinations, use the maximum score across components (worst-case
    collateral) rather than sum, to avoid double-penalising combinations.
    """
    costs = []
    cdiffs = []
    spectrums = []
    for drug_key in regimen_drugs:
        if drug_key in drugs_config:
            d = drugs_config[drug_key]
            costs.append(d["C_cost"] / norm)
            cdiffs.append(d["C_cdiff"] / norm)
            spectrums.append(d["C_spectrum"] / norm)

    # Use max (worst component) for each penalty
    return (
        max(costs) if costs else 0.0,
        max(cdiffs) if cdiffs else 0.0,
        max(spectrums) if spectrums else 0.0,
    )


def rank_regimens(
    syndrome_key: str,
    posteriors: dict[str, PosteriorSummary],
    patient_allergies: list[str],
    weight_set_name: str = "primary",
    utility_config_path: Path | None = None,
    syndrome_config_path: Path | None = None,
    severity_override: str | None = None,
    gram_stain: str = "none",
) -> list[UtilityBreakdown]:
    """Rank candidate regimens for a syndrome by expected utility.

    Supports combination regimens, OR-based coverage, co-resistance
    correlation, severity-weighted sigmoid utility, and Gram stain
    conditional pathogen updates.
    """
    if utility_config_path is None:
        utility_config_path = Path(__file__).parent / "utility_config.yaml"
    if syndrome_config_path is None:
        syndrome_config_path = Path(__file__).parent / "syndrome_regimens.yaml"

    config = load_utility_config(utility_config_path)
    syndromes = load_syndrome_config(syndrome_config_path)

    weights = config["weight_sets"][weight_set_name]
    drugs_config = config["drugs"]
    norm = config["normalisation_divisor"]

    syndrome = syndromes["syndromes"][syndrome_key]
    syndrome_pathogens = syndrome["common_pathogens"]
    etg_first_line = syndrome.get("etg_first_line")

    # Apply Gram stain conditional update to pathogen probabilities
    if gram_stain != "none":
        syndrome_pathogens = update_pathogen_probabilities_gram_stain(
            syndrome_pathogens, gram_stain
        )

    # Support both new and legacy format
    if "candidate_regimens" in syndrome:
        regimens = [
            (r["drugs"], r.get("display_name", "+".join(r["drugs"])))
            for r in syndrome["candidate_regimens"]
        ]
    else:
        # Legacy: candidate_drugs as single-drug regimens
        regimens = [
            ([d], drugs_config.get(d, {}).get("display_name", d))
            for d in syndrome["candidate_drugs"]
        ]

    results = []
    for regimen_drugs, display_name in regimens:
        # Expected susceptibility (joint for combinations)
        e_suscept = compute_regimen_susceptibility(
            regimen_drugs, syndrome_pathogens, posteriors
        )

        # Allergy: triggered if allergic to any component drug
        has_allergy = any(
            ac in patient_allergies
            for drug_key in regimen_drugs
            if drug_key in drugs_config
            for ac in drugs_config[drug_key]["allergy_classes"]
        )

        # Collateral scores (max across components)
        cost_raw, cdiff_raw, spectrum_raw = _regimen_collateral_scores(
            regimen_drugs, drugs_config, norm
        )

        # Non-linear susceptibility utility via sigmoid
        severity_threshold = get_severity_threshold(syndrome_key, severity_override)
        sigmoid_utility = sigmoid_susceptibility_utility(
            e_suscept, threshold=severity_threshold, steepness=20.0
        )
        severity_mult = get_severity_multiplier(syndrome_key, severity_override)
        suscept_contrib = sigmoid_utility * weights["w_susceptibility"] * severity_mult
        cost_pen = cost_raw * weights["w_cost"]
        cdiff_pen = cdiff_raw * weights["w_cdiff"]
        spectrum_pen = spectrum_raw * weights["w_spectrum"]
        allergy_pen = (1.0 if has_allergy else 0.0) * weights["w_allergy"]

        total = suscept_contrib - cost_pen - cdiff_pen - spectrum_pen - allergy_pen

        # Check if this regimen matches eTG first-line
        is_etg = False
        if etg_first_line:
            is_etg = regimen_drugs[0] == etg_first_line

        results.append(
            UtilityBreakdown(
                regimen_drugs=regimen_drugs,
                display_name=display_name,
                expected_susceptibility=e_suscept,
                susceptibility_contribution=suscept_contrib,
                cost_penalty=cost_pen,
                cdiff_penalty=cdiff_pen,
                spectrum_penalty=spectrum_pen,
                allergy_penalty=allergy_pen,
                total_utility=total,
                is_etg_first_line=is_etg,
            )
        )

    results.sort(key=lambda x: x.total_utility, reverse=True)
    return results
