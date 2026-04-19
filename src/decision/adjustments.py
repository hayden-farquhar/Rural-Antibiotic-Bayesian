"""Confounding adjustment factors for the Bayesian decision tool.

Handles:
1. CLSI/EUCAST breakpoint harmonisation
2. Community vs hospital-onset susceptibility correction
3. Co-resistance correlation for combination regimens
4. Pathogen probability uncertainty (Dirichlet sampling)

These adjustments are applied as corrections to the raw data or model
parameters, with full documentation of the source and magnitude.
"""

import numpy as np

# ---------------------------------------------------------------------------
# 1. CLSI vs EUCAST BREAKPOINT HARMONISATION
# ---------------------------------------------------------------------------
# ATLAS uses CLSI 2026 (M100-ED36). AGAR uses EUCAST January 2024.
# For most drugs, breakpoints are equivalent. For pip-tazo in
# Enterobacterales, EUCAST is stricter (S ≤8 mg/L) vs CLSI (S ≤16/4 mg/L).
#
# Published data (Kahlmeter & Turnidge 2022 JAC, EUCAST vs CLSI comparison)
# shows pip-tazo susceptibility is ~3-6% lower under EUCAST for E. coli
# and K. pneumoniae.
#
# Format: (pathogen_pattern, drug) -> correction_pp
# Positive = EUCAST reports lower susceptibility than CLSI by this many pp.
# When mixing AGAR (EUCAST) with ATLAS (CLSI), adjust AGAR upward by this
# amount before combining, or adjust ATLAS downward.

BREAKPOINT_CORRECTIONS = {
    # pip-tazo: EUCAST S ≤8 vs CLSI S ≤16/4 — ~4pp difference
    ("Escherichia coli", "piperacillin_tazobactam"): 0.04,
    ("Klebsiella pneumoniae", "piperacillin_tazobactam"): 0.05,
    # Other drugs where CLSI/EUCAST diverge for our organisms:
    # Most cephalosporins, carbapenems, aminoglycosides: equivalent
    # Ciprofloxacin: EUCAST slightly stricter for Enterobacterales (~1pp)
    ("Escherichia coli", "ciprofloxacin"): 0.01,
    ("Klebsiella pneumoniae", "ciprofloxacin"): 0.01,
}


def apply_breakpoint_correction(
    mu_agar: float,
    pathogen: str,
    drug: str,
    direction: str = "eucast_to_clsi",
) -> float:
    """Adjust susceptibility estimate for breakpoint differences."""
    import math
    try:
        mu_agar = float(mu_agar)
        if math.isnan(mu_agar):
            return mu_agar
    except (TypeError, ValueError):
        return mu_agar

    correction = BREAKPOINT_CORRECTIONS.get((pathogen, drug), 0.0)
    if direction == "eucast_to_clsi":
        return min(1.0, mu_agar + correction)
    elif direction == "clsi_to_eucast":
        return max(0.0, mu_agar - correction)
    return mu_agar


# ---------------------------------------------------------------------------
# 2. COMMUNITY vs HOSPITAL-ONSET SUSCEPTIBILITY CORRECTION
# ---------------------------------------------------------------------------
# ATLAS includes mixed community and hospital-onset infections. Our syndromes
# are community-acquired. Hospital-onset infections have higher resistance
# due to prior antibiotic exposure and nosocomial transmission.
#
# Published data on the difference (AGAR GnSOP, AURA reports):
# Community-onset E. coli is typically 3-8% more susceptible than hospital-
# onset for most drugs. For S. aureus, community MRSA rate is lower than
# hospital MRSA rate.
#
# We apply a correction to the ATLAS aggregate to estimate community-onset
# susceptibility. This will be replaced by direct stratification when
# Vivli isolate-level data is available.

# Format: (pathogen, drug) -> pp increase for community-onset vs aggregate
COMMUNITY_ONSET_CORRECTIONS = {
    # E. coli — community isolates are ~5pp more susceptible on average
    ("Escherichia coli", "ceftriaxone"): 0.04,
    ("Escherichia coli", "ceftazidime"): 0.04,
    ("Escherichia coli", "ciprofloxacin"): 0.05,
    ("Escherichia coli", "amoxicillin_clavulanate"): 0.03,
    ("Escherichia coli", "piperacillin_tazobactam"): 0.02,
    ("Escherichia coli", "gentamicin"): 0.03,
    ("Escherichia coli", "meropenem"): 0.001,  # negligible — already ~100%
    # K. pneumoniae — similar pattern, slightly smaller magnitude
    ("Klebsiella pneumoniae", "ceftriaxone"): 0.03,
    ("Klebsiella pneumoniae", "ceftazidime"): 0.03,
    ("Klebsiella pneumoniae", "ciprofloxacin"): 0.03,
    ("Klebsiella pneumoniae", "amoxicillin_clavulanate"): 0.02,
    ("Klebsiella pneumoniae", "piperacillin_tazobactam"): 0.02,
    ("Klebsiella pneumoniae", "gentamicin"): 0.02,
    ("Klebsiella pneumoniae", "meropenem"): 0.001,
    # P. aeruginosa — less clear community/hospital distinction
    ("Pseudomonas aeruginosa", "ciprofloxacin"): 0.02,
    ("Pseudomonas aeruginosa", "piperacillin_tazobactam"): 0.02,
    ("Pseudomonas aeruginosa", "meropenem"): 0.01,
    # S. aureus — community MRSA rate ~12% vs hospital ~20%
    # This affects oxacillin-dependent drugs but not vancomycin/gentamicin
    ("Staphylococcus aureus", "ciprofloxacin"): 0.02,
    # S. pneumoniae — minimal community/hospital difference for IPD
}


def apply_community_onset_correction(
    mu_aggregate: float,
    pathogen: str,
    drug: str,
) -> float:
    """Adjust aggregate susceptibility upward for community-acquired infections."""
    correction = COMMUNITY_ONSET_CORRECTIONS.get((pathogen, drug), 0.0)
    return min(0.999, mu_aggregate + correction)


# ---------------------------------------------------------------------------
# 3. CO-RESISTANCE CORRELATION FOR COMBINATION REGIMENS
# ---------------------------------------------------------------------------
# When computing P(S to A AND B) for combinations, the independence
# assumption P(S_A) * P(S_B) is incorrect when resistance mechanisms
# are correlated (e.g., ESBL + fluoroquinolone co-resistance).
#
# Correlation factor rho: P(S_A and S_B) = P(S_A) * P(S_B) + rho * sigma_A * sigma_B
# where sigma_i = sqrt(P(S_i) * (1 - P(S_i)))
#
# rho > 0 means co-resistance (if R to A, more likely R to B)
# rho = 0 means independence
#
# Published co-resistance data (AGAR, AURA):
# - ESBL E. coli: ~60-70% co-resistant to ciprofloxacin, ~30% to gentamicin
# - MRSA: ~30% co-resistant to ciprofloxacin, ~13% to gentamicin

CO_RESISTANCE = {
    # (pathogen, drug_A, drug_B) -> rho (correlation coefficient)
    # Positive rho = co-resistance (both R together more than expected)
    # For P(both S), co-resistance means P(both S) > independence predicts
    # because S to both is also correlated.
    ("Escherichia coli", "ceftriaxone", "ciprofloxacin"): 0.35,
    ("Escherichia coli", "ceftriaxone", "gentamicin"): 0.20,
    ("Escherichia coli", "ceftriaxone", "piperacillin_tazobactam"): 0.30,
    ("Escherichia coli", "ciprofloxacin", "gentamicin"): 0.15,
    ("Klebsiella pneumoniae", "ceftriaxone", "ciprofloxacin"): 0.30,
    ("Klebsiella pneumoniae", "ceftriaxone", "gentamicin"): 0.20,
    # Cross-class combinations with low/no expected correlation
    ("Escherichia coli", "piperacillin_tazobactam", "vancomycin"): 0.0,
    ("Staphylococcus aureus", "piperacillin_tazobactam", "vancomycin"): 0.0,
    ("Escherichia coli", "ceftriaxone", "vancomycin"): 0.0,
    ("Escherichia coli", "meropenem", "vancomycin"): 0.0,
}


def get_co_resistance_rho(
    pathogen: str,
    drug_a: str,
    drug_b: str,
) -> float:
    """Look up co-resistance correlation between two drugs for a pathogen.

    Returns rho (correlation coefficient). Checks both orderings.
    """
    rho = CO_RESISTANCE.get((pathogen, drug_a, drug_b))
    if rho is not None:
        return rho
    rho = CO_RESISTANCE.get((pathogen, drug_b, drug_a))
    if rho is not None:
        return rho
    return 0.0  # assume independence if not specified


def compute_joint_susceptibility_correlated(
    p_s_a: float,
    p_s_b: float,
    rho: float,
) -> float:
    """Compute P(S to A AND S to B) accounting for co-resistance correlation.

    Uses the bivariate normal copula approximation:
    P(S_A and S_B) ≈ P(S_A) * P(S_B) + rho * sqrt(P(S_A)(1-P(S_A)) * P(S_B)(1-P(S_B)))

    With co-resistance (rho > 0), joint susceptibility is HIGHER than
    independence because susceptible isolates tend to be susceptible to
    both drugs (and resistant isolates tend to be resistant to both).
    """
    if rho == 0:
        return p_s_a * p_s_b

    sigma_a = (p_s_a * (1 - p_s_a)) ** 0.5
    sigma_b = (p_s_b * (1 - p_s_b)) ** 0.5
    joint = p_s_a * p_s_b + rho * sigma_a * sigma_b

    # Clamp to valid probability range
    return max(0.0, min(1.0, joint))


# ---------------------------------------------------------------------------
# 4. PATHOGEN PROBABILITY UNCERTAINTY (Dirichlet)
# ---------------------------------------------------------------------------
# Instead of using fixed P(pathogen|syndrome), we model pathogen
# probabilities as uncertain using a Dirichlet distribution.
# The concentration parameters are set so the expected values match
# the point estimates but uncertainty is propagated.

def sample_pathogen_probabilities(
    base_probs: list[float],
    concentration: float = 50.0,
    rng: np.random.Generator | None = None,
) -> list[float]:
    """Sample pathogen probabilities from a Dirichlet distribution.

    Args:
        base_probs: Expected probability for each pathogen (must sum to ≤1).
        concentration: Total concentration parameter. Higher = less uncertainty.
            50 ≈ "fairly confident in the proportions"
            10 ≈ "uncertain, could vary substantially"
        rng: Random number generator.

    Returns:
        Sampled probabilities (same length as base_probs, sums to ≤1).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Add residual probability mass for organisms not modelled
    total = sum(base_probs)
    if total < 1.0:
        probs_with_residual = list(base_probs) + [1.0 - total]
    else:
        probs_with_residual = list(base_probs)

    # Dirichlet alpha = concentration * base_probability
    alphas = [concentration * p for p in probs_with_residual]

    # Ensure all alphas > 0
    alphas = [max(a, 0.01) for a in alphas]

    sampled = rng.dirichlet(alphas)

    # Return only the modelled pathogens (drop residual)
    return list(sampled[: len(base_probs)])


# ---------------------------------------------------------------------------
# 5. SEVERITY-WEIGHTED UTILITY
# ---------------------------------------------------------------------------

# Severity levels and their effect on w_susceptibility
SEVERITY_MULTIPLIERS = {
    "stable": 1.0,       # stable illness — standard weighting
    "moderate": 1.5,     # hospitalised, unwell — susceptibility matters more
    "severe": 2.0,       # sepsis / ICU — susceptibility critical
    "critical": 3.0,     # septic shock / imminent death — maximise coverage
}

# Default severity per syndrome
SYNDROME_SEVERITY = {
    "cap_moderate": "moderate",
    "cap_severe": "severe",
    "uti_pyelonephritis": "moderate",
    "intra_abdominal": "moderate",
    "ssti_severe": "severe",
    "bacteraemia_unknown": "severe",
    "meningitis": "critical",
}


def get_severity_multiplier(
    syndrome_key: str,
    override: str | None = None,
) -> float:
    """Get the susceptibility weight multiplier for clinical severity.

    In critical illness, susceptibility matters more than collateral damage
    (better to give a broad-spectrum antibiotic that works than a narrow-
    spectrum one that might not). In stable illness, you can afford to
    prioritise stewardship.
    """
    severity = override or SYNDROME_SEVERITY.get(syndrome_key, "moderate")
    return SEVERITY_MULTIPLIERS.get(severity, 1.0)


# ---------------------------------------------------------------------------
# 6. NON-LINEAR (SIGMOID) SUSCEPTIBILITY UTILITY
# ---------------------------------------------------------------------------

def sigmoid_susceptibility_utility(
    p_susceptible: float,
    threshold: float = 0.80,
    steepness: float = 20.0,
) -> float:
    """Non-linear susceptibility utility using a sigmoid function.

    Captures the clinical threshold effect:
    - Above ~90%: near-full utility (drug is reliably effective)
    - Around threshold (~80%): utility drops steeply
    - Below ~70%: near-zero utility (drug shouldn't be used empirically)

    Args:
        p_susceptible: Expected probability of susceptibility.
        threshold: Midpoint of the sigmoid (50% utility).
        steepness: Controls sharpness of the transition. Higher = sharper.

    Returns:
        Utility in [0, 1].
    """
    # Logistic sigmoid centered at threshold
    exponent = -steepness * (p_susceptible - threshold)
    # Clamp to avoid overflow
    exponent = max(-500, min(500, exponent))
    return 1.0 / (1.0 + np.exp(exponent))


# Severity-dependent thresholds: sicker patients need higher susceptibility
SEVERITY_THRESHOLDS = {
    "stable": 0.75,
    "moderate": 0.80,
    "severe": 0.85,
    "critical": 0.90,
}


def get_severity_threshold(
    syndrome_key: str,
    override: str | None = None,
) -> float:
    """Get the susceptibility threshold for sigmoid utility."""
    severity = override or SYNDROME_SEVERITY.get(syndrome_key, "moderate")
    return SEVERITY_THRESHOLDS.get(severity, 0.80)


# ---------------------------------------------------------------------------
# 7. OR-BASED COMBINATION COVERAGE
# ---------------------------------------------------------------------------

def compute_or_susceptibility(
    drug_susceptibilities: dict[str, float],
    pathogen: str,
) -> float:
    """Compute P(at least one drug effective) for a combination regimen.

    P(at least one S) = 1 - product(1 - P(S_d)) for each drug d,
    adjusted for co-resistance correlation.

    This is the correct model for empirical therapy where the intent
    is redundancy/coverage rather than synergistic killing.
    """
    if not drug_susceptibilities:
        return 0.0
    if len(drug_susceptibilities) == 1:
        return list(drug_susceptibilities.values())[0]

    drugs = list(drug_susceptibilities.keys())
    p_a = drug_susceptibilities[drugs[0]]
    p_b = drug_susceptibilities[drugs[1]]
    rho = get_co_resistance_rho(pathogen, drugs[0], drugs[1])

    # P(both R) with correlation
    p_r_a = 1 - p_a
    p_r_b = 1 - p_b
    sigma_ra = (p_r_a * (1 - p_r_a)) ** 0.5
    sigma_rb = (p_r_b * (1 - p_r_b)) ** 0.5
    p_both_r = p_r_a * p_r_b + rho * sigma_ra * sigma_rb
    p_both_r = max(0.0, min(1.0, p_both_r))

    # P(at least one S) = 1 - P(both R)
    return 1.0 - p_both_r


# ---------------------------------------------------------------------------
# 8. GRAM STAIN CONDITIONAL PATHOGEN UPDATE
# ---------------------------------------------------------------------------

# Gram stain result → likelihood ratio for each pathogen
# P(Gram stain result | pathogen) — how likely is this Gram stain if the
# pathogen is the true cause?
GRAM_STAIN_LIKELIHOODS = {
    "gpc_clusters": {
        # Gram-positive cocci in clusters → S. aureus
        "Staphylococcus aureus": 0.90,
        "Streptococcus pneumoniae": 0.02,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gpc_chains": {
        # Gram-positive cocci in chains → Streptococcus
        "Staphylococcus aureus": 0.05,
        "Streptococcus pneumoniae": 0.85,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gpc_diplococci": {
        # Gram-positive diplococci → S. pneumoniae
        "Staphylococcus aureus": 0.05,
        "Streptococcus pneumoniae": 0.90,
        "Escherichia coli": 0.01,
        "Klebsiella pneumoniae": 0.01,
        "Pseudomonas aeruginosa": 0.01,
    },
    "gnr": {
        # Gram-negative rods → Enterobacterales or Pseudomonas
        "Staphylococcus aureus": 0.01,
        "Streptococcus pneumoniae": 0.01,
        "Escherichia coli": 0.40,
        "Klebsiella pneumoniae": 0.25,
        "Pseudomonas aeruginosa": 0.20,
    },
    "none": {
        # No Gram stain / not done — no update (uniform likelihood)
        "Staphylococcus aureus": 1.0,
        "Streptococcus pneumoniae": 1.0,
        "Escherichia coli": 1.0,
        "Klebsiella pneumoniae": 1.0,
        "Pseudomonas aeruginosa": 1.0,
    },
}

GRAM_STAIN_DISPLAY = {
    "none": "Not done / not available",
    "gpc_clusters": "Gram-positive cocci in clusters (likely Staphylococcus)",
    "gpc_chains": "Gram-positive cocci in chains (likely Streptococcus)",
    "gpc_diplococci": "Gram-positive diplococci (likely S. pneumoniae)",
    "gnr": "Gram-negative rods (likely Enterobacterales / Pseudomonas)",
}


def update_pathogen_probabilities_gram_stain(
    base_probs: list[dict],
    gram_stain: str,
) -> list[dict]:
    """Update pathogen probabilities using Gram stain via Bayes' rule.

    P(pathogen | Gram stain) ∝ P(Gram stain | pathogen) × P(pathogen)

    Args:
        base_probs: List of {"species": str, "probability": float} dicts.
        gram_stain: Key into GRAM_STAIN_LIKELIHOODS.

    Returns:
        Updated list with adjusted probabilities (normalised to same total).
    """
    if gram_stain == "none" or gram_stain not in GRAM_STAIN_LIKELIHOODS:
        return base_probs

    likelihoods = GRAM_STAIN_LIKELIHOODS[gram_stain]
    original_total = sum(p["probability"] for p in base_probs)

    # Compute unnormalised posterior for each pathogen
    updated = []
    for entry in base_probs:
        species = entry["species"]
        prior_prob = entry["probability"]
        likelihood = likelihoods.get(species, 0.5)  # default: uninformative
        posterior_unnorm = prior_prob * likelihood
        updated.append({
            "species": species,
            "probability": posterior_unnorm,
        })

    # Normalise to preserve original total probability mass
    new_total = sum(p["probability"] for p in updated)
    if new_total > 0:
        scale = original_total / new_total
        for p in updated:
            p["probability"] = p["probability"] * scale

    return updated
