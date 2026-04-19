"""Hierarchical Beta-Binomial conjugate model for hospital susceptibility.

Model (per pre-registration):
    theta_hospital ~ Beta(alpha_eff, beta_eff)
    k_local | theta_hospital ~ Binomial(n_local, theta_hospital)

Posterior (conjugate):
    theta_hospital | data ~ Beta(alpha_eff + k_local, beta_eff + n_local - k_local)
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class PosteriorSummary:
    """Summary of the posterior distribution for hospital susceptibility."""

    pathogen: str
    drug: str
    prior_alpha: float
    prior_beta: float
    n_local: int
    k_local: int
    posterior_alpha: float
    posterior_beta: float
    posterior_mean: float
    posterior_median: float
    cri_lower: float  # 2.5th percentile
    cri_upper: float  # 97.5th percentile
    prior_weight: float  # fraction of posterior info from prior

    @property
    def posterior_sd(self) -> float:
        a, b = self.posterior_alpha, self.posterior_beta
        return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


def compute_posterior(
    pathogen: str,
    drug: str,
    alpha_prior: float,
    beta_prior: float,
    n_local: int,
    k_local: int,
) -> PosteriorSummary:
    """Compute conjugate Beta-Binomial posterior.

    Args:
        pathogen: Organism name.
        drug: Antibiotic name.
        alpha_prior: Effective prior alpha (after downweighting).
        beta_prior: Effective prior beta (after downweighting).
        n_local: Number of local isolates tested.
        k_local: Number susceptible locally.

    Returns:
        PosteriorSummary with posterior distribution parameters and summaries.
    """
    if n_local < 0:
        raise ValueError("n_local must be non-negative")
    if k_local < 0 or k_local > n_local:
        raise ValueError("k_local must be in [0, n_local]")
    if alpha_prior <= 0 or beta_prior <= 0:
        raise ValueError("Prior parameters must be positive")

    post_alpha = alpha_prior + k_local
    post_beta = beta_prior + (n_local - k_local)

    dist = stats.beta(post_alpha, post_beta)

    # Prior weight: fraction of effective sample size from prior
    prior_effective_n = alpha_prior + beta_prior
    total_effective_n = prior_effective_n + n_local
    prior_weight = prior_effective_n / total_effective_n

    return PosteriorSummary(
        pathogen=pathogen,
        drug=drug,
        prior_alpha=alpha_prior,
        prior_beta=beta_prior,
        n_local=n_local,
        k_local=k_local,
        posterior_alpha=post_alpha,
        posterior_beta=post_beta,
        posterior_mean=float(dist.mean()),
        posterior_median=float(dist.median()),
        cri_lower=float(dist.ppf(0.025)),
        cri_upper=float(dist.ppf(0.975)),
        prior_weight=prior_weight,
    )


def propagate_correlated_updates(
    posteriors: dict[str, "PosteriorSummary"],
    local_data: dict[str, tuple[int, int]],
    priors: dict[str, dict],
) -> dict[str, "PosteriorSummary"]:
    """Propagate local observations to correlated drugs via co-resistance.

    If local data for drug A shows lower-than-expected susceptibility,
    adjust the posterior for correlated drug B downward proportionally.

    This is an approximate adjustment — a full multivariate model would
    be more rigorous but requires isolate-level data (Vivli).

    Args:
        posteriors: Current posteriors keyed by "species__drug".
        local_data: Local antibiogram entries keyed by "species__drug" -> (n, k).
        priors: Prior data keyed by "species__drug" with "mu" field.

    Returns:
        Updated posteriors dict with correlated adjustments applied.
    """
    from src.decision.adjustments import get_co_resistance_rho

    updated = dict(posteriors)

    for key_observed, (n, k) in local_data.items():
        if n == 0:
            continue

        parts = key_observed.split("__")
        if len(parts) != 2:
            continue
        species, drug_observed = parts

        # How much did the observed drug deviate from its prior?
        prior_data = priors.get(key_observed)
        if prior_data is None:
            continue
        prior_mu = prior_data["mu"]
        observed_rate = k / n
        deviation = observed_rate - prior_mu  # negative = more resistant than expected

        if abs(deviation) < 0.02:
            continue  # negligible deviation, don't propagate noise

        # Propagate to correlated drugs
        for key_target, post in updated.items():
            if key_target == key_observed:
                continue
            target_parts = key_target.split("__")
            if len(target_parts) != 2:
                continue
            target_species, target_drug = target_parts
            if target_species != species:
                continue

            # Only propagate to drugs without their own local data
            if key_target in local_data and local_data[key_target][0] > 0:
                continue

            rho = get_co_resistance_rho(species, drug_observed, target_drug)
            if rho <= 0:
                continue

            # Adjust target posterior mean by rho * deviation
            adjustment = rho * deviation
            target_prior = priors.get(key_target)
            if target_prior is None:
                continue

            # Create adjusted posterior by shifting the mean
            # Use the existing posterior's alpha/beta as a base
            current_mean = post.posterior_mean
            adjusted_mean = max(0.01, min(0.99, current_mean + adjustment))

            # Re-parameterise: keep the same effective n but shift the mean
            effective_n = post.posterior_alpha + post.posterior_beta
            new_alpha = adjusted_mean * effective_n
            new_beta = (1 - adjusted_mean) * effective_n

            adjusted_post = compute_posterior(
                target_species, target_drug,
                new_alpha, new_beta, 0, 0  # no additional data, just re-centred
            )
            # Preserve the original prior weight info
            adjusted_post.prior_alpha = post.prior_alpha
            adjusted_post.prior_beta = post.prior_beta
            adjusted_post.n_local = post.n_local
            adjusted_post.k_local = post.k_local

            updated[key_target] = adjusted_post

    return updated


def apply_antibiogram_decay(
    n_local: int,
    k_local: int,
    age_months: int,
    half_life_months: float = 12.0,
) -> tuple[int, int]:
    """Downweight local antibiogram data based on its age.

    Older antibiograms are less reliable due to evolving resistance patterns.
    We apply exponential decay to the effective sample size, treating old
    data as if fewer isolates were tested.

    Args:
        n_local: Number of isolates tested.
        k_local: Number susceptible.
        age_months: Age of the antibiogram in months.
        half_life_months: Number of months for data to lose half its weight.
            Default 12 months — a 1-year-old antibiogram contributes half
            its original weight.

    Returns:
        (n_effective, k_effective) — decayed counts, rounded to integers.
    """
    if age_months <= 0:
        return n_local, k_local

    decay_factor = 0.5 ** (age_months / half_life_months)
    n_effective = max(0, round(n_local * decay_factor))
    k_effective = max(0, min(n_effective, round(k_local * decay_factor)))

    return n_effective, k_effective


def prob_above_threshold(
    posterior: PosteriorSummary,
    threshold: float = 0.80,
) -> float:
    """Probability that true susceptibility exceeds a clinical threshold.

    Common thresholds: 0.80 (adequate), 0.90 (preferred for empirical therapy).
    """
    dist = stats.beta(posterior.posterior_alpha, posterior.posterior_beta)
    return float(1 - dist.cdf(threshold))
