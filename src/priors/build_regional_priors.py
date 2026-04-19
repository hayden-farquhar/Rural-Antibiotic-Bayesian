"""Build Beta(alpha, beta) regional priors from ATLAS and Australian surveillance data.

Prior construction steps (per pre-registration, with amendment for drug-specific sigma):
1. Extract proportion susceptible (mu_atlas) from ATLAS Oceania.
2. Estimate between-hospital variance: drug-specific sigma derived from
   sigma_base scaled by sqrt(mu*(1-mu)) / sqrt(0.25), so drugs near 50%
   susceptibility get sigma_base and drugs near 0%/100% get proportionally
   smaller sigma. This replaces the flat SD=0.05 to fix CrI calibration
   for near-certain drugs (amendment logged in OSF registration).
3. Australian upweighting: mu = w_aus * mu_aus + (1 - w_aus) * mu_atlas.
4. Convert (mu, sigma^2) to Beta(alpha, beta).
5. Convenience-sample downweighting: alpha_eff = alpha * d, beta_eff = beta * d.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


@dataclass
class RegionalPrior:
    pathogen: str
    drug: str
    region: str
    alpha: float
    beta: float
    alpha_effective: float
    beta_effective: float
    mu: float
    sigma: float
    downweight_factor: float
    n_isolates: int
    year_range: str
    source: str


def mu_sigma_to_beta_params(mu: float, sigma: float) -> tuple[float, float]:
    """Convert mean and SD to Beta distribution parameters.

    alpha = mu * (mu*(1-mu)/sigma^2 - 1)
    beta  = (1-mu) * (mu*(1-mu)/sigma^2 - 1)

    When mu is very close to 0 or 1, the maximum possible SD for a Beta
    distribution is sqrt(mu*(1-mu)), which can be smaller than the requested
    sigma. In these cases, sigma is capped at 90% of the theoretical maximum
    to produce a valid but concentrated prior.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    # Clamp mu away from exact 0/1 boundaries (e.g. vancomycin at 100%S)
    mu = max(0.001, min(0.999, mu))

    max_sd = (mu * (1 - mu)) ** 0.5
    if sigma >= max_sd:
        sigma = max_sd * 0.9  # cap at 90% of max to ensure valid Beta

    variance = sigma**2
    common = mu * (1 - mu) / variance - 1

    alpha = mu * common
    beta = (1 - mu) * common
    return alpha, beta


def apply_australian_upweighting(
    mu_atlas: float,
    mu_aus: Optional[float],
    w_aus: float = 0.6,
) -> float:
    """Weighted mean of Australian and ATLAS susceptibility estimates."""
    if mu_aus is None:
        return mu_atlas
    return w_aus * mu_aus + (1 - w_aus) * mu_atlas


def compute_drug_specific_sigma(mu: float, sigma_base: float = 0.05) -> float:
    """Compute drug-specific sigma scaled by the natural binomial SD.

    For a drug at mu susceptibility, the natural scale of variation is
    sqrt(mu*(1-mu)).  We scale sigma_base (defined at mu=0.5 where
    sqrt(0.25)=0.5) proportionally, so drugs near 100% or 0% get a
    smaller sigma that respects the Beta distribution's constraints.

    This ensures priors for near-certain drugs (e.g. meropenem 99.8%,
    vancomycin 100%) have appropriately narrow variance rather than
    being artificially capped.
    """
    mu_clamped = max(0.001, min(0.999, mu))
    natural_sd = (mu_clamped * (1 - mu_clamped)) ** 0.5
    # Scale relative to the reference point (mu=0.5, natural_sd=0.5)
    sigma = sigma_base * (natural_sd / 0.5)
    return sigma


def build_prior(
    mu_atlas: float,
    n_isolates: int,
    pathogen: str,
    drug: str,
    region: str = "Oceania",
    year_range: str = "2018-2024",
    mu_aus: Optional[float] = None,
    w_aus: float = 0.6,
    sigma_base: float = 0.05,
    downweight_factor: float = 0.5,
) -> RegionalPrior:
    """Build a single regional prior for one pathogen x drug combination."""
    import math
    mu_atlas = float(mu_atlas)
    if mu_aus is not None:
        try:
            mu_aus = float(mu_aus)
            if math.isnan(mu_aus):
                mu_aus = None
        except (TypeError, ValueError):
            mu_aus = None
    mu = apply_australian_upweighting(mu_atlas, mu_aus, w_aus)
    sigma = compute_drug_specific_sigma(mu, sigma_base)
    alpha, beta = mu_sigma_to_beta_params(mu, sigma)
    alpha_eff = alpha * downweight_factor
    beta_eff = beta * downweight_factor

    source_parts = ["ATLAS"]
    if mu_aus is not None:
        source_parts.append("AGAR/NSW")
    source = "+".join(source_parts)

    return RegionalPrior(
        pathogen=pathogen,
        drug=drug,
        region=region,
        alpha=alpha,
        beta=beta,
        alpha_effective=alpha_eff,
        beta_effective=beta_eff,
        mu=mu,
        sigma=sigma,
        downweight_factor=downweight_factor,
        n_isolates=n_isolates,
        year_range=year_range,
        source=source,
    )


def save_priors(priors: list[RegionalPrior], output_path: Path) -> None:
    """Save regional priors to YAML."""
    data = {}
    for p in priors:
        key = f"{p.pathogen}__{p.drug}"
        data[key] = {
            "pathogen": p.pathogen,
            "drug": p.drug,
            "region": p.region,
            "alpha": round(p.alpha, 4),
            "beta": round(p.beta, 4),
            "alpha_effective": round(p.alpha_effective, 4),
            "beta_effective": round(p.beta_effective, 4),
            "mu": round(p.mu, 4),
            "sigma": round(p.sigma, 4),
            "downweight_factor": p.downweight_factor,
            "n_isolates": p.n_isolates,
            "year_range": p.year_range,
            "source": p.source,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def load_priors(path: Path) -> dict[str, dict]:
    """Load regional priors from YAML."""
    with open(path) as f:
        return yaml.safe_load(f)
