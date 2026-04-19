"""Unit tests for regional prior construction."""

import numpy as np
import pytest

from src.priors.build_regional_priors import (
    apply_australian_upweighting,
    build_prior,
    compute_drug_specific_sigma,
    mu_sigma_to_beta_params,
)


class TestMuSigmaToBeta:
    """Test conversion from (mean, SD) to Beta(alpha, beta)."""

    def test_known_values(self):
        """Beta(2, 2) has mean=0.5, var=1/20, SD≈0.2236."""
        alpha, beta = mu_sigma_to_beta_params(0.5, np.sqrt(1 / 20))
        assert abs(alpha - 2.0) < 1e-6
        assert abs(beta - 2.0) < 1e-6

    def test_high_mean(self):
        """High mu should give alpha >> beta."""
        alpha, beta = mu_sigma_to_beta_params(0.9, 0.05)
        assert alpha > beta

    def test_low_mean(self):
        """Low mu should give alpha << beta."""
        alpha, beta = mu_sigma_to_beta_params(0.1, 0.05)
        assert alpha < beta

    def test_variance_too_large_caps_sigma(self):
        """When sigma exceeds max for Beta, it is capped rather than erroring."""
        alpha, beta = mu_sigma_to_beta_params(0.5, 0.6)
        # Should produce valid Beta params (sigma capped at 90% of max)
        assert alpha > 0
        assert beta > 0

    def test_extreme_mu_clamped(self):
        """mu=0 or mu=1 should be clamped to (0.001, 0.999)."""
        alpha, beta = mu_sigma_to_beta_params(0.0, 0.05)
        assert alpha > 0 and beta > 0
        alpha, beta = mu_sigma_to_beta_params(1.0, 0.05)
        assert alpha > 0 and beta > 0


class TestAustralianUpweighting:
    def test_no_aus_data_returns_atlas(self):
        assert apply_australian_upweighting(0.85, None) == 0.85

    def test_default_weighting(self):
        result = apply_australian_upweighting(0.90, 0.80, w_aus=0.6)
        expected = 0.6 * 0.80 + 0.4 * 0.90
        assert abs(result - expected) < 1e-10

    def test_w_aus_zero_returns_atlas(self):
        result = apply_australian_upweighting(0.90, 0.80, w_aus=0.0)
        assert abs(result - 0.90) < 1e-10

    def test_w_aus_one_returns_aus(self):
        result = apply_australian_upweighting(0.90, 0.80, w_aus=1.0)
        assert abs(result - 0.80) < 1e-10


class TestBuildPrior:
    def test_downweighting(self):
        """Effective alpha/beta should be scaled by downweight factor."""
        prior = build_prior(
            mu_atlas=0.85,
            n_isolates=500,
            pathogen="E. coli",
            drug="ceftriaxone",
            downweight_factor=0.5,
        )
        assert abs(prior.alpha_effective - prior.alpha * 0.5) < 1e-10
        assert abs(prior.beta_effective - prior.beta * 0.5) < 1e-10

    def test_source_atlas_only(self):
        prior = build_prior(
            mu_atlas=0.85, n_isolates=500, pathogen="E. coli", drug="ceftriaxone"
        )
        assert prior.source == "ATLAS"

    def test_source_with_aus(self):
        prior = build_prior(
            mu_atlas=0.85,
            n_isolates=500,
            pathogen="E. coli",
            drug="ceftriaxone",
            mu_aus=0.80,
        )
        assert prior.source == "ATLAS+AGAR/NSW"


class TestDrugSpecificSigma:
    def test_sigma_at_half(self):
        """At mu=0.5, sigma should equal sigma_base."""
        assert abs(compute_drug_specific_sigma(0.5, 0.05) - 0.05) < 1e-10

    def test_sigma_decreases_near_1(self):
        """Near mu=1.0, sigma should be much smaller than sigma_base."""
        sigma_high = compute_drug_specific_sigma(0.99, 0.05)
        assert sigma_high < 0.02

    def test_sigma_decreases_near_0(self):
        """Near mu=0.0, sigma should be much smaller than sigma_base."""
        sigma_low = compute_drug_specific_sigma(0.01, 0.05)
        assert sigma_low < 0.02

    def test_monotonic_away_from_half(self):
        """Sigma should decrease as mu moves away from 0.5."""
        s50 = compute_drug_specific_sigma(0.5, 0.05)
        s80 = compute_drug_specific_sigma(0.8, 0.05)
        s95 = compute_drug_specific_sigma(0.95, 0.05)
        s99 = compute_drug_specific_sigma(0.99, 0.05)
        assert s50 > s80 > s95 > s99
