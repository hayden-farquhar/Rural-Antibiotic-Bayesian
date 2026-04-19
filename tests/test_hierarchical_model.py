"""Unit tests for hierarchical Beta-Binomial model.

Tests per pre-registration:
- n_local=0 → posterior = regional prior
- n_local=1000, k_local=1000 → posterior concentrates near 1.0
- Consistency with conjugate analytical posterior
"""

import numpy as np
import pytest

from src.bayesian.hierarchical_model import (
    PosteriorSummary,
    compute_posterior,
    prob_above_threshold,
)


class TestConjugatePosterior:
    """Verify Beta-Binomial conjugate update is analytically correct."""

    def test_no_local_data_returns_prior(self):
        """With n_local=0, posterior should equal the prior exactly."""
        result = compute_posterior(
            pathogen="E. coli",
            drug="ceftriaxone",
            alpha_prior=10.0,
            beta_prior=2.0,
            n_local=0,
            k_local=0,
        )
        assert result.posterior_alpha == 10.0
        assert result.posterior_beta == 2.0
        assert abs(result.posterior_mean - 10.0 / 12.0) < 1e-10

    def test_large_local_data_dominates(self):
        """With n_local=1000, k=1000, posterior should concentrate near 1.0."""
        result = compute_posterior(
            pathogen="E. coli",
            drug="ceftriaxone",
            alpha_prior=5.0,
            beta_prior=5.0,
            n_local=1000,
            k_local=1000,
        )
        assert result.posterior_mean > 0.99
        assert result.cri_lower > 0.98

    def test_conjugate_update_formula(self):
        """Verify alpha_post = alpha + k, beta_post = beta + (n - k)."""
        result = compute_posterior(
            pathogen="S. aureus",
            drug="vancomycin",
            alpha_prior=8.0,
            beta_prior=2.0,
            n_local=20,
            k_local=15,
        )
        assert result.posterior_alpha == 8.0 + 15
        assert result.posterior_beta == 2.0 + 5

    def test_prior_weight_no_data(self):
        """Prior weight should be 1.0 when no local data."""
        result = compute_posterior(
            pathogen="E. coli",
            drug="ceftriaxone",
            alpha_prior=10.0,
            beta_prior=2.0,
            n_local=0,
            k_local=0,
        )
        assert abs(result.prior_weight - 1.0) < 1e-10

    def test_prior_weight_decreases_with_data(self):
        """Prior weight should decrease as local data accumulates."""
        r10 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 8)
        r100 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 100, 80)
        r1000 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 1000, 800)

        assert r10.prior_weight > r100.prior_weight > r1000.prior_weight
        assert r1000.prior_weight < 0.01  # prior nearly irrelevant

    def test_credible_interval_contains_mean(self):
        """95% CrI should contain the posterior mean."""
        result = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 30, 25)
        assert result.cri_lower < result.posterior_mean < result.cri_upper

    def test_credible_interval_narrows_with_data(self):
        """CrI should narrow as local data increases."""
        r10 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 8)
        r100 = compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 100, 80)
        width_10 = r10.cri_upper - r10.cri_lower
        width_100 = r100.cri_upper - r100.cri_lower
        assert width_100 < width_10

    def test_shrinkage_toward_prior(self):
        """With sparse local data, posterior should shrink toward prior mean."""
        prior_mean = 0.9  # alpha=18, beta=2 → mean=0.9
        local_rate = 5 / 10  # 50% — very different from prior

        result = compute_posterior("E. coli", "ceftriaxone", 18.0, 2.0, 10, 5)

        # Posterior mean should be between local rate and prior mean,
        # closer to prior because n_local is small relative to prior strength
        assert local_rate < result.posterior_mean < prior_mean


class TestProbAboveThreshold:
    """Test clinical threshold probability calculations."""

    def test_high_susceptibility(self):
        """Strong evidence of high susceptibility → high prob above 0.80."""
        post = compute_posterior("E. coli", "ceftriaxone", 90.0, 10.0, 0, 0)
        p = prob_above_threshold(post, threshold=0.80)
        assert p > 0.95

    def test_low_susceptibility(self):
        """Evidence of low susceptibility → low prob above 0.80."""
        post = compute_posterior("E. coli", "ceftriaxone", 3.0, 7.0, 0, 0)
        p = prob_above_threshold(post, threshold=0.80)
        assert p < 0.05

    def test_threshold_monotonicity(self):
        """Higher threshold → lower probability of exceeding it."""
        post = compute_posterior("E. coli", "ceftriaxone", 10.0, 3.0, 0, 0)
        p80 = prob_above_threshold(post, 0.80)
        p90 = prob_above_threshold(post, 0.90)
        p95 = prob_above_threshold(post, 0.95)
        assert p80 > p90 > p95


class TestInputValidation:
    """Test that invalid inputs raise appropriate errors."""

    def test_negative_n_local(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, -1, 0)

    def test_k_exceeds_n(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 5.0, 5.0, 10, 11)

    def test_zero_prior_alpha(self):
        with pytest.raises(ValueError):
            compute_posterior("E. coli", "ceftriaxone", 0.0, 5.0, 10, 5)
