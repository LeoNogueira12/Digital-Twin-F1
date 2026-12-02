"""Testes do ajuste log-logístico de duração de pit stop."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.models.pitstop import fit_by_circuit, fit_distribution


def test_fit_recovers_synthetic_lognormal_parameters():
    rng = np.random.default_rng(0)
    values = stats.lognorm.rvs(0.12, loc=22.0, scale=2.5, size=3000, random_state=rng)
    fit = fit_distribution(values)
    assert fit.shape == pytest.approx(0.12, rel=0.1)
    assert fit.loc == pytest.approx(22.0, rel=0.01)
    assert fit.scale == pytest.approx(2.5, rel=0.1)
    assert fit.n == len(values)


def test_fitted_distribution_respects_pit_lane_floor_and_fits_own_data():
    rng = np.random.default_rng(1)
    values = stats.lognorm.rvs(0.1, loc=23.0, scale=2.0, size=1000, random_state=rng)
    fit = fit_distribution(values)
    sample = fit.sample(rng, size=2000)
    assert (sample > fit.loc).all()
    statistic, pvalue = fit.ks_test(values)
    assert statistic < 0.1
    assert pvalue > 0.01


def test_small_circuit_falls_back_to_aggregate_distribution():
    rng = np.random.default_rng(2)
    stops = pd.DataFrame(
        {
            "circuit_id": ["A"] * 60 + ["B"] * 5,
            "duration_s": np.concatenate(
                [
                    stats.lognorm.rvs(0.1, loc=23.0, scale=2.0, size=60, random_state=rng),
                    stats.lognorm.rvs(0.1, loc=23.0, scale=2.0, size=5, random_state=rng),
                ]
            ),
        }
    )
    fits, fallback = fit_by_circuit(stops, min_samples=20)
    assert fits["A"].n == 60
    assert fits["B"] is fallback
    assert fallback.n == len(stops)
