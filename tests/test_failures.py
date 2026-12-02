"""Testes do modelo Beta-Binomial de abandono por equipe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.failures import empirical_failure_lap_fractions, fit_failure_model


def synthetic_results() -> pd.DataFrame:
    rows = []
    for team, failures in (("confiavel", 0), ("falha", 20)):
        for index in range(100):
            rows.append(
                {
                    "constructor_id": team,
                    "started": True,
                    "failed": index < failures,
                }
            )
    return pd.DataFrame(rows)


def test_posterior_moves_toward_observed_failure_rate():
    model = fit_failure_model(synthetic_results(), prior_strength=5.0)
    assert model.probability("falha") > model.probability("confiavel")
    assert model.probability("falha") > model.prior_rate
    assert model.probability("confiavel") < model.prior_rate


def test_unknown_team_uses_aggregate_prior():
    model = fit_failure_model(synthetic_results(), prior_strength=5.0)
    assert model.probability("desconhecida") == pytest.approx(model.prior_rate)


def test_empirical_failure_lap_fractions_use_laps_completed():
    results = pd.DataFrame(
        {
            "season": [2023, 2023, 2023, 2023],
            "round": [1, 1, 1, 1],
            "laps": [57, 30, 57, 12],
            "started": [True, True, True, True],
            "failed": [False, True, False, True],
        }
    )
    fractions = empirical_failure_lap_fractions(results)
    assert fractions == pytest.approx([30 / 57, 12 / 57])
    assert empirical_failure_lap_fractions(results.iloc[0:0]).size == 0


def test_credible_interval_and_predictive_checks_are_valid():
    model = fit_failure_model(synthetic_results(), prior_strength=5.0)
    low, high = model.credible_interval("falha")
    assert 0 <= low < model.probability("falha") < high <= 1

    rng = np.random.default_rng(0)
    draws = model.sample_failures("falha", races=10, rng=rng, reps=500)
    assert draws.shape == (500,)
    assert draws.min() >= 0 and draws.max() <= 10

    pvalue = model.predictive_pvalue("confiavel", observed=0, races=10, rng=rng, reps=500)
    assert 0 <= pvalue <= 1
