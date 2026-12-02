"""Testes da estrutura de correlação do ruído do motor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from src.simulation.noise import (
    NoiseModel,
    fit_noise_model,
    load_noise_model,
    save_noise_model,
)


def test_white_noise_matches_independent_uniforms():
    model = NoiseModel()
    rng = np.random.default_rng(0)
    uniforms = model.sample_uniforms(50, 4, 10, rng)
    assert uniforms.shape == (50, 4, 10)
    assert np.mean(uniforms) == pytest.approx(0.5, abs=0.02)


def test_marginal_stays_uniform_with_correlated_factors():
    model = NoiseModel(common_share=0.5, ar_share=0.5, phi=0.6)
    rng = np.random.default_rng(1)
    uniforms = model.sample_uniforms(400, 10, 30, rng)
    assert np.mean(uniforms) == pytest.approx(0.5, abs=0.01)
    assert uniforms.min() > 0 and uniforms.max() < 1


def test_ar1_factor_has_positive_lag_one_correlation():
    model = NoiseModel(ar_share=1.0, phi=0.6)
    rng = np.random.default_rng(2)
    uniforms = model.sample_uniforms(300, 8, 20, rng)
    latent = ndtri(uniforms)
    left = latent[:, :, :-1].ravel()
    right = latent[:, :, 1:].ravel()
    assert np.corrcoef(left, right)[0, 1] == pytest.approx(0.6, abs=0.04)


def test_level_error_sd_uses_each_driver_lap_count_once():
    model = NoiseModel(relative_sd_s=0.5, level_sd_s=0.0)
    sd = model.level_error_sd([1, 4, 25])
    assert np.allclose(sd, [0.5, 0.25, 0.1])
    # O nível persistente entra uma vez, não somado duas vezes.
    model = NoiseModel(relative_sd_s=0.4, level_sd_s=0.3)
    assert model.level_error_sd(4) == pytest.approx(np.hypot(0.2, 0.3))
    rng = np.random.default_rng(0)
    errors = model.sample_level_errors(2000, 3, [1, 4, 25], rng)
    assert np.allclose(errors.std(axis=0), [0.5, np.hypot(0.2, 0.3), np.hypot(0.08, 0.3)], atol=0.02)


def test_shares_cannot_exceed_one():
    with pytest.raises(ValueError):
        NoiseModel(common_share=0.7, ar_share=0.4)


def test_fit_recovers_common_shock_from_shared_residuals():
    rng = np.random.default_rng(3)
    rows = []
    for event in ("A", "B"):
        common = {lap: rng.normal(0, 1.0) for lap in range(2, 22)}
        for driver in range(10):
            for lap in range(2, 22):
                rows.append(
                    {
                        "event": event,
                        "driver": f"D{driver}",
                        "lap_number": lap,
                        "tyre_life": float(lap),
                        "lap_time_corrected_s": 90.0 + common[lap],
                        "xgb_q50": 90.0,
                    }
                )
    model = fit_noise_model(pd.DataFrame(rows))
    assert model.common_share > 0.8
    assert model.idio_share >= 0


def test_noise_model_csv_round_trip(tmp_path):
    model = NoiseModel(common_share=0.6, ar_share=0.4, phi=0.17)
    path = tmp_path / "noise.csv"
    save_noise_model(model, path)
    loaded = load_noise_model(path)
    assert loaded == model
    assert load_noise_model(tmp_path / "missing.csv") is None


def test_fit_identifies_white_noise_share_from_three_lags():
    """AR(1) + ruído branco deve deixar idio_share > 0 (não era o caso antes)."""
    rng = np.random.default_rng(7)
    phi, ar_share = 0.6, 0.5
    rows = []
    for driver in range(12):
        epsilon = np.zeros(40)
        for t in range(1, 40):
            epsilon[t] = phi * epsilon[t - 1] + np.sqrt(1 - phi**2) * rng.normal()
        latent = np.sqrt(ar_share) * epsilon + np.sqrt(1 - ar_share) * rng.normal(
            size=40
        )
        for lap in range(2, 42):
            rows.append(
                {
                    "season": 2024,
                    "event": "Test GP",
                    "driver": f"D{driver:02d}",
                    "lap_number": lap,
                    "stint": 1,
                    "tyre_life": float(lap),
                    "lap_time_corrected_s": 90.0 + latent[lap - 2],
                    "xgb_q50": 90.0,
                }
            )
    model = fit_noise_model(pd.DataFrame(rows))
    assert model.idio_share > 0.1
    assert 0.4 < model.phi < 0.8
    assert model.acf2 > 0
