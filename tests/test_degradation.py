"""Testes do baseline de degradação: recuperação de inclinação e offsets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.degradation import (
    DegradationFit,
    StintCurve,
    fit_baseline_by,
    fit_group,
)


def synthetic_laps(slope: float = 0.08, n_laps: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    base_pace = {"AAA": 90.0, "BBB": 90.5}
    for driver, base in base_pace.items():
        for tyre_life in range(1, n_laps + 1):
            rows.append(
                {
                    "season": 2023,
                    "event": "Test GP",
                    "compound": "MEDIUM",
                    "driver": driver,
                    "tyre_life": float(tyre_life),
                    "lap_time_corrected_s": base
                    + slope * tyre_life
                    + rng.normal(0, 0.05),
                }
            )
    return pd.DataFrame(rows)


def test_fit_recovers_degradation_slope():
    fit = fit_group(synthetic_laps(slope=0.08))
    assert fit.poly_coefficients[0] == pytest.approx(0.08, abs=0.01)
    assert fit.rmse < 0.1
    assert fit.r2 > 0.95


def test_fit_separates_driver_base_pace_from_degradation():
    fit: DegradationFit = fit_group(synthetic_laps())
    assert fit.driver_offsets["BBB"] == pytest.approx(0.5, abs=0.05)


def test_baseline_by_group_can_be_applied_to_new_season():
    train = synthetic_laps().assign(season=2023)
    fits = fit_baseline_by(train, ("event", "compound"))
    fit = fits[("Test GP", "MEDIUM")]
    assert fit.poly_coefficients[0] == pytest.approx(0.08, abs=0.01)
    assert fit.rmse < 0.1


def test_stint_curve_extrapolates_linearly_beyond_support():
    # Quadrática com curvatura para baixo: sem o limite, a inclinação cairia
    # de 0,08 em 10 voltas para 0,06 em 15 e a degradação quase pararia.
    curve = StintCurve(
        circuit="Sakhir",
        compound="HARD",
        coefficients=np.array([0.1, -0.001]),
        n_laps=100,
        rmse=0.1,
        max_life=10.0,
    )
    quadratic_at_20 = 0.1 * 20 - 0.001 * 20**2
    predicted = curve.predict([20])[0]
    assert predicted == pytest.approx(0.9 + 0.08 * 10, abs=1e-9)
    assert predicted > quadratic_at_20
    # Dentro do suporte, continua sendo o polinômio ajustado.
    assert curve.predict([5])[0] == pytest.approx(0.5 - 0.025, abs=1e-9)


def test_predict_uses_driver_offset():
    fit = fit_group(synthetic_laps())
    haystack = {
        "AAA": fit.predict([10], driver="AAA")[0],
        "BBB": fit.predict([10], driver="BBB")[0],
    }
    assert haystack["BBB"] - haystack["AAA"] == pytest.approx(0.5, abs=0.05)
