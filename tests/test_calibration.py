"""Testes da recalibração quantil a quantil."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.calibration import (
    empirical_coverage,
    fit_quantile_calibration,
    load_calibrator,
    save_calibrator,
)


def synthetic(seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.normal(0.0, 1.0, 600)
    # Previsões sistematicamente estreitas e deslocadas: exatamente o defeito
    # observado no XGBoost de 2024.
    quantiles = (0.1, 0.5, 0.9)
    predictions = np.column_stack([y * 0.5 - 0.2, y * 0.5, y * 0.5 + 0.2])
    return y, predictions, quantiles


def test_fit_restores_nominal_coverage():
    y, predictions, quantiles = synthetic()
    calibrator = fit_quantile_calibration(y, predictions, quantiles)
    after = empirical_coverage(y, calibrator.transform(predictions), quantiles)
    for quantile in quantiles:
        assert after[quantile] == pytest.approx(quantile, abs=0.01)


def test_calibration_widens_miscalibrated_interval():
    y, predictions, quantiles = synthetic()
    calibrator = fit_quantile_calibration(y, predictions, quantiles)
    adjusted = calibrator.transform(predictions)
    width_before = np.mean(predictions[:, 2] - predictions[:, 0])
    width_after = np.mean(adjusted[:, 2] - adjusted[:, 0])
    assert width_after > width_before


def test_transform_checks_quantile_dimension():
    y, predictions, quantiles = synthetic()
    calibrator = fit_quantile_calibration(y, predictions, quantiles)
    with pytest.raises(ValueError):
        calibrator.transform(predictions[:, :2])


def test_calibrator_survives_csv_round_trip(tmp_path):
    y, predictions, quantiles = synthetic()
    calibrator = fit_quantile_calibration(y, predictions, quantiles)
    path = tmp_path / "calibration.csv"
    save_calibrator(calibrator, path)
    loaded = load_calibrator(path)
    assert loaded is not None
    assert loaded.quantiles == calibrator.quantiles
    assert loaded.offsets == pytest.approx(calibrator.offsets)
    assert load_calibrator(tmp_path / "missing.csv") is None


def test_cqr_calibration_achieves_target_coverage():
    from src.models.calibration import fit_cqr_calibration

    rng = np.random.default_rng(7)
    y = rng.normal(0.0, 1.0, size=400)
    low = np.full_like(y, -0.5)
    high = np.full_like(y, 0.5)
    cal = fit_cqr_calibration(y[:200], low[:200], high[:200], alpha=0.20)
    lo_c, hi_c = cal.transform(low[200:], high[200:])
    cov = float(np.mean((y[200:] >= lo_c) & (y[200:] <= hi_c)))
    assert cal.margin_s > 0.0
    assert cov >= 0.75
