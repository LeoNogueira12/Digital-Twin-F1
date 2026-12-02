"""Testes das métricas de avaliação: pinball, intervalos e bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    gaussian_quantiles,
    interval_metrics,
    mae,
    paired_cluster_bootstrap,
    pinball_loss,
    rmse,
)


def test_pinball_loss_matches_manual_value():
    loss = pinball_loss(
        np.array([0.0]),
        np.array([[-1.0, 0.0, 1.0]]),
        (0.1, 0.5, 0.9),
    )
    # q=0.1: 0.1; q=0.5: 0.0; q=0.9: 0.1 -> média 0.0666...
    assert loss == pytest.approx(0.2 / 3)


def test_interval_metrics_coverage_and_width():
    coverage, width = interval_metrics(
        np.array([0.0, 1.0, 2.0]),
        np.array([-1.0, -1.0, -1.0]),
        np.array([1.0, 1.0, 1.0]),
    )
    assert coverage == pytest.approx(2 / 3)
    assert width == pytest.approx(2.0)


def test_gaussian_quantiles_are_centered_on_point():
    quantiles = gaussian_quantiles(
        np.array([90.0]), np.array([0.5]), (0.1, 0.5, 0.9)
    )
    assert quantiles[0, 1] == pytest.approx(90.0)
    assert quantiles[0, 0] < 90.0 < quantiles[0, 2]


def test_point_metrics_zero_for_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0


def test_bootstrap_difference_is_zero_for_identical_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    clusters = np.array(["a", "a", "b", "b"])
    diff, lower, upper = paired_cluster_bootstrap(
        y, y, y, clusters, mae, reps=50, seed=0
    )
    assert diff == 0.0
    assert lower == 0.0 and upper == 0.0
