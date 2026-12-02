"""Testes das métricas de decisão: pontos e incerteza da média."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulation.scoring import (
    bootstrap_mean_ci,
    bootstrap_two_sided_pvalue,
    expected_points,
    holm_bonferroni,
    infer_with_min_effect,
    points_from_positions,
)


def test_points_follow_f1_scale_and_dnf_scores_zero():
    positions = np.array([1, 2, 10, 11])
    assert points_from_positions(positions).tolist() == [25, 18, 1, 0]
    retired = np.array([True, False, False, False])
    assert points_from_positions(positions, retired).tolist() == [0, 18, 1, 0]
    assert expected_points(positions, retired) == pytest.approx(19 / 4)


def test_bootstrap_ci_is_for_the_mean_not_the_dispersion():
    # Média 1, mas valores individuais entre 0 e 2: o IC da média deve ser
    # estreito, não [-2, 2].
    values = np.array([0.0, 2.0] * 500)
    mean, low, high = bootstrap_mean_ci(values, reps=500, seed=0)
    assert mean == pytest.approx(1.0)
    assert 0.9 < low < 1.0 < high < 1.1


def test_holm_bonferroni_monotonic_and_controls_family():
    raw = [0.01, 0.04, 0.03, 0.20]
    adjusted = holm_bonferroni(raw)
    assert adjusted[0] == pytest.approx(0.04)
    assert adjusted[3] == pytest.approx(0.20)
    assert np.all(adjusted >= np.asarray(raw))


def test_infer_with_min_effect_requires_both_gates():
    diff = np.full(200, 0.05)
    p = bootstrap_two_sided_pvalue(diff, reps=200, seed=0)
    decision = infer_with_min_effect(diff, min_effect=0.1, pvalue=p, p_holm=0.01)
    assert decision["meets_min_effect"] is False
    assert decision["significant"] is False
    big = np.full(200, 0.25)
    p_big = bootstrap_two_sided_pvalue(big, reps=200, seed=0)
    decision_big = infer_with_min_effect(
        big, min_effect=0.1, pvalue=p_big, p_holm=0.01
    )
    assert decision_big["significant"] is True
