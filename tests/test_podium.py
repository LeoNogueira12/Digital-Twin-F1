"""Testes dos baselines de pódio e das métricas probabilísticas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.podium import (
    PodiumPersistence,
    brier_score,
    build_podium_table,
    calibration_bins,
    classifier_features,
    log_loss,
)


def test_brier_and_log_loss_reward_correct_confidence():
    observed = np.array([1, 1, 0, 0])
    good = np.array([0.9, 0.8, 0.1, 0.2])
    bad = np.full(4, 0.5)
    assert brier_score(good, observed) < brier_score(bad, observed)
    assert log_loss(good, observed) < log_loss(bad, observed)
    assert brier_score(np.full(4, 0.5), observed) == pytest.approx(0.25)


def test_persistence_uses_position_frequency_with_smoothing():
    train = pd.DataFrame(
        {
            "position": [1, 1, 1, 2, 2, 5, 5, 5, 5],
            "podium": [1, 1, 0, 1, 0, 0, 0, 0, 0],
        }
    )
    model = PodiumPersistence(prior_strength=1.0).fit(train)
    scored = pd.DataFrame({"position": [1, 2, 5, 20]})
    probability = model.predict_proba(scored)
    assert probability[0] > probability[1] > probability[2]
    assert all(0 < value < 1 for value in probability)


def test_classifier_features_have_no_driver_identity():
    table = pd.DataFrame(
        {
            "position": [1],
            "gap_to_leader_s": [0.0],
            "tyre_life": [5.0],
            "stint": [2.0],
            "laps_remaining_fraction": [0.4],
            "compound": ["SOFT"],
        }
    )
    features = classifier_features(table)
    assert "driver" not in features.columns
    assert features.loc[0, "is_soft"] == 1.0
    assert features.loc[0, "is_hard"] == 0.0


def test_calibration_bins_are_grouped_and_complete():
    probability = np.array([0.05, 0.15, 0.55, 0.95])
    observed = np.array([0, 0, 1, 1])
    bins = calibration_bins(probability, observed, bins=5)
    assert bins["n"].sum() == 4
    assert list(bins.columns) == ["n", "predicted", "observed"]


def _synthetic_laps() -> pd.DataFrame:
    rows = []
    for driver, base, final in (("AAA", 90.0, 1), ("BBB", 90.5, 2), ("CCC", 91.0, 11)):
        for lap in range(1, 11):
            rows.append(
                {
                    "season": 2024,
                    "event": "Test GP",
                    "circuit": "Sakhir",
                    "driver": driver,
                    "lap_number": lap,
                    "lap_time_s": base + 0.1 * lap,
                    "compound": "HARD",
                    "tyre_life": float(lap),
                    "position": final,
                    "stint": 1,
                    "laps_total": 10,
                }
            )
    return pd.DataFrame(rows)


def test_podium_table_labels_final_position_and_skips_unknown():
    table = build_podium_table(_synthetic_laps(), 2024, cut_fractions=(0.5,))
    assert len(table) == 3
    label = table.set_index("driver")["podium"]
    assert label["AAA"] == 1 and label["BBB"] == 1 and label["CCC"] == 0
    assert set(table["cut_lap"]) == {5}
