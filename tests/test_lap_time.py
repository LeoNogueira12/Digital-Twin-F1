"""Testes do XGBoost quantílico, das features e da âncora de ritmo recente."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import add_recent_pace
from src.models.lap_time import FEATURES, QuantileLapTimeModel, build_features


def synthetic_laps(n_laps: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for driver, base in (("AAA", 90.0), ("BBB", 90.4)):
        for lap in range(1, n_laps + 1):
            tyre_life = (lap - 1) % 10 + 1
            rows.append(
                {
                    "session_key": 1,
                    "circuit": "Catalunya",
                    "driver": driver,
                    "team": "Team",
                    "lap_number": lap,
                    "compound": "MEDIUM",
                    "tyre_life": float(tyre_life),
                    "position": 1.0,
                    "stint": 1.0,
                    "fresh_tyre": tyre_life == 1,
                    "car_level_s": base,
                    "lap_time_corrected_s": base + 0.05 * tyre_life + rng.normal(0, 0.05),
                }
            )
    return pd.DataFrame(rows)


def test_features_keep_row_count_and_hide_unseen_categories():
    train = synthetic_laps()
    valid = synthetic_laps().assign(compound="HARD")
    features, levels = build_features(train)
    assert len(features) == len(train)
    assert list(features.columns) == list(FEATURES)

    valid_features, _ = build_features(valid, levels)
    # HARD não existe no treino: vira ausente em vez de criar categoria nova.
    assert valid_features["compound"].isna().all()


def test_quantile_model_predicts_one_column_per_quantile():
    model = QuantileLapTimeModel(
        params={"n_estimators": 40, "max_depth": 3, "learning_rate": 0.1}
    ).fit(synthetic_laps())
    predictions = model.predict(synthetic_laps())
    assert predictions.shape == (len(synthetic_laps()), len(model.quantiles))
    # Em média, os quantis devem subir com o nível nominal.
    assert np.all(np.diff(predictions.mean(axis=0)) > 0)


def test_recent_pace_uses_only_past_laps():
    laps = pd.DataFrame(
        {
            "session_key": [1, 1, 1, 1],
            "driver": ["AAA"] * 4,
            "lap_number": [1, 2, 3, 4],
            "lap_time_corrected_s": [100.0, 90.0, 92.0, 94.0],
        }
    )
    paced = add_recent_pace(laps, window=3).sort_values("lap_number")
    assert np.isnan(paced["recent_pace_s"].iloc[0])
    assert paced["recent_pace_s"].iloc[1] == pytest.approx(100.0)
    assert paced["recent_pace_s"].iloc[2] == pytest.approx(95.0)
    assert paced["recent_pace_s"].iloc[3] == pytest.approx(92.0)
    assert paced["recent_pace_delta_s"].iloc[3] == pytest.approx(2.0)


def test_features_can_drop_identity_columns():
    from src.models.lap_time import FEATURES, build_features

    subset = tuple(f for f in FEATURES if f not in ("driver", "team"))
    frame, levels = build_features(synthetic_laps(), features=subset)
    assert "driver" not in frame.columns
    assert "team" not in frame.columns
    assert set(levels) == {"compound", "circuit"}


def test_predict_matrix_matches_predict_dataframe():
    from src.models.lap_time import CATEGORICAL_FEATURES

    train = synthetic_laps()
    model = QuantileLapTimeModel(
        params={"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1}
    ).fit(train)

    # Inclui categoria conhecida e categoria ausente no treino ('HARD').
    probe = pd.concat([train.iloc[:10], train.iloc[:5].assign(compound="HARD")], ignore_index=True)
    expected = model.predict(probe)

    X = np.empty((len(probe), len(model.features)), dtype=np.float64)
    for j, col in enumerate(model.features):
        if col in CATEGORICAL_FEATURES:
            X[:, j] = model.encode_category_values(col, probe[col].astype("object"))
        else:
            X[:, j] = probe[col].to_numpy(dtype=np.float64)

    actual = model.predict_matrix(X)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_predict_matrix_deduplication_matches_dataframe_with_nans():
    from src.models.lap_time import CATEGORICAL_FEATURES

    train = synthetic_laps()
    model = QuantileLapTimeModel(
        params={"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1}
    ).fit(train)

    base = pd.concat([train.iloc[:10], train.iloc[:5].assign(compound="HARD")], ignore_index=True)
    probe = pd.concat([base] * 10, ignore_index=True)  # 150 linhas (> 64) com duplicatas e NaNs
    expected = model.predict(probe)

    X = np.empty((len(probe), len(model.features)), dtype=np.float64)
    for j, col in enumerate(model.features):
        if col in CATEGORICAL_FEATURES:
            X[:, j] = model.encode_category_values(col, probe[col].astype("object"))
        else:
            X[:, j] = probe[col].to_numpy(dtype=np.float64)

    actual = model.predict_matrix(X)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
