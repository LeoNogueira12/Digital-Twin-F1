"""Testes do filtro de voltas e da correção de combustível."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FUEL_EFFECT_S_PER_LAP, MAX_LAP_TIME_RATIO
from src.data.preprocess import (
    add_car_level,
    add_fuel_corrected_time,
    clean_laps,
)


def make_laps() -> pd.DataFrame:
    """Seis voltas com um problema cada, exceto a 2 e a 5 (limpas)."""
    return pd.DataFrame(
        {
            "season": 2023,
            "event": "Test GP",
            "driver": ["AAA"] * 6,
            "lap_number": [1, 2, 3, 4, 5, 6],
            "lap_time_s": [100.0, 100.0, 130.0, 105.0, 105.0, 100.0],
            "tyre_life": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "laps_remaining": [9, 8, 7, 6, 5, 4],
            "track_status": ["1", "1", "1", "1", "1", "VSC"],
            "pit_in": [False, False, True, False, False, False],
            "pit_out": [False, False, False, True, False, False],
            "deleted": [False] * 6,
            "is_accurate": [True] * 6,
        }
    )


def test_clean_laps_keeps_only_representative_laps():
    clean = clean_laps(make_laps())
    # 1: volta de largada; 3: pit in (+30% de perda); 4: pit out; 6: VSC.
    # 5 sobrevive apesar de 5% mais lenta: está dentro da regra dos 107%.
    assert clean["lap_number"].tolist() == [2, 5]


def test_outlier_threshold_is_relative_to_race_best():
    clean = clean_laps(make_laps())
    assert (clean["lap_time_s"] <= MAX_LAP_TIME_RATIO * 100.0).all()


def test_fuel_correction_adds_burned_fuel_effect():
    corrected = add_fuel_corrected_time(make_laps())
    expected = corrected["lap_time_s"] + FUEL_EFFECT_S_PER_LAP * (corrected["lap_number"] - 1)
    assert np.allclose(corrected["lap_time_corrected_s"], expected)


def test_fuel_correction_makes_constant_pace_look_slower_over_time():
    laps = make_laps().assign(lap_time_s=100.0)
    corrected = add_fuel_corrected_time(laps).sort_values("lap_number")
    assert corrected["lap_time_corrected_s"].is_monotonic_increasing


def _level_laps() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_key": [1] * 8,
            "driver": ["AAA"] * 8,
            "lap_number": [1, 2, 3, 4, 5, 6, 7, 8],
            "stint": [1, 1, 1, 1, 2, 2, 2, 2],
            "tyre_life": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            "lap_time_corrected_s": [
                100.0, 100.2, 100.5, 100.8, 100.0, 100.3, 100.7, 101.1,
            ],
        }
    )


def test_car_level_uses_first_stint_and_does_not_drift():
    levelled = add_car_level(_level_laps()).sort_values("lap_number")
    assert levelled["car_level_s"].nunique() == 1
    assert levelled["car_level_s"].iloc[0] == pytest.approx(100.1)
    assert levelled["is_level_lap"].sum() == 2


def test_pace_above_level_grows_with_tyre_age():
    levelled = add_car_level(_level_laps()).sort_values("lap_number")
    age = levelled["tyre_life"]
    targets = levelled["pace_above_level_s"]
    # Dentro do primeiro stint a degradação aparece (o alvo antigo a cancelava).
    first = levelled["stint"] == 1
    assert targets[first].is_monotonic_increasing
    assert targets[first].iloc[-1] > targets[first].iloc[1]
    assert np.allclose(
        levelled["pace_above_level_s"],
        levelled["lap_time_corrected_s"] - 100.1,
    )


def test_car_level_respects_the_cut_lap():
    cut = add_car_level(_level_laps(), max_lap=1).sort_values("lap_number")
    assert cut["car_level_s"].iloc[0] == pytest.approx(100.0)


def test_car_level_with_curve_uses_all_clean_laps():
    """Nível = mediana de (corrigido − curva) em todas as voltas até o corte."""
    from src.models.degradation import StintCurve

    n = 20
    frame = pd.DataFrame(
        {
            "session_key": [1] * n,
            "driver": ["AAA"] * n,
            "lap_number": list(range(1, n + 1)),
            "stint": [1] * 10 + [2] * 10,
            "tyre_life": [float(i) for i in range(1, 11)] * 2,
            "circuit": ["Sakhir"] * n,
            "compound": ["HARD"] * n,
            # Nível 100 + curva linear 0,1 s/volta, sem resíduo.
            "lap_time_corrected_s": [100.0 + 0.1 * i for i in range(1, 11)] * 2,
        }
    )
    curve = StintCurve(
        circuit="Sakhir",
        compound="HARD",
        coefficients=np.array([0.1]),
        n_laps=n,
        rmse=0.0,
    )
    levelled = add_car_level(frame, curves={("Sakhir", "HARD"): curve})
    assert levelled["car_level_s"].iloc[0] == pytest.approx(100.0)
    assert levelled["level_laps_n"].iloc[0] == n
    # A média de (corrigido − nível − curva) é zero por construção.
    assert np.allclose(
        levelled["pace_above_level_s"]
        - curve.predict(levelled["tyre_life"].to_numpy()),
        0.0,
        atol=1e-9,
    )


def test_add_gap_ahead():
    from src.data.preprocess import add_gap_ahead

    laps = pd.DataFrame(
        {
            "session_key": [1, 1, 1, 1],
            "driver": ["AAA", "AAA", "BBB", "BBB"],
            "lap_number": [1, 2, 1, 2],
            "lap_time_s": [90.0, 90.0, 91.2, 89.5],
        }
    )
    out = add_gap_ahead(laps)
    lap2 = out[out["lap_number"] == 2].sort_values("cum_time_s")
    assert np.isnan(lap2.iloc[0]["gap_ahead_s"])
    assert lap2.iloc[1]["gap_ahead_s"] == pytest.approx(0.7)
