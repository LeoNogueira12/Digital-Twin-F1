"""Testes do backtest causal (E5) e da pontuação compartilhada do motor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.causal_backtest import find_teammate_pairs, summarize_backtest
from src.evaluation.engine_eval import score_rollouts


class _FakeOutput:
    def __init__(self):
        self.drivers = ["AAA", "BBB"]
        self.final_position = np.array([[1, 2], [1, 3], [2, 2]], dtype=int)
        self.retired_lap = np.full((3, 2), -1, dtype=int)


def test_score_rollouts_basic_columns():
    table = score_rollouts(
        _FakeOutput(),
        {"AAA": 1, "BBB": 2},
        n_positions=2,
        include_top10=True,
        teams={"AAA": "TeamA", "BBB": "TeamB"},
    )
    assert set(table["driver"]) == {"AAA", "BBB"}
    assert "rps" in table.columns
    assert "p_top10" in table.columns
    assert table.loc[table["driver"] == "AAA", "team"].iloc[0] == "TeamA"


def test_find_teammate_pairs_requires_different_remaining_pits():
    rows = []
    for driver, team, pits in (
        ("DRV1", "Williams", {20}),
        ("DRV2", "Williams", {25}),
        ("DRV3", "Ferrari", {20}),
        ("DRV4", "Ferrari", {20}),
    ):
        for lap in range(1, 41):
            rows.append(
                {
                    "season": 2024,
                    "event": "Sakhir Grand Prix",
                    "circuit": "Sakhir",
                    "driver": driver,
                    "team": team,
                    "lap_number": lap,
                    "laps_total": 40,
                    "compound": "HARD",
                    "tyre_life": float(lap),
                    "position": 10,
                    "lap_time_s": 90.0,
                    "pit_in": lap in pits,
                    "pit_out": False,
                    "track_status": "1",
                    "stint": 1,
                }
            )
    laps = pd.DataFrame(rows)
    pairs = find_teammate_pairs(laps, seasons=(2024,), cut_fraction=0.4)
    kinds = {(p.driver_a, p.driver_b) for p in pairs}
    assert ("DRV1", "DRV2") in kinds or ("DRV2", "DRV1") in kinds
    assert ("DRV3", "DRV4") not in kinds and ("DRV4", "DRV3") not in kinds


def test_summarize_backtest_reports_correlation():
    table = pd.DataFrame(
        {
            "kind": ["teammate", "teammate", "similar_state"],
            "sim_delta_position_a_minus_b": [1.0, 2.0, -1.0],
            "real_delta_position_a_minus_b": [1.1, 1.9, -0.8],
            "sim_delta_remaining_s_a_minus_b": [10.0, 20.0, -5.0],
            "real_delta_remaining_s_a_minus_b": [9.0, 21.0, -4.0],
        }
    )
    summary = summarize_backtest(table)
    teammate_pos = summary[
        (summary["kind"] == "teammate") & (summary["metric"] == "position")
    ].iloc[0]
    assert teammate_pos["n_pairs"] == 2
    assert teammate_pos["corr_sim_vs_real"] > 0.9


def test_realized_metrics_returns_nan_remaining_time_for_lapped_driver():
    from src.evaluation.causal_backtest import _realized_metrics

    rows = []
    for driver, max_lap in (("FULL", 40), ("LAPPED", 39)):
        for lap in range(1, max_lap + 1):
            rows.append(
                {
                    "season": 2024,
                    "event": "Sakhir Grand Prix",
                    "circuit": "Sakhir",
                    "driver": driver,
                    "team": "TeamA",
                    "lap_number": lap,
                    "laps_total": 40,
                    "lap_time_s": 90.0,
                    "position": 1 if driver == "FULL" else 2,
                }
            )
    laps = pd.DataFrame(rows)
    full_m = _realized_metrics(laps, 2024, "Sakhir Grand Prix", 16, "FULL")
    lapped_m = _realized_metrics(laps, 2024, "Sakhir Grand Prix", 16, "LAPPED")
    assert np.isfinite(full_m["remaining_time_s"])
    assert np.isnan(lapped_m["remaining_time_s"])
