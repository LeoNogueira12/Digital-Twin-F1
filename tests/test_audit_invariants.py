"""Testes de invariantes(C2, D5, L2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import resolve_team_jolpica
from src.models.degradation import curve_values
from src.simulation.engine import make_source, simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.state import DriverState, RaceState, build_state


class _ZeroLapModel:
    quantiles = (0.1, 0.5, 0.9)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.zeros((len(frame), 3), dtype=float)


class _ConstantPit:
    def __init__(self, duration: float):
        self.duration = duration

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return np.full(size, self.duration, dtype=float)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        return np.full(len(u), self.duration, dtype=float)


class _ZeroFailure:
    def probability(self, team: str) -> float:
        return 0.0


def _synthetic_race_laps() -> pd.DataFrame:
    rows = []
    for drv, base in (("AAA", 90.0), ("BBB", 90.5), ("CCC", 91.0)):
        for lap in range(1, 11):
            rows.append(
                {
                    "season": 2024,
                    "event": "Test GP",
                    "circuit": "Sakhir",
                    "session_key": 9999,
                    "driver": drv,
                    "driver_number": 1,
                    "team": "Ferrari",
                    "lap_number": lap,
                    "lap_time_s": base + 0.05 * lap,
                    "compound": "HARD",
                    "tyre_life": float(lap),
                    "fresh_tyre": lap == 1,
                    "position": {"AAA": 1, "BBB": 2, "CCC": 3}[drv],
                    "stint": 1,
                    "pit_in": False,
                    "pit_out": False,
                    "track_status": "1",
                    "deleted": False,
                    "is_accurate": True,
                    "laps_total": 10,
                    "laps_remaining": 10 - lap,
                    "split": "valid",
                }
            )
    return pd.DataFrame(rows)


def test_build_state_has_no_future_leakage():
    df = _synthetic_race_laps()
    s1 = build_state(df, 2024, "Test GP", lap=5)
    df_mutated = df.copy()
    future = df_mutated["lap_number"] > 5
    df_mutated.loc[future, "lap_time_s"] = 120.0
    df_mutated.loc[future, "compound"] = "SOFT"
    s2 = build_state(df_mutated, 2024, "Test GP", lap=5)

    for d1, d2 in zip(s1.drivers, s2.drivers):
        assert d1.driver == d2.driver
        assert d1.cum_time_s == pytest.approx(d2.cum_time_s)
        assert d1.recent_pace_s == pytest.approx(d2.recent_pace_s)
        assert d1.car_level_s == pytest.approx(d2.car_level_s)
        assert d1.compound == d2.compound
        assert d1.tyre_life == d2.tyre_life


def test_deterministic_with_zero_noise_and_identical_crn():
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 2.0, 1, 90.0, 0.0, {4: "SOFT"}),
        DriverState("BBB", "Mercedes", 2, "HARD", 2.0, 1, 90.5, 0.5, {}),
        DriverState("CCC", "McLaren", 3, "MEDIUM", 2.0, 1, 91.0, 1.0, {}),
    ]
    state = RaceState(2024, "Test GP", "Sakhir", "bahrain", 2, 8, drivers)
    out1 = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, seed=42,
    )
    out2 = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, seed=42,
    )
    np.testing.assert_allclose(out1.cumulative_time_s, out2.cumulative_time_s)
    np.testing.assert_array_equal(out1.final_position, out2.final_position)
    # Com modelo determinístico (quantis=0, pit constante, falha=0), todos os
    # rollouts têm exatamente o mesmo tempo acumulado.
    for r in range(1, 5):
        np.testing.assert_allclose(out1.cumulative_time_s[0], out1.cumulative_time_s[r])


def test_final_positions_are_permutations():
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 2.0, 1, 90.0, 0.0, {}),
        DriverState("BBB", "Mercedes", 2, "HARD", 2.0, 1, 90.5, 0.5, {}),
        DriverState("CCC", "McLaren", 3, "MEDIUM", 2.0, 1, 91.0, 1.0, {}),
    ]
    state = RaceState(2024, "Test GP", "Sakhir", "bahrain", 2, 8, drivers)
    out = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=10, seed=7,
    )
    for row in out.final_position:
        assert sorted(row.tolist()) == [1, 2, 3]


def test_missing_curve_and_unmapped_team_raise():
    with pytest.raises(KeyError, match="Curva de degradação ausente"):
        curve_values({}, "Sakhir", "MEDIUM", np.array([5.0]), strict=True)
    with pytest.raises(ValueError, match="Equipe sem mapeamento"):
        resolve_team_jolpica("Equipe Fantasma")


def test_pit_cost_is_monotonic():
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 2.0, 1, 90.0, 0.0, {4: "SOFT"}),
        DriverState("BBB", "Mercedes", 2, "HARD", 2.0, 1, 90.5, 0.5, {}),
    ]
    state = RaceState(2024, "Test GP", "Sakhir", "bahrain", 2, 8, drivers)
    src = make_source(5, 2, 8, 2, seed=0)
    out_fast = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(18.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, source=src,
    )
    out_slow = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(24.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, source=src,
    )
    diff = out_slow.cumulative_time_s[:, 0] - out_fast.cumulative_time_s[:, 0]
    np.testing.assert_allclose(diff, 6.0)


def test_conformal_position_margin_widens_undercovered():
    from src.models.calibration import apply_conformal_margin, fit_conformal_position_margin

    low = np.array([4.0, 5.0, 6.0, 7.0, 8.0])
    high = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    real = np.array([5.0, 8.0, 7.0, 11.0, 9.0])
    margin = fit_conformal_position_margin(low, high, real, alpha=0.05)
    assert margin >= 2.0
    lo_adj, hi_adj = apply_conformal_margin(low, high, margin, n_positions=20)
    assert np.all(lo_adj >= 1.0)
    assert np.all(hi_adj <= 20.0)
    assert np.mean((lo_adj <= real) & (real <= hi_adj)) >= 0.95


def test_pit_shift_and_sc_retirement_coupling():
    from src.models.pitloss import pit_team_offsets
    from src.models.safety_car import SafetyCarPlan

    losses = pd.DataFrame(
        {
            "circuit": ["Sakhir"] * 6,
            "team": ["Ferrari", "Ferrari", "Ferrari", "Mercedes", "Mercedes", "Mercedes"],
            "loss_s": [24.0, 25.0, 24.5, 27.0, 28.0, 27.5],
        }
    )
    offsets = pit_team_offsets(losses, prior_strength=3.0)
    assert offsets["Ferrari"] < 0.0 < offsets["Mercedes"]

    class _AlwaysFail:
        def probability(self, team: str) -> float:
            return 1.0 if team == "ferrari" else 0.0

    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 2.0, 1, 90.0, 0.0, {}),
        DriverState("BBB", "Mercedes", 2, "HARD", 2.0, 1, 90.5, 0.5, {5: "SOFT"}),
    ]
    state = RaceState(2024, "Test GP", "Sakhir", "bahrain", 2, 8, drivers)
    plan = SafetyCarPlan(
        active=np.zeros((4, 9), dtype=bool),
        extra_s=np.zeros((4, 9), dtype=float),
        pit_extra_s=np.zeros((4, 9), dtype=float),
        is_full_sc=np.zeros((4, 9), dtype=bool),
    )
    out_base = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _AlwaysFail(),
        ReplayPolicy(), n_rollouts=4, seed=3, sc_plan=plan, sc_retirement_prob=0.0,
    )
    out_coupled = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _AlwaysFail(),
        ReplayPolicy(), n_rollouts=4, seed=3, sc_plan=plan, sc_retirement_prob=1.0,
    )
    # `sc_plan` não deve ser mutado e, quando o abandono ocorre antes da última
    # volta, o acoplamento adiciona extra de SC ao sobrevivente.
    assert not plan.active.any()
    before_end = (out_base.retired_lap[:, 0] >= 0) & (out_base.retired_lap[:, 0] < state.laps_total)
    assert before_end.any()
    assert (
        out_coupled.cumulative_time_s[before_end, 1]
        > out_base.cumulative_time_s[before_end, 1]
    ).all()

    out_shifted = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=4, seed=3, pit_shift_s=3.0,
    )
    out_unshifted = simulate_race(
        state, _ZeroLapModel(), {"bahrain": _ConstantPit(20.0)}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=4, seed=3, pit_shift_s=0.0,
    )
    np.testing.assert_allclose(
        out_shifted.cumulative_time_s[:, 1] - out_unshifted.cumulative_time_s[:, 1],
        3.0,
    )
