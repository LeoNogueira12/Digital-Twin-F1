"""Testes do modelo de SC/VSC e da integração como evento do motor."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.models.safety_car import (
    SafetyCarPlan,
    event_table,
    fit_safety_car_model,
    summary_table,
)
from src.simulation.engine import make_source, simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.state import DriverState, RaceState


class ConstantLapModel:
    quantiles = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

    def predict(self, frame):
        return np.zeros((len(frame), len(self.quantiles)))


class NoFailureModel:
    def probability(self, team):
        return 0.0


class FixedPit:
    def ppf(self, q):
        return np.full_like(q, 25.0)


def synthetic_laps() -> pd.DataFrame:
    rows = []
    for lap in range(1, 11):
        rows.append(
            {
                "season": 2023,
                "event": "Test GP",
                "circuit": "Test",
                "lap_number": lap,
                "track_status": "SC" if lap in (5, 6) else "1",
                "lap_time_s": 130.0 if lap in (5, 6) else 90.0,
                "pit_in": False,
                "pit_out": False,
            }
        )
    return pd.DataFrame(rows)


def test_event_table_and_fit():
    laps = synthetic_laps()
    events = event_table(laps)
    assert len(events) == 1
    assert events.iloc[0]["duration_laps"] == 2
    assert events.iloc[0]["kind"] == "SC"

    model = fit_safety_car_model(laps, season=2023)
    assert 0 < model.start_probability["Test"] < 1
    assert list(model.durations["Test"]) == [2]
    summary = summary_table(model)
    assert summary.iloc[0]["extra_median_s"] == 40.0


def test_sample_plan_is_reproducible_and_respects_cut_lap():
    laps = synthetic_laps()
    model = fit_safety_car_model(laps, season=2023)
    deterministic = replace(
        model, start_probability={"Test": 1.0}, durations={"Test": np.array([2])}
    )
    first = deterministic.sample_plan(3, 10, 2, "Test", seed=4)
    second = deterministic.sample_plan(3, 10, 2, "Test", seed=4)
    assert np.array_equal(first.active, second.active)
    assert not first.active[:, :3].any()
    assert first.active[:, 3:5].all()
    assert (first.extra_s[first.active] > 0).all()
    assert (first.pit_extra_s[first.active] > 0).all()


def test_engine_adds_sc_extra_to_non_pitting_drivers():
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 3.0, 1, 90.0, 0.0, {}),
        DriverState("BBB", "Ferrari", 2, "HARD", 3.0, 2, 91.0, 1.0, {}),
    ]
    state = RaceState(2024, "Test GP", "Test", "bahrain", 1, 5, drivers)
    source = make_source(2, 2, 5, 1, seed=0)
    plan = SafetyCarPlan(
        active=np.zeros((2, 6), dtype=bool),
        extra_s=np.zeros((2, 6)),
        pit_extra_s=np.zeros((2, 6)),
    )
    plan.active[:, 2:4] = True
    plan.extra_s[:, 2:4] = 10.0
    plan.pit_extra_s[:, 2:4] = 5.0

    without = simulate_race(
        state, ConstantLapModel(), {}, NoFailureModel(), ReplayPolicy(),
        n_rollouts=2, source=source,
    )
    with_sc = simulate_race(
        state, ConstantLapModel(), {}, NoFailureModel(), ReplayPolicy(),
        n_rollouts=2, source=source, sc_plan=plan,
    )
    difference = with_sc.cumulative_time_s - without.cumulative_time_s
    assert np.allclose(difference, 20.0)


def test_engine_uses_sc_pit_cost_instead_of_green_pit_cost():
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 3.0, 1, 90.0, 0.0, {2: "SOFT"}),
        DriverState("BBB", "Ferrari", 2, "HARD", 3.0, 2, 90.0, 0.0, {}),
    ]
    state = RaceState(2024, "Test GP", "Test", "bahrain", 1, 4, drivers)
    source = make_source(2, 2, 4, 1, seed=1)
    plan = SafetyCarPlan(
        active=np.zeros((2, 5), dtype=bool),
        extra_s=np.zeros((2, 5)),
        pit_extra_s=np.zeros((2, 5)),
    )
    plan.active[:, 2] = True
    plan.extra_s[:, 2] = 10.0
    plan.pit_extra_s[:, 2] = 5.0

    without = simulate_race(
        state, ConstantLapModel(), {"bahrain": FixedPit()}, NoFailureModel(),
        ReplayPolicy(), n_rollouts=2, source=source,
    )
    with_sc = simulate_race(
        state, ConstantLapModel(), {"bahrain": FixedPit()}, NoFailureModel(),
        ReplayPolicy(), n_rollouts=2, source=source, sc_plan=plan,
    )
    difference = with_sc.cumulative_time_s - without.cumulative_time_s
    # AAA troca o pit verde (25 s) pelo pit sob SC (5 s): -20 s.
    # BBB não para e paga 10 s de volta lenta.
    assert np.allclose(difference[:, 0], -20.0)
    assert np.allclose(difference[:, 1], 10.0)
