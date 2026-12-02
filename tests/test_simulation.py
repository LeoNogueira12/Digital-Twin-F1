"""Testes do estado inicial e da amostragem de quantis do motor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.calibration import QuantileCalibrator
from src.simulation.engine import (
    conditional_failure_rate,
    make_source,
    sample_from_quantiles,
    simulate_race,
)
from src.simulation.policy import ReplayPolicy
from src.simulation.state import DriverState, RaceState, build_state


def make_laps() -> pd.DataFrame:
    rows = []
    for driver, base in (("AAA", 90.0), ("BBB", 90.5)):
        for lap in range(1, 7):
            compound = "HARD"
            tyre_life = float(lap)
            if driver == "AAA" and lap >= 4:
                compound = "MEDIUM"
                tyre_life = float(lap - 3)
            rows.append(
                {
                    "season": 2024,
                    "event": "Test GP",
                    "session_key": 1,
                    "circuit": "Sakhir",
                    "driver": driver,
                    "team": "Ferrari",
                    "lap_number": lap,
                    "lap_time_s": base + 0.2 * lap,
                    "compound": compound,
                    "tyre_life": tyre_life,
                    "position": 1 if driver == "AAA" else 2,
                    "stint": 1 if lap < 4 else 2,
                    "pit_in": driver == "AAA" and lap == 3,
                    "pit_out": driver == "AAA" and lap == 4,
                    "track_status": "1",
                    "deleted": False,
                    "is_accurate": True,
                    "laps_total": 6,
                    "laps_remaining": 6 - lap,
                }
            )
    return pd.DataFrame(rows)


def test_build_state_uses_only_past_and_extracts_remaining_pit_plan():
    state = build_state(make_laps(), 2024, "Test GP", 2)
    assert state.laps_total == 6
    assert state.pit_circuit_id == "bahrain"
    assert [driver.driver for driver in state.drivers] == ["AAA", "BBB"]
    aaa = state.drivers[0]
    assert aaa.cum_time_s == pytest.approx(0.0)  # líder
    assert aaa.pit_plan == {3: "MEDIUM"}
    assert state.drivers[1].cum_time_s == pytest.approx(1.0)


def test_sample_from_quantiles_is_centered_and_bounded_by_extrapolation():
    rng = np.random.default_rng(0)
    values = np.tile([[0.0, 1.0, 2.0]], (4000, 1))
    sample = sample_from_quantiles(values, (0.1, 0.5, 0.9), rng)
    assert sample.shape == (4000,)
    assert np.median(sample) == pytest.approx(1.0, abs=0.05)
    # A extrapolação usa a inclinação do primeiro/último segmento (2,5 por unidade).
    assert sample.min() >= -0.25 and sample.max() <= 2.25


def test_failure_rate_conditions_on_surviving_to_the_cut():
    per_race = conditional_failure_rate(0.10, 37, 57)
    assert per_race < 0.10
    assert per_race == pytest.approx(1 - 0.9 ** (37 / 57))


class _FixedLapModel:
    quantiles = (0.1, 0.5, 0.9)

    def __init__(self):
        self.seen_recent = []

    def predict(self, frame):
        self.seen_recent.extend(frame["car_level_s"].tolist())
        return np.tile([-0.5, 0.0, 0.5], (len(frame), 1))


class _ZeroPit:
    def ppf(self, values):
        return np.zeros_like(values)


class _ZeroFailure:
    def probability(self, team):
        return 0.0


def _race_state() -> RaceState:
    return RaceState(
        2024,
        "Test GP",
        "Sakhir",
        "bahrain",
        2,
        6,
        [DriverState("AAA", "Ferrari", 1, "HARD", 1.0, 1, 90.0, 0.0, {})],
    )


def test_calibrator_shifts_every_sampled_lap():
    state = _race_state()
    plain = simulate_race(
        state, _FixedLapModel(), {"bahrain": _ZeroPit()}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=200, source=make_source(200, 1, 6, 2, seed=4),
    )
    calibrator = QuantileCalibrator((0.1, 0.5, 0.9), (10.0, 10.0, 10.0))
    shifted = simulate_race(
        state, _FixedLapModel(), {"bahrain": _ZeroPit()}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=200, source=make_source(200, 1, 6, 2, seed=4),
        calibrator=calibrator,
    )
    difference = (
        shifted.cumulative_time_s[:, 0] - plain.cumulative_time_s[:, 0]
    )
    assert np.allclose(difference, 40.0)  # 4 voltas simuladas x 10 s


def test_empirical_failure_fractions_place_the_retirement():
    state = _race_state()

    class _AlwaysFails:
        def probability(self, team):
            return 1.0

    output = simulate_race(
        state, _FixedLapModel(), {"bahrain": _ZeroPit()}, _AlwaysFails(),
        ReplayPolicy(), n_rollouts=50, source=make_source(50, 1, 6, 2, seed=5),
        failure_lap_fractions=np.array([0.6]),
    )
    # ceil(0.6 * 6) = 4; o corte é a volta 2.
    assert set(output.retired_lap[:, 0].tolist()) == {4}


def test_simulated_noise_does_not_update_the_pace_anchor():
    state = RaceState(
        2024,
        "Test GP",
        "Sakhir",
        "bahrain",
        2,
        6,
        [DriverState("AAA", "Ferrari", 1, "HARD", 1.0, 1, 90.0, 0.0, {})],
    )
    model = _FixedLapModel()
    output = simulate_race(
        state,
        model,
        {"bahrain": _ZeroPit()},
        _ZeroFailure(),
        ReplayPolicy(),
        n_rollouts=5,
        source=make_source(5, 1, 6, 2, seed=0),
    )
    assert output.final_position.shape == (5, 1)
    assert set(model.seen_recent) == {90.0}


def test_age_policy_vectorized_matches_scalar():
    from src.simulation.policy import AgePolicy

    policy = AgePolicy(limits={"HARD": 25.0, "MEDIUM": 18.0, "SOFT": 12.0})
    drivers = [
        DriverState("AAA", "Ferrari", 1, "HARD", 24.0, 1, 90.0, 0.0, {}),
        DriverState("BBB", "Mercedes", 2, "HARD", 25.0, 1, 90.5, 0.5, {}),
        DriverState("CCC", "McLaren", 3, "MEDIUM", 18.0, 1, 91.0, 1.0, {}),
        DriverState("DDD", "Alpine", 4, "SOFT", 15.0, 1, 91.5, 1.5, {}),
    ]
    compounds = np.array([d.compound for d in drivers], dtype=object)
    ages = np.array([d.tyre_life for d in drivers], dtype=float)

    for lap, laps_total in ((30, 57), (54, 57)):
        mask, vec = policy.compounds_after_pit(compounds, ages, lap=lap, laps_total=laps_total)
        scalar = [
            policy.compound_after_pit(d, lap=lap, tyre_life=d.tyre_life, laps_total=laps_total)
            for d in drivers
        ]
        assert list(vec) == scalar
        assert list(mask) == [s is not None for s in scalar]


def test_traffic_dirty_air_and_overtaking_resistance():
    from src.simulation.artifacts import TrafficModel

    # AAA está 0,8 s à frente de BBB (dentro do ar sujo e DRS).
    # BBB tem ritmo 0,15 s mais rápido, mas com penalidade de 0,05 s e margem
    # líquida de 0,40 - 0,20 = 0,20 s não consegue ultrapassar e fica contido.
    state = RaceState(
        2024,
        "Test GP",
        "Sakhir",
        "bahrain",
        2,
        3,
        [
            DriverState("AAA", "Ferrari", 1, "HARD", 2.0, 1, 90.0, 100.0, {}),
            DriverState("BBB", "Mercedes", 2, "HARD", 2.0, 1, 89.0, 100.8, {}),
        ],
    )
    traffic = TrafficModel(
        threshold_s=1.5,
        dirty_air_penalty_s=0.05,
        overtake_margin_s=0.40,
        drs_discount_s=0.20,
        compound_discount_s=0.15,
        min_follow_gap_s=0.35,
    )
    src_free = make_source(5, 2, 3, 2, seed=0)
    src_free.lap_uniform[:] = 0.5
    src_blocked = make_source(5, 2, 3, 2, seed=0)
    src_blocked.lap_uniform[:] = 0.5

    # Sem tráfego: BBB (89.0) passa AAA (90.0) na volta 3 (189.8 < 190.0).
    free = simulate_race(
        state, _FixedLapModel(), {"bahrain": _ZeroPit()}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, source=src_free,
    )
    assert free.final_position[0, 1] == 1  # BBB vence

    # Com tráfego: vantagem líquida = 1.0 - 0.8 - 0.05 = 0.15 < 0.20 => bloqueado!
    blocked = simulate_race(
        state, _FixedLapModel(), {"bahrain": _ZeroPit()}, _ZeroFailure(),
        ReplayPolicy(), n_rollouts=5, source=src_blocked,
        traffic=traffic,
    )
    assert blocked.final_position[0, 0] == 1  # AAA mantém P1
    assert blocked.final_position[0, 1] == 2
    gap_after = blocked.cumulative_time_s[0, 1] - blocked.cumulative_time_s[0, 0]
    assert gap_after == pytest.approx(0.35)


def test_reactive_rival_policy_reacts_to_sc_and_undercut():
    from src.models.safety_car import SafetyCarPlan
    from src.simulation.policy import ReactiveRivalPolicy

    class _ConstPit:
        def __init__(self, cost: float):
            self.cost = cost

        def ppf(self, values):
            return np.full_like(values, self.cost, dtype=float)

    # 1) Reação a SC: rival AAA (plano na volta 6) antecipa para volta 3 quando há SC.
    state_sc = RaceState(
        2024,
        "Test GP",
        "Sakhir",
        "bahrain",
        2,
        10,
        [
            DriverState("AAA", "Ferrari", 1, "HARD", 20.0, 1, 90.0, 100.0, {6: "MEDIUM"}),
            DriverState("BBB", "Mercedes", 2, "HARD", 20.0, 1, 90.0, 101.0, {7: "MEDIUM"}),
        ],
    )
    active = np.zeros((3, 11), dtype=bool)
    active[:, 3] = True
    extra = np.zeros((3, 11), dtype=float)
    extra[:, 3] = 20.0
    pit_extra = np.zeros((3, 11), dtype=float)
    pit_extra[:, 3] = 5.0
    sc_plan = SafetyCarPlan(active=active, extra_s=extra, pit_extra_s=pit_extra)

    policy = ReactiveRivalPolicy(
        target_driver="BBB",
        support_limits={"HARD": 25.0, "MEDIUM": 20.0},
    )
    src = make_source(3, 2, 10, 2, seed=0)
    src.lap_uniform[:] = 0.5
    out_sc = simulate_race(
        state_sc, _FixedLapModel(), {"bahrain": _ConstPit(25.0)}, _ZeroFailure(),
        policy, n_rollouts=3, source=src, sc_plan=sc_plan,
    )
    # AAA antecipou para volta 3 sob SC (pagou pit_extra=5s em vez de extra=20s),
    # então fica à frente de BBB que parou em verde na volta 7 (25s).
    assert out_sc.cumulative_time_s[0, 0] < out_sc.cumulative_time_s[0, 1]

    # 2) Defesa de undercut: BBB (alvo) para na volta 3 a 1,5 s atrás de AAA.
    # AAA (idade 20 >= 0.65 * 25 = 16.25) antecipa parada da volta 6 para a volta 4.
    state_uc = RaceState(
        2024,
        "Test GP",
        "Sakhir",
        "bahrain",
        2,
        10,
        [
            DriverState("AAA", "Ferrari", 1, "HARD", 20.0, 1, 90.0, 100.0, {6: "MEDIUM"}),
            DriverState("BBB", "Mercedes", 2, "HARD", 20.0, 1, 90.0, 101.5, {3: "MEDIUM"}),
        ],
    )
    out_uc = simulate_race(
        state_uc, _FixedLapModel(), {"bahrain": _ConstPit(25.0)}, _ZeroFailure(),
        policy, n_rollouts=3, source=make_source(3, 2, 10, 2, seed=0),
    )
    # Com _ConstantPit(25.0), ambos param exatamente uma vez (BBB na 3, AAA na 4)
    # sem dupla parada; se AAA tivesse parado 2x teria +25s extras.
    diff = abs(out_uc.cumulative_time_s[0, 0] - out_uc.cumulative_time_s[0, 1])
    assert diff < 5.0
