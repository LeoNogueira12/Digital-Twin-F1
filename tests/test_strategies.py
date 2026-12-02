"""Testes da definição de estratégias e da fonte de números comuns."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulation.engine import make_source
from src.simulation.state import DriverState, RaceState
from src.simulation.strategies import (
    Strategy,
    apply_strategy,
    fixed_strategies,
    mpc_candidates,
    shift_strategy,
)


def make_state() -> RaceState:
    drivers = [
        DriverState("AAA", "Team", 1, "HARD", 10.0, 2, 90.0, 0.0, {30: "SOFT"}),
        DriverState("BBB", "Team", 2, "HARD", 8.0, 2, 90.5, 1.0, {32: "HARD"}),
    ]
    return RaceState(2024, "Test GP", "Sakhir", "bahrain", 20, 50, drivers)


def test_apply_strategy_changes_only_target_plan():
    state = make_state()
    cloned = apply_strategy(state, Strategy("x", "AAA", {21: "SOFT"}))
    assert cloned.drivers[0].pit_plan == {21: "SOFT"}
    assert cloned.drivers[1].pit_plan == {32: "HARD"}
    # O estado original não é mutado.
    assert state.drivers[0].pit_plan == {30: "SOFT"}


def test_fixed_strategies_include_replay_continue_and_valid_laps():
    strategies = fixed_strategies(make_state(), "AAA", (21, 60), ("HARD", "SOFT"))
    names = {strategy.name for strategy in strategies}
    assert "observado" in names and "continuar" in names
    assert "parar_21_hard" in names and "parar_21_soft" in names
    assert "parar_60_hard" not in names  # fora do fim da corrida


def test_mpc_candidates_include_stay_until_action():
    state = make_state()
    candidates = mpc_candidates(state, "AAA", stay_until=28, stay_compound="SOFT")
    names = [strategy.name for strategy in candidates]
    assert names[0] == "continuar"
    assert names == ["continuar", "parar_agora", "parar_em_5", "parar_em_10", "ficar_ate_28"]
    stay = candidates[names.index("ficar_ate_28")]
    assert stay.plan == {28: "SOFT"} and stay.pit_lap == 28
    # Os offsets continuam em HARD; só a ação de ficar até X troca de composto.
    assert candidates[1].compound == "HARD"


def test_mpc_candidates_dedupe_stay_until_by_pit_lap():
    candidates = mpc_candidates(make_state(), "AAA", stay_until=30, stay_compound="SOFT")
    assert [s.pit_lap for s in candidates] == [None, 21, 25, 30]
    assert all(strategy.name != "ficar_ate_30" for strategy in candidates)
    assert next(s for s in candidates if s.pit_lap == 30).compound == "HARD"


def test_shift_strategy_moves_next_pit_and_keeps_compound():
    strategy = shift_strategy(make_state(), "AAA", -2, "antes")
    assert strategy.plan == {28: "SOFT"}
    assert strategy.compound == "SOFT"
    assert strategy.pit_lap == 28


def test_make_source_is_reproducible_and_has_expected_shapes():
    first = make_source(7, 2, 50, 20, seed=3)
    second = make_source(7, 2, 50, 20, seed=3)
    assert first.lap_uniform.shape == (7, 2, 30)
    assert np.allclose(first.lap_uniform, second.lap_uniform)
    assert np.allclose(first.pit_uniform, second.pit_uniform)
    assert first.failure_uniform.shape == (7, 2)


def test_age_policy_pits_at_the_compound_limit():
    from src.simulation.policy import AgePolicy
    from src.simulation.state import DriverState

    policy = AgePolicy(limits={"HARD": 20.0, "MEDIUM": 18.0})
    young = DriverState(
        driver="AAA", team="T", position=1, compound="HARD", tyre_life=19.0,
        stint=1, recent_pace_s=90.0, cum_time_s=0.0,
    )
    old = DriverState(
        driver="AAA", team="T", position=1, compound="HARD", tyre_life=20.0,
        stint=1, recent_pace_s=90.0, cum_time_s=0.0,
    )
    assert policy.compound_after_pit(young, lap=30) is None
    assert policy.compound_after_pit(old, lap=30) == "MEDIUM"
    # A idade simulada da volta manda, não o estado inicial.
    assert policy.compound_after_pit(young, lap=30, tyre_life=21.0) == "MEDIUM"
