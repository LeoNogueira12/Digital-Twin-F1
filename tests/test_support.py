"""Testes do suporte de pneu e da filtragem de ações."""

from __future__ import annotations

import pytest

from src.simulation.state import DriverState, RaceState
from src.simulation.strategies import Strategy, fixed_strategies
from src.simulation.support import TyreSupport, final_tyre_life, support_for_strategy


def make_state() -> RaceState:
    drivers = [DriverState("AAA", "Team", 1, "HARD", 10.0, 2, 90.0, 0.0, {})]
    return RaceState(2024, "Test GP", "Sakhir", "bahrain", 20, 50, drivers)


def test_final_tyre_life_counts_from_last_future_pit():
    state = make_state()
    no_pit = Strategy("continuar", "AAA", {})
    assert final_tyre_life(state, no_pit) == pytest.approx(40.0)
    one_pit = Strategy("p", "AAA", {31: "SOFT"}, "SOFT", 31)
    assert final_tyre_life(state, one_pit) == pytest.approx(19.0)


def test_support_rejects_continuar_and_keeps_short_final_stint():
    state = make_state()
    support = {"HARD": TyreSupport("HARD", 100, max_life=28, p95_life=23)}
    continue_strategy = Strategy("continuar", "AAA", {})
    assert not support_for_strategy(state, continue_strategy, support)[0]

    short = Strategy("p", "AAA", {40: "HARD"}, "HARD", 40)
    assert support_for_strategy(state, short, support)[0]


def test_fixed_strategies_omits_pit_actions_outside_support():
    state = make_state()
    support = {
        "HARD": TyreSupport("HARD", 100, max_life=28, p95_life=23),
        "SOFT": TyreSupport("SOFT", 100, max_life=24, p95_life=18),
    }
    strategies = fixed_strategies(
        state, "AAA", (25, 40), ("HARD", "SOFT"), support=support
    )
    names = {strategy.name for strategy in strategies}
    assert "parar_25_soft" not in names  # 25 voltas de SOFT > máximo 24
    assert "parar_40_soft" in names
    assert "continuar" in names
    assert next(s for s in strategies if s.name == "continuar").in_support is False
