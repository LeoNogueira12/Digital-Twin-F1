"""Estratégias candidatas para o Nível 4.

Uma estratégia é o plano de pits de **um** piloto; os rivais mantêm o plano
observado (rivais scriptados). O motor roda cada estratégia a partir do mesmo
estado e com a mesma fonte de números aleatórios, para que a comparação seja
pareada.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from src.simulation.state import RaceState
from src.simulation.support import TyreSupport, final_tyre_life, support_for_strategy


@dataclass
class Strategy:
    name: str
    target: str
    plan: dict[int, str]
    compound: str | None = None
    pit_lap: int | None = None
    in_support: bool = True
    final_tyre_life: float | None = None
    support_limit: float | None = None


def apply_strategy(state: RaceState, strategy: Strategy) -> RaceState:
    """Copia o estado e troca apenas o plano de pits do piloto-alvo."""
    cloned = deepcopy(state)
    for driver in cloned.drivers:
        if driver.driver == strategy.target:
            driver.pit_plan = dict(strategy.plan)
            break
    else:
        raise ValueError(f"piloto não encontrado no estado: {strategy.target}")
    return cloned


DRY_COMPOUNDS = frozenset({"SOFT", "MEDIUM", "HARD"})


def is_regulation_valid(
    strategy: Strategy,
    initial_compound: str,
    laps_total: int,
    prior_compounds: set[str] | None = None,
) -> bool:
    """Valida o regulamento: >= 2 compostos secos distintos e sem pit na última volta."""
    if any(lap >= laps_total - 1 for lap in strategy.plan):
        return False
    used = set(prior_compounds) if prior_compounds else {str(initial_compound)}
    used.update(str(c) for c in strategy.plan.values())
    dry_used = used & DRY_COMPOUNDS
    return len(dry_used) >= 2


def mpc_candidates(
    state: RaceState,
    target: str,
    offsets: tuple[int, ...] = (1, 5, 10),
    compound: str = "HARD",
    stay_until: int | None = None,
    stay_compound: str | None = None,
    extra_compounds: tuple[str, ...] = (),
    include_two_stop: bool = False,
) -> list[Strategy]:
    """Ações candidatas do MPC: continuar, parar em `lap+k` e ficar até X.

    `offsets` são em voltas à frente do corte (1 = parar na próxima volta).
    `stay_until` acrescenta a ação "ficar na pista até a volta X e parar" —
    é a opção intermediária entre parar agora e abandonar o pit até o fim, que
    faltava ao MPC quando o grid de offsets ficava fora do suporte de pneu.
    `stay_compound` (padrão: o mesmo de `compound`) é o composto do pit em X.
    Ações com a mesma volta de pit são deduplicadas, preservando a primeira.
    """
    all_compounds = (compound,) + tuple(c for c in extra_compounds if c != compound)
    strategies = [Strategy("continuar", target, {})]
    for comp in all_compounds:
        suffix = "" if comp == compound else f"_{comp.lower()}"
        for offset in offsets:
            pit_lap = state.lap + offset
            name = ("parar_agora" if offset == 1 else f"parar_em_{offset}") + suffix
            strategies.append(Strategy(name, target, {pit_lap: comp}, comp, pit_lap))
    if stay_until is not None:
        new_compound = stay_compound or compound
        strategies.append(
            Strategy(
                f"ficar_ate_{stay_until}",
                target,
                {stay_until: new_compound},
                new_compound,
                stay_until,
            )
        )
    if include_two_stop and (state.laps_total - state.lap) >= 20:
        lap1 = state.lap + 1
        lap2 = state.lap + (state.laps_total - state.lap) // 2
        if lap1 < lap2 < state.laps_total - 2:
            strategies.append(
                Strategy(
                    f"dois_pits_{lap1}_{lap2}",
                    target,
                    {lap1: "MEDIUM", lap2: "HARD"},
                    "MEDIUM",
                    lap1,
                )
            )
    unique: list[Strategy] = []
    seen_keys: set = set()
    for strategy in strategies:
        if strategy.plan:
            key = (
                tuple(sorted(strategy.plan.items()))
                if (extra_compounds or include_two_stop)
                else strategy.pit_lap
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)
        unique.append(strategy)
    return unique


def fixed_strategies(
    state: RaceState,
    target: str,
    pit_laps: tuple[int, ...],
    compounds: tuple[str, ...] = ("HARD", "SOFT"),
    support: dict[str, TyreSupport] | None = None,
) -> list[Strategy]:
    """Replay, continuar sem parar e paradas fixas em voltas/compostos.

    Quando `support` é fornecido, ações de pit cujo stint final excede o
    percentil 95 observado no treino são omitidas. Replay e continuar ficam
    sempre na lista, mas marcados com `in_support=False` se extrapolarem, para
    que a comparação mostre por que não são elegíveis.
    """
    observed = next(driver for driver in state.drivers if driver.driver == target)
    first_pit = next(iter(sorted(observed.pit_plan.items())), None)
    strategies = [
        Strategy(
            "observado",
            target,
            dict(observed.pit_plan),
            first_pit[1] if first_pit else None,
            first_pit[0] if first_pit else None,
        ),
        Strategy("continuar", target, {}),
    ]
    for compound in compounds:
        for lap in pit_laps:
            if state.lap < lap < state.laps_total - 1:
                strategy = Strategy(
                    f"parar_{lap}_{compound.lower()}",
                    target,
                    {lap: compound},
                    compound,
                    lap,
                )
                if support is not None:
                    ok, limit = support_for_strategy(state, strategy, support)
                    strategy.in_support = ok
                    strategy.support_limit = limit
                    strategy.final_tyre_life = final_tyre_life(state, strategy)
                    if not ok:
                        continue
                strategies.append(strategy)

    if support is not None:
        for strategy in strategies:
            ok, limit = support_for_strategy(state, strategy, support)
            strategy.in_support = ok
            strategy.support_limit = limit
            strategy.final_tyre_life = final_tyre_life(state, strategy)
    return strategies


def shift_strategy(
    state: RaceState,
    target: str,
    delta: int,
    name: str,
    support: dict[str, TyreSupport] | None = None,
) -> Strategy:
    """Desloca o próximo pit observado em `delta` voltas, mantendo o composto."""
    observed = next(driver for driver in state.drivers if driver.driver == target)
    if not observed.pit_plan:
        raise ValueError(f"{target} não tem pit futuro para deslocar")
    lap, compound = next(iter(sorted(observed.pit_plan.items())))
    strategy = Strategy(name, target, {lap + delta: compound}, compound, lap + delta)
    if support is not None:
        ok, limit = support_for_strategy(state, strategy, support)
        strategy.in_support = ok
        strategy.support_limit = limit
        strategy.final_tyre_life = final_tyre_life(state, strategy)
    return strategy
