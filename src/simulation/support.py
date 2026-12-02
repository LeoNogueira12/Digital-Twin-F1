"""Suporte observado de idade de pneu (proteção contra extrapolação).

As árvores do XGBoost são constantes fora do intervalo visto no treino. Se o
otimizador propõe um stint de 32 voltas com um composto cujo máximo observado
em 2023 é 24, o modelo não prevê queda de rendimento: ele simplesmente repete
a folha do último nó. Isso transforma uma ação fora do suporte em uma ação
artificialmente boa.

Aqui calculamos o suporte **no treino** (2023) por circuito e composto. O limite operacional é o **máximo observado** — o mesmo critério que exclui
"25 SOFT" em Sakhir (32 voltas contra máximo de 24). O percentil 95 fica
registrado como referência de robustez. Estratégias acima do máximo são
marcadas e não entram na escolha do MPC.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data.preprocess import clean_laps


@dataclass(frozen=True)
class TyreSupport:
    compound: str
    n_laps: int
    max_life: float
    p95_life: float

    @property
    def limit(self) -> float:
        """Limite de suporte observado usado para filtrar ações candidatas."""
        return self.max_life


def fit_tyre_support(
    laps: pd.DataFrame,
    season: int,
    circuit: str,
    compounds: tuple[str, ...] = ("SOFT", "MEDIUM", "HARD"),
) -> dict[str, TyreSupport]:
    """Suporte de idade por composto, usando só voltas limpas do treino."""
    raw = laps[(laps["season"] == season) & (laps["circuit"] == circuit)]
    if raw.empty:
        raise ValueError(f"sem voltas para {season} {circuit}")
    clean = clean_laps(raw)
    support: dict[str, TyreSupport] = {}
    for compound in compounds:
        values = clean.loc[
            clean["compound"].astype(str) == compound, "tyre_life"
        ].dropna()
        if len(values) < 5:
            continue
        support[compound] = TyreSupport(
            compound=compound,
            n_laps=int(len(values)),
            max_life=float(values.max()),
            p95_life=float(values.quantile(0.95)),
        )
    return support


def final_tyre_life(state, strategy) -> float:
    """Idade do pneu no fim da corrida se a estratégia for executada.

    O último pit futuro reinicia o pneu; sem pit futuro, a idade cresce até a
    bandeirada. O pneu trocado na volta L tem idade 1 na volta L+1 e, portanto,
    idade `laps_total - L` na última volta.
    """
    target = next(driver for driver in state.drivers if driver.driver == strategy.target)
    future = sorted(lap for lap in strategy.plan if state.lap < lap < state.laps_total)
    if future:
        return float(state.laps_total - future[-1])
    return float(target.tyre_life + (state.laps_total - state.lap))


def support_for_strategy(state, strategy, support: dict[str, TyreSupport]) -> tuple[bool, float | None]:
    """Diz se a idade final cabe no suporte e devolve o limite usado."""
    if strategy.compound is None:
        # Estratégia sem pit (continuar) usa o composto atual.
        target = next(driver for driver in state.drivers if driver.driver == strategy.target)
        compound = target.compound
    else:
        compound = strategy.compound
    rule = support.get(str(compound))
    if rule is None:
        return True, None
    life = final_tyre_life(state, strategy)
    return life <= rule.limit, rule.limit
