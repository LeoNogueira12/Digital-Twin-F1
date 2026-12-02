"""Políticas do simulador (README, Níveis 3 e 4).

No Nível 3 a política é **fixa**: cada piloto executa o plano de pits observado
na corrida real (mesmas voltas e mesmos compostos). Isso isola a validação do
motor: a única fonte de variação é o modelo de transição, não a escolha de
estratégia.

Na validação como *previsor*, porém, o replay usa informação futura dos rivais
(as voltas de pit que eles realmente fizeram depois do corte, que já reagem a
SC e a incidentes). Por isso existe também a política base π_b: parar quando a
idade do pneu atinge um limiar ajustado no treino, sem olhar o que o rival fez.
Os contrafactuais do Nível 4 continuam usando replay, e isso é declarado.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data.preprocess import clean_laps
from src.simulation.state import DriverState


@dataclass
class ReplayPolicy:
    """Replay da estratégia observada; `None` significa continuar na pista."""

    def compound_after_pit(
        self, driver: DriverState, lap: int, tyre_life: float | None = None
    ) -> str | None:
        return driver.pit_plan.get(lap)


@dataclass
class AgePolicy:
    """π_b: para quando a idade do pneu chega ao limiar do composto atual.

    `limits` é a mediana da idade máxima dos stints observada no treino, por
    composto e circuito. O composto de saída é o próximo da ordem declarada
    (por padrão HARD, depois MEDIUM, depois SOFT, excluindo o atual). Não usa
    nenhum plano futuro do rival, só o estado no início da volta.
    """

    limits: dict[str, float] = field(default_factory=dict)
    order: tuple[str, ...] = ("HARD", "MEDIUM", "SOFT")
    min_laps_remaining: int = 5
    _compound_table: tuple[tuple[str, float, str], ...] = field(
        default=(), init=False, repr=False
    )

    def __post_init__(self) -> None:
        rows: list[tuple[str, float, str]] = []
        for current, limit in self.limits.items():
            next_compound = next(
                (c for c in self.order if c != current and c in self.limits),
                None,
            )
            if next_compound is not None:
                rows.append((str(current), float(limit), str(next_compound)))
        self._compound_table = tuple(rows)

    def compound_after_pit(
        self,
        driver: DriverState,
        lap: int,
        tyre_life: float | None = None,
        laps_total: int | None = None,
    ) -> str | None:
        if laps_total is not None and (laps_total - lap) < self.min_laps_remaining:
            return None
        age = float(driver.tyre_life if tyre_life is None else tyre_life)
        current = str(driver.compound)
        limit = self.limits.get(current)
        if limit is None or age < limit:
            return None
        for compound in self.order:
            if compound != current and compound in self.limits:
                return compound
        return None

    def compounds_after_pit(
        self,
        current_compounds: np.ndarray,
        tyre_life: np.ndarray,
        lap: int,
        laps_total: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Versão vetorizada de `compound_after_pit`: retorna `(pit_mask, new_compounds)`."""
        n = len(current_compounds)
        pit_mask = np.zeros(n, dtype=bool)
        new_compounds = np.full(n, None, dtype=object)
        if not self._compound_table:
            return pit_mask, new_compounds
        if laps_total is not None and (laps_total - lap) < self.min_laps_remaining:
            return pit_mask, new_compounds
        for current, limit, next_compound in self._compound_table:
            hit = (current_compounds == current) & (tyre_life >= limit)
            if hit.any():
                pit_mask |= hit
                new_compounds[hit] = next_compound
        return pit_mask, new_compounds

    def summary(self) -> dict[str, float]:
        return {compound: float(limit) for compound, limit in self.limits.items()}


@dataclass
class ReactiveRivalPolicy:
    """Rivais reagem a SC/VSC e defendem undercut sobre o plano observado.

    - `target_driver` segue sempre `driver.pit_plan` (onde a estratégia
      candidata é aplicada).
    - Rivais (`driver != target_driver`) seguem `driver.pit_plan`, mas podem
      antecipar a parada quando ocorre SC/VSC (com idade ≥ `sc_tyre_fraction`
      do suporte) ou quando `target_driver` para na volta anterior a até
      `undercut_gap_s` atrás (defesa de undercut na volta seguinte).
    """

    target_driver: str | None = None
    support_limits: dict[str, float] = field(default_factory=dict)
    sc_tyre_fraction: float = 0.65
    undercut_tyre_fraction: float = 0.65
    undercut_gap_s: float = 2.5
    min_laps_remaining: int = 5
    order: tuple[str, ...] = ("HARD", "MEDIUM", "SOFT")

    def threshold_for(self, compound: str, fraction: float) -> float:
        limit = self.support_limits.get(str(compound))
        if limit is None:
            return 12.0 * float(fraction)
        return float(limit) * float(fraction)

    def next_compound(
        self,
        driver: DriverState,
        current_compound: str,
        lap: int,
        stint: int,
    ) -> str | None:
        future_pits = sorted(
            (plan_lap, comp)
            for plan_lap, comp in driver.pit_plan.items()
            if plan_lap >= lap and comp is not None
        )
        if future_pits:
            for _, comp in future_pits:
                if str(comp) != str(current_compound):
                    return str(comp)
            return str(future_pits[0][1])
        if stint <= 1:
            for comp in self.order:
                if comp != str(current_compound) and (
                    not self.support_limits or comp in self.support_limits
                ):
                    return comp
        return None

    def compound_after_pit(
        self, driver: DriverState, lap: int, tyre_life: float | None = None
    ) -> str | None:
        return driver.pit_plan.get(lap)


def fit_age_policy(
    laps: pd.DataFrame,
    seasons: tuple[int, ...],
    circuit: str,
) -> AgePolicy:
    """Ajusta o limiar de π_b pela mediana da duração máxima dos stints.

    Usa só voltas limpas das temporadas de treino. A duração de um stint é a
    maior idade de pneu observada nele; a mediana por composto representa a
    parada "típica" daquele circuito sem olhar o resultado da corrida avaliada.
    """
    raw = laps[
        laps["season"].isin(seasons) & (laps["circuit"].astype(str) == circuit)
    ]
    if raw.empty:
        return AgePolicy()
    clean = clean_laps(raw)
    stints = (
        clean.dropna(subset=["tyre_life"])
        .groupby(["event", "driver", "stint"])
        .agg(max_life=("tyre_life", "max"), compound=("compound", "first"))
        .reset_index()
    )
    limits = stints.groupby(stints["compound"].astype(str))["max_life"].median()
    return AgePolicy(
        limits={str(compound): float(value) for compound, value in limits.items()}
    )
