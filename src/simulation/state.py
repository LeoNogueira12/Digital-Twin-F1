"""Estado inicial de uma corrida para os rollouts (README, Nível 3).

O estado é extraído de uma corrida real numa volta de corte: posição, composto,
idade do pneu, stint, ritmo recente, tempo acumulado e o plano de pits que
ainda resta. Nada de informação futura entra nas features do modelo: o plano
de pits é a *política fixa* (replay da estratégia observada), não uma feature.

O tempo acumulado é relativo ao líder no corte; assim os rollouts preservam os
gaps reais de largada do trecho simulado.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.config import CIRCUIT_TO_JOLPICA
from src.data.preprocess import add_car_level, prepare_laps
from src.models.degradation import StintCurve


@dataclass
class DriverState:
    driver: str
    team: str
    position: int
    compound: str
    tyre_life: float
    stint: int
    recent_pace_s: float
    cum_time_s: float  # relativo ao líder no corte
    pit_plan: dict[int, str] = field(default_factory=dict)
    car_level_s: float | None = None  # nível fixo da corrida (alvo do Nível 1b)
    level_laps_n: int = 0  # voltas limpas usadas para estimar o nível até o corte


@dataclass
class RaceState:
    season: int
    event: str
    circuit: str
    pit_circuit_id: str
    lap: int
    laps_total: int
    drivers: list[DriverState]

    @property
    def driver_names(self) -> list[str]:
        return [driver.driver for driver in self.drivers]


def build_state(
    laps: pd.DataFrame,
    season: int,
    event: str,
    lap: int,
    curves: dict[tuple[str, str], StintCurve] | None = None,
) -> RaceState:
    """Monta o estado na volta `lap` a partir dos dados brutos da corrida.

    Com `curves`, o nível do carro é a mediana de `corrigido − curva` em todas
    as voltas limpas até o corte (e `level_laps_n` diz quantas foram). Sem
    `curves`, cai na estimativa antiga das duas primeiras voltas.
    """
    raw = laps[(laps["season"] == season) & (laps["event"] == event)].copy()
    if raw.empty:
        raise ValueError(f"corrida não encontrada: {season} {event}")
    laps_total = int(raw["laps_total"].iloc[0])
    if not (1 < lap < laps_total):
        raise ValueError(f"volta de corte inválida: {lap} (total {laps_total})")

    prepared = prepare_laps(raw)
    # Nível do carro conhecido até o corte, já descontada a curva física. É a
    # base do alvo de ritmo do modelo principal e do tempo absoluto do motor.
    levelled = add_car_level(prepared, max_lap=lap, curves=curves)
    circuit = str(raw["circuit"].iloc[0])
    at_cut = raw[raw["lap_number"] == lap].set_index("driver")
    if at_cut.empty:
        raise ValueError(f"sem dados na volta {lap}")

    drivers: list[DriverState] = []
    for driver, row in at_cut.iterrows():
        history = raw[(raw["driver"] == driver) & (raw["lap_number"] <= lap)].sort_values(
            "lap_number"
        )
        if history["lap_number"].iloc[-1] != lap:
            raise ValueError(f"{driver} não tem a volta {lap}")
        cum_time = float(history["lap_time_s"].sum())

        # A âncora deve refletir o stint atual, não a mediana global que ainda
        # carrega voltas do composto antigo. Logo depois de um pit, a mediana
        # global fica 1-2 s lenta e, se congelada, enviesa todo o rollout.
        current_stint = int(row["stint"])
        clean = prepared[
            (prepared["driver"] == driver)
            & (prepared["stint"] == current_stint)
            & (prepared["lap_number"] <= lap)
        ]
        recent = clean["lap_time_corrected_s"].dropna().tail(3)
        if len(recent):
            recent_pace = float(recent.median())
        else:  # fallback: ritmo médio do trecho, sem usar volta futura
            recent_pace = float(history["lap_time_s"].mean())
        recent_pace = float(recent_pace)
        driver_level = levelled.loc[
            levelled["driver"].astype(str) == str(driver), "car_level_s"
        ]
        car_level = (
            float(driver_level.iloc[0]) if len(driver_level) else float("nan")
        )
        driver_level_n = levelled.loc[
            levelled["driver"].astype(str) == str(driver), "level_laps_n"
        ]
        level_laps_n = 0
        if len(driver_level_n) and pd.notna(driver_level_n.iloc[0]):
            level_laps_n = int(driver_level_n.iloc[0])

        own = raw[(raw["driver"] == driver)].set_index("lap_number").sort_index()
        plan: dict[int, str] = {}
        for pit_lap in own.index[own["pit_in"].fillna(False).astype(bool)]:
            pit_lap = int(pit_lap)
            if lap < pit_lap < laps_total - 1 and pit_lap + 1 in own.index:
                new_compound = own.loc[pit_lap + 1, "compound"]
                if pd.notna(new_compound):
                    plan[pit_lap] = str(new_compound)

        drivers.append(
            DriverState(
                driver=str(driver),
                team=str(row["team"]),
                position=int(row["position"]),
                compound=str(row["compound"]),
                tyre_life=float(row["tyre_life"]),
                stint=int(row["stint"]),
                recent_pace_s=recent_pace,
                cum_time_s=cum_time,
                pit_plan=plan,
                car_level_s=car_level,
                level_laps_n=level_laps_n,
            )
        )

    leader = min(driver.cum_time_s for driver in drivers)
    for driver in drivers:
        driver.cum_time_s -= leader
    drivers.sort(key=lambda driver: driver.position)

    return RaceState(
        season=season,
        event=event,
        circuit=circuit,
        pit_circuit_id=CIRCUIT_TO_JOLPICA.get(circuit, circuit.lower()),
        lap=lap,
        laps_total=laps_total,
        drivers=drivers,
    )
