"""Backtest causal dos contrafactuais (E5).

O modelo foi treinado sob as políticas observadas das equipes. Para checar se o
Δ simulado de uma intervenção de pit é crível, comparamos pares reais com
estratégias diferentes (companheiros de equipe ou estados semelhantes) e
medimos se o Δ de posição/tempo simulado acompanha o Δ realizado.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import canonical_team
from src.evaluation.metrics import final_positions_from_laps
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.policy import ReplayPolicy
from src.simulation.state import RaceState, build_state
from src.simulation.strategies import Strategy, apply_strategy


@dataclass(frozen=True)
class PairSpec:
    season: int
    event: str
    circuit: str
    cut_lap: int
    driver_a: str
    driver_b: str
    kind: str  # teammate | similar_state


def _state_row(race: pd.DataFrame, driver: str, cut: int) -> pd.Series:
    row = race[(race["driver"] == driver) & (race["lap_number"] == cut)]
    if row.empty:
        raise KeyError(driver)
    return row.iloc[0]


def _remaining_pit_laps(race: pd.DataFrame, driver: str, cut: int) -> list[int]:
    own = race[race["driver"] == driver].sort_values("lap_number")
    pit_rows = own[own["pit_in"].fillna(False).astype(bool)]
    return [int(lap) for lap in pit_rows["lap_number"] if int(lap) > cut]


def _finished_race(race: pd.DataFrame, driver: str, total: int) -> bool:
    own = race[race["driver"] == driver]
    if own.empty:
        return False
    return int(own["lap_number"].max()) >= total - 1


def find_teammate_pairs(
    laps: pd.DataFrame,
    seasons: tuple[int, ...] = (2024,),
    cut_fraction: float = 0.4,
) -> list[PairSpec]:
    """Companheiros com planos de pit restantes distintos após o corte."""
    pairs: list[PairSpec] = []
    frame = laps[laps["season"].isin(seasons)]
    for (season, event, circuit), race in frame.groupby(["season", "event", "circuit"]):
        if race["compound"].isin(["INTERMEDIATE", "WET"]).any():
            continue
        total = int(race["laps_total"].iloc[0])
        cut = max(2, min(total - 2, int(round(cut_fraction * total))))
        at_cut = race[race["lap_number"] == cut]
        if at_cut.empty:
            continue
        by_team: dict[str, list[str]] = {}
        for row in at_cut.itertuples():
            team = canonical_team(str(row.team))
            by_team.setdefault(team, []).append(str(row.driver))
        for drivers in by_team.values():
            if len(drivers) < 2:
                continue
            for i, a in enumerate(drivers):
                if not _finished_race(race, a, total):
                    continue
                for b in drivers[i + 1 :]:
                    if not _finished_race(race, b, total):
                        continue
                    pits_a = _remaining_pit_laps(race, a, cut)
                    pits_b = _remaining_pit_laps(race, b, cut)
                    if pits_a == pits_b:
                        continue
                    pairs.append(
                        PairSpec(
                            season=int(season),
                            event=str(event),
                            circuit=str(circuit),
                            cut_lap=cut,
                            driver_a=a,
                            driver_b=b,
                            kind="teammate",
                        )
                    )
    return pairs


def find_similar_state_pairs(
    laps: pd.DataFrame,
    seasons: tuple[int, ...] = (2024,),
    cut_fraction: float = 0.4,
    max_position_gap: int = 2,
    max_tyre_life_gap: float = 3.0,
    max_pairs_per_race: int = 6,
) -> list[PairSpec]:
    """Pares com estado semelhante no corte e estratégias de pit diferentes."""
    pairs: list[PairSpec] = []
    frame = laps[laps["season"].isin(seasons)]
    for (season, event, circuit), race in frame.groupby(["season", "event", "circuit"]):
        if race["compound"].isin(["INTERMEDIATE", "WET"]).any():
            continue
        total = int(race["laps_total"].iloc[0])
        cut = max(2, min(total - 2, int(round(cut_fraction * total))))
        at_cut = race[race["lap_number"] == cut].dropna(subset=["position", "tyre_life"])
        drivers = [str(d) for d in at_cut["driver"].tolist()]
        local: list[PairSpec] = []
        for i, a in enumerate(drivers):
            if not _finished_race(race, a, total):
                continue
            row_a = _state_row(race, a, cut)
            pits_a = _remaining_pit_laps(race, a, cut)
            for b in drivers[i + 1 :]:
                if not _finished_race(race, b, total):
                    continue
                row_b = _state_row(race, b, cut)
                if abs(int(row_a["position"]) - int(row_b["position"])) > max_position_gap:
                    continue
                if abs(float(row_a["tyre_life"]) - float(row_b["tyre_life"])) > max_tyre_life_gap:
                    continue
                if str(row_a["compound"]) != str(row_b["compound"]):
                    continue
                pits_b = _remaining_pit_laps(race, b, cut)
                if pits_a == pits_b:
                    continue
                # Evita duplicar pares que já são companheiros.
                if canonical_team(str(row_a["team"])) == canonical_team(str(row_b["team"])):
                    continue
                local.append(
                    PairSpec(
                        season=int(season),
                        event=str(event),
                        circuit=str(circuit),
                        cut_lap=cut,
                        driver_a=a,
                        driver_b=b,
                        kind="similar_state",
                    )
                )
        local = local[:max_pairs_per_race]
        pairs.extend(local)
    return pairs


def _observed_strategy(state: RaceState, driver: str) -> Strategy:
    own = next(d for d in state.drivers if d.driver == driver)
    last = sorted(own.pit_plan.items())[-1] if own.pit_plan else None
    return Strategy(
        f"observado_{driver}",
        driver,
        dict(own.pit_plan),
        last[1] if last else None,
        last[0] if last else None,
    )


def _realized_metrics(
    laps: pd.DataFrame,
    season: int,
    event: str,
    cut: int,
    driver: str,
) -> dict[str, float]:
    race = laps[(laps["season"] == season) & (laps["event"] == event)]
    own = race[race["driver"] == driver].sort_values("lap_number")
    at_cut = own[own["lap_number"] == cut]
    if at_cut.empty:
        raise KeyError(driver)
    cum_to_cut = float(own[own["lap_number"] <= cut]["lap_time_s"].sum())
    cum_total = float(own["lap_time_s"].sum())
    total_laps = int(race["laps_total"].iloc[0])
    laps_completed = int(own["lap_number"].max())
    finals = final_positions_from_laps(race)
    # Só compara tempo restante quando o piloto completou todas as voltas;
    # carros com volta a menos (lapped) ou DNF têm soma em menos voltas.
    remaining = (cum_total - cum_to_cut) if laps_completed >= total_laps else float("nan")
    return {
        "final_position": float(finals[driver]),
        "remaining_time_s": remaining,
    }


def evaluate_pair(
    pair: PairSpec,
    laps: pd.DataFrame,
    lap_model,
    pit_fits,
    failure_model,
    curves,
    artifacts,
    *,
    rollouts: int = 400,
    seed: int = 21,
) -> dict:
    """Simula os dois planos observados com CRN e compara Δ_sim a Δ_real."""
    state = build_state(laps, pair.season, pair.event, pair.cut_lap, curves=curves)
    strategy_a = _observed_strategy(state, pair.driver_a)
    strategy_b = _observed_strategy(state, pair.driver_b)
    source = make_source(
        rollouts,
        len(state.drivers),
        state.laps_total,
        state.lap,
        seed,
        noise=artifacts.noise,
        level_laps=level_laps_from_state(state),
    )
    policy = ReplayPolicy()
    out_a = simulate_race(
        apply_strategy(state, strategy_a),
        lap_model,
        pit_fits,
        failure_model,
        policy,
        n_rollouts=rollouts,
        source=source,
        calibrator=artifacts.calibrator,
        failure_lap_fractions=artifacts.failure_lap_fractions,
        deg_curves=curves,
    )
    out_b = simulate_race(
        apply_strategy(state, strategy_b),
        lap_model,
        pit_fits,
        failure_model,
        policy,
        n_rollouts=rollouts,
        source=source,
        calibrator=artifacts.calibrator,
        failure_lap_fractions=artifacts.failure_lap_fractions,
        deg_curves=curves,
    )
    idx_a = out_a.drivers.index(pair.driver_a)
    idx_b = out_b.drivers.index(pair.driver_b)
    # Para o Δ simulado entre carros, usamos a posição média de cada um sob
    # o próprio plano (CRN); o Δ de tempo restante usa a média dos rollouts
    # em que ambos terminam.
    sim_pos_a = float(out_a.final_position[:, idx_a].mean())
    sim_pos_b = float(out_b.final_position[:, idx_b].mean())
    finished_a = out_a.retired_lap[:, idx_a] < 0
    finished_b = out_b.retired_lap[:, idx_b] < 0
    both = finished_a & finished_b
    if both.any():
        rem_a = out_a.cumulative_time_s[both, idx_a] - state.drivers[
            state.driver_names.index(pair.driver_a)
        ].cum_time_s
        rem_b = out_b.cumulative_time_s[both, idx_b] - state.drivers[
            state.driver_names.index(pair.driver_b)
        ].cum_time_s
        sim_delta_time = float(np.mean(rem_a - rem_b))
    else:
        sim_delta_time = float("nan")

    real_a = _realized_metrics(laps, pair.season, pair.event, pair.cut_lap, pair.driver_a)
    real_b = _realized_metrics(laps, pair.season, pair.event, pair.cut_lap, pair.driver_b)
    return {
        "season": pair.season,
        "event": pair.event,
        "circuit": pair.circuit,
        "cut_lap": pair.cut_lap,
        "kind": pair.kind,
        "driver_a": pair.driver_a,
        "driver_b": pair.driver_b,
        "pit_laps_a": str(_remaining_pit_laps(
            laps[(laps["season"] == pair.season) & (laps["event"] == pair.event)],
            pair.driver_a,
            pair.cut_lap,
        )),
        "pit_laps_b": str(_remaining_pit_laps(
            laps[(laps["season"] == pair.season) & (laps["event"] == pair.event)],
            pair.driver_b,
            pair.cut_lap,
        )),
        "sim_delta_position_a_minus_b": sim_pos_a - sim_pos_b,
        "real_delta_position_a_minus_b": real_a["final_position"] - real_b["final_position"],
        "sim_delta_remaining_s_a_minus_b": sim_delta_time,
        "real_delta_remaining_s_a_minus_b": (
            real_a["remaining_time_s"] - real_b["remaining_time_s"]
        ),
    }


def summarize_backtest(table: pd.DataFrame) -> pd.DataFrame:
    """Correlação e MAE entre Δ simulado e Δ realizado, por tipo de par."""
    rows = []
    for kind, group in table.groupby("kind"):
        for metric in ("position", "remaining_s"):
            sim_col = f"sim_delta_{metric}_a_minus_b"
            real_col = f"real_delta_{metric}_a_minus_b"
            if metric == "remaining_s":
                sim_col = "sim_delta_remaining_s_a_minus_b"
                real_col = "real_delta_remaining_s_a_minus_b"
            else:
                sim_col = "sim_delta_position_a_minus_b"
                real_col = "real_delta_position_a_minus_b"
            sim = group[sim_col].to_numpy(dtype=float)
            real = group[real_col].to_numpy(dtype=float)
            mask = np.isfinite(sim) & np.isfinite(real)
            if mask.sum() < 2:
                corr = float("nan")
            else:
                corr = float(np.corrcoef(sim[mask], real[mask])[0, 1])
            rows.append(
                {
                    "kind": kind,
                    "metric": metric,
                    "n_pairs": int(mask.sum()),
                    "corr_sim_vs_real": round(corr, 4) if np.isfinite(corr) else corr,
                    "mae_delta": round(float(np.mean(np.abs(sim[mask] - real[mask]))), 4)
                    if mask.any()
                    else float("nan"),
                    "mean_real_abs_delta": round(float(np.mean(np.abs(real[mask]))), 4)
                    if mask.any()
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)
