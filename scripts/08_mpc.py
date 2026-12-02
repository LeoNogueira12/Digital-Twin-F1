"""Nível 4/4b — MPC em malha aberta sobre a trajetória observada.

A cada volta t (21 a 36 por padrão), a partir do estado real da corrida naquela
volta, compara ações: continuar, parar já, em 5 ou em 10 voltas e **ficar até
a volta X** (X = pit observado, ou `--stay-until`). A ação "ficar até X"
permite um pit intermediário mesmo quando os offsets fixos caem fora do
suporte de pneu. Use `--target`, `--season` e `--event` para trocar o alvo
(ex.: ZHO em Catalunya 2024) e `--sc` para ligar SC/VSC com o hazard agregado.

Cada ação é avaliada com 1.000 rollouts do motor, com a mesma fonte de números
aleatórios dentro da comparação. O MPC **reavalia a cada volta** (horizonte
deslizante): só recomenda parar quando a ação de pit na volta seguinte vence a
segunda melhor ação elegível com 95% de confiança no IC pareado (bootstrap da
diferença de pontos). Se a melhor ação for um pit mais adiante, o MPC
"aguarda" e replaneja; se a diferença não for significativa, registra
"indistinguível" em vez de recomendar. Ações fora do suporte de pneu não são
simuladas: a árvore extrapola e o valor não estima o resultado real.

Limitação declarada: a trajetória de estados é a observada, não a simulada sob
a política escolhida (MPC em malha aberta). Um MPC em malha fechada exigiria
propagar o estado escolhido e reavaliar a partir dele.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR, JOLPICA_CIRCUITS
from src.data.jolpica import race_results
from src.data.preprocess import prepare_laps_with_degradation
from src.models.failures import fit_failure_model
from src.models.lap_time import MODEL_TARGET, PACE_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.models.safety_car import fit_safety_car_model, load_global_hazard
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.policy import ReactiveRivalPolicy, ReplayPolicy
from src.simulation.scoring import bootstrap_mean_ci, cvar_10, p_podium, points_from_positions
from src.simulation.state import build_state
from src.simulation.strategies import apply_strategy, mpc_candidates
from src.simulation.support import (
    final_tyre_life,
    fit_tyre_support,
    support_for_strategy,
)

SEASON, EVENT = 2024, "Sakhir Grand Prix"
TARGET = "VER"
CUT_START, CUT_END = 0.37, 0.63  # janela do MPC como fração da corrida
ROLLOUTS = 1_000
SEED = 21


def load_models():
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared, curves = prepare_laps_with_degradation(laps)
    train = prepared[
        (prepared["split"] == "train") & prepared[MODEL_TARGET].notna() & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv")
    best = grid.iloc[0]
    lap_model = QuantileLapTimeModel(
        params={
            "max_depth": int(best["max_depth"]),
            "learning_rate": float(best["learning_rate"]),
            "n_estimators": int(best["n_estimators"]),
        },
        target=MODEL_TARGET,
    ).fit(train)
    loss_train = extract_pit_losses(laps[laps["season"] == 2023])
    pit_fits, _ = fit_loss_by_circuit(loss_train)
    failure_model = fit_failure_model(race_results(2023))
    return laps, lap_model, pit_fits, failure_model, curves


def mean_position(output, target_index: int) -> float:
    return float(output.final_position[:, target_index].mean())


def points(output, target_index: int) -> np.ndarray:
    return points_from_positions(
        output.final_position[:, target_index],
        output.retired_lap[:, target_index] >= 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sc", action="store_true", help="incluir SC/VSC (Nível 4b)")
    parser.add_argument(
        "--rollouts", type=int, default=None,
        help="rollouts por ação (padrão: 1000; 400 no 4b)",
    )
    parser.add_argument(
        "--stay-until", type=int, default=None,
        help="volta X da ação 'ficar até X' (padrão: pit observado do alvo)",
    )
    parser.add_argument("--target", default=TARGET, help="piloto-alvo (padrão: VER)")
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--event", default=EVENT)
    parser.add_argument(
        "--first-lap", type=int, default=None,
        help="primeira volta do MPC (padrão: 37%% da corrida)",
    )
    parser.add_argument(
        "--last-lap", type=int, default=None,
        help="última volta do MPC (padrão: 63%% da corrida)",
    )
    parser.add_argument("--prefix", default=None, help="prefixo dos arquivos de saída")
    parser.add_argument(
        "--reactive", action="store_true",
        help="usar ReactiveRivalPolicy (rivais reagem a SC/VSC e undercut)",
    )
    args = parser.parse_args()
    prefix = args.prefix or ("level4b_mpc" if args.sc else "level4_mpc")
    rollouts = args.rollouts or (400 if args.sc else ROLLOUTS)
    target = args.target

    laps, lap_model, pit_fits, failure_model, curves = load_models()
    race = laps[(laps["season"] == args.season) & (laps["event"] == args.event)]
    if race.empty:
        raise SystemExit(f"corrida não encontrada: {args.season} {args.event}")
    circuit = str(race["circuit"].iloc[0])
    total_laps = int(race["laps_total"].iloc[0])
    first_lap = args.first_lap or max(2, int(round(CUT_START * total_laps)))
    last_lap = args.last_lap or min(total_laps - 2, int(round(CUT_END * total_laps)))
    artifacts = load_engine_artifacts()
    sc_model = (
        fit_safety_car_model(laps, global_hazard=load_global_hazard())
        if args.sc else None
    )
    support = fit_tyre_support(laps, 2023, circuit)
    support_limits = {c: float(r.max_life) for c, r in support.items()}
    policy = (
        ReactiveRivalPolicy(target_driver=target, support_limits=support_limits)
        if args.reactive
        else ReplayPolicy()
    )
    rows = []
    chosen = None
    print(
        f"MPC: {rollouts} rollouts/ação, SC={'on' if args.sc else 'off'}, "
        f"{args.season} {circuit} {target}, voltas {first_lap}–{last_lap}",
        flush=True,
    )

    for lap in range(first_lap, last_lap + 1):
        state = build_state(laps, args.season, args.event, lap, curves=curves)
        target_index = [d.driver for d in state.drivers].index(target)
        # E1: divide os rollouts em dois conjuntos independentes (seleção vs teste)
        # para eliminar o viés de seleção ao comparar o melhor contra o segundo.
        half = max(1, rollouts // 2)
        source_select = make_source(half, len(state.drivers), state.laps_total,
                                    state.lap, SEED + lap, noise=artifacts.noise,
                                    level_laps=level_laps_from_state(state))
        source_eval = make_source(rollouts - half, len(state.drivers), state.laps_total,
                                  state.lap, SEED + 10_000 + lap, noise=artifacts.noise,
                                  level_laps=level_laps_from_state(state))
        sc_plan_select = (
            sc_model.sample_plan(half, state.laps_total, state.lap,
                                 state.circuit, SEED + 100 + lap)
            if sc_model is not None else None
        )
        sc_plan_eval = (
            sc_model.sample_plan(rollouts - half, state.laps_total, state.lap,
                                 state.circuit, SEED + 10_100 + lap)
            if sc_model is not None else None
        )

        observed = next(d for d in state.drivers if d.driver == target)
        observed_pit = min(observed.pit_plan) if observed.pit_plan else None
        stay_until = args.stay_until or observed_pit
        stay_compound = (
            observed.pit_plan.get(stay_until, "HARD") if stay_until is not None else "HARD"
        )
        candidates = mpc_candidates(
            state, target, stay_until=stay_until, stay_compound=stay_compound,
            extra_compounds=("MEDIUM",), include_two_stop=True,
        )
        candidates = [s for s in candidates if s.pit_lap is None or s.pit_lap < state.laps_total - 1]
        for strategy in candidates:
            ok, limit = support_for_strategy(state, strategy, support)
            strategy.in_support = ok
            strategy.support_limit = limit
            strategy.final_tyre_life = final_tyre_life(state, strategy)

        evaluated = {}
        expected_positions = {}
        podium_probs = {}
        cvar10_pts = {}
        for strategy in candidates:
            if not strategy.in_support:
                continue
            output = simulate_race(
                apply_strategy(state, strategy), lap_model, pit_fits,
                failure_model, policy, n_rollouts=half, source=source_select,
                sc_plan=sc_plan_select,
                calibrator=artifacts.calibrator,
                failure_lap_fractions=artifacts.failure_lap_fractions,
                deg_curves=curves,
                traffic=artifacts.traffic,
            )
            pts = points(output, target_index)
            evaluated[strategy.name] = float(pts.mean())
            expected_positions[strategy.name] = mean_position(output, target_index)
            podium_probs[strategy.name] = p_podium(
                output.final_position[:, target_index],
                output.retired_lap[:, target_index] >= 0,
            )
            cvar10_pts[strategy.name] = cvar_10(pts)

        eligible = [s for s in candidates if s.in_support and s.name in evaluated]
        if not eligible:
            rows.append(
                {"lap": lap, "best_action": "sem_acao_elegivel", "decision": "aguardar"}
            )
            print(f"  volta {lap}: sem ação elegível (todas fora do suporte)", flush=True)
            continue

        ranked = sorted(eligible, key=lambda s: evaluated[s.name], reverse=True)
        best = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        diff = low = high = float("nan")
        min_effect_pts = 0.5
        if second is not None:
            out_best = simulate_race(
                apply_strategy(state, best), lap_model, pit_fits,
                failure_model, policy, n_rollouts=rollouts - half, source=source_eval,
                sc_plan=sc_plan_eval,
                calibrator=artifacts.calibrator,
                failure_lap_fractions=artifacts.failure_lap_fractions,
                deg_curves=curves,
                traffic=artifacts.traffic,
            )
            out_second = simulate_race(
                apply_strategy(state, second), lap_model, pit_fits,
                failure_model, policy, n_rollouts=rollouts - half, source=source_eval,
                sc_plan=sc_plan_eval,
                calibrator=artifacts.calibrator,
                failure_lap_fractions=artifacts.failure_lap_fractions,
                deg_curves=curves,
                traffic=artifacts.traffic,
            )
            diff, low, high = bootstrap_mean_ci(
                points(out_best, target_index) - points(out_second, target_index),
                seed=SEED + lap,
            )
        significant = bool(second is not None and low > min_effect_pts)

        plan_lap = best.pit_lap
        if plan_lap is None:
            decision = "continuar"
        elif plan_lap > lap + 1:
            decision = "aguardar"
        elif significant:
            decision = "parar"
        else:
            decision = "indistinguivel"

        rows.append(
            {
                "lap": lap,
                **{f"expected_points_{name}": round(value, 3) for name, value in evaluated.items()},
                **{f"mean_position_{name}": round(value, 3) for name, value in expected_positions.items()},
                **{f"p_podium_{name}": round(value, 3) for name, value in podium_probs.items()},
                **{f"cvar10_{name}": round(value, 3) for name, value in cvar10_pts.items()},
                **{f"support_{s.name}": s.in_support for s in candidates},
                "plan_lap": plan_lap,
                "best_action": best.name,
                "runner_up": second.name if second is not None else None,
                "diff_points_best_second": round(diff, 3),
                "diff_ci95_low": round(low, 3),
                "diff_ci95_high": round(high, 3),
                "significant": significant,
                "decision": decision,
            }
        )
        if second is not None:
            print(
                f"  volta {lap}: {best.name} {evaluated[best.name]:.2f} pts vs "
                f"{second.name} {evaluated[second.name]:.2f}; "
                f"Δ {diff:+.2f} [{low:+.2f}, {high:+.2f}]; {decision}",
                flush=True,
            )
        else:
            print(
                f"  volta {lap}: {best.name} é a única ação elegível; {decision}",
                flush=True,
            )
        if decision == "parar":
            chosen = plan_lap
            break

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    final = next((row for row in rows if row.get("decision") == "parar"), None)
    if final is not None:
        print(
            f"\nMPC recomenda parar na volta {final['plan_lap']}: "
            f"{final['best_action']} {final['expected_points_' + final['best_action']]:.2f} pts "
            f"vs {final['runner_up']} "
            f"{final['expected_points_' + final['runner_up']]:.2f} "
            f"(Δ {final['diff_points_best_second']:+.2f}, "
            f"IC95 [{final['diff_ci95_low']:+.2f}, {final['diff_ci95_high']:+.2f}])."
        )
    else:
        last = next(
            (row for row in reversed(rows) if row.get("plan_lap") is not None), None
        )
        if last is None:
            print("\nMPC não encontrou ação elegível em nenhuma volta.")
        else:
            print(
                f"\nMPC não fixa pit antecipado: a melhor ação é sempre um pit "
                f"futuro ou indistinguível. Última recomendação: volta "
                f"{last['plan_lap']} ({last['best_action']} vs {last['runner_up']}, "
                f"Δ {last['diff_points_best_second']:+.2f}, "
                f"IC95 [{last['diff_ci95_low']:+.2f}, "
                f"{last['diff_ci95_high']:+.2f}])."
            )
    table.to_csv(OUTPUT_DIR / f"{prefix}.csv", index=False)
    print(f"Arquivo gerado em outputs/: {prefix}.csv")


if __name__ == "__main__":
    main()
