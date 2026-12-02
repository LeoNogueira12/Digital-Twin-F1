"""Nível 4/4b — comparação de estratégias e contrafactuais.

Sem `--sc`, é o Nível 4 (pista seca, sem SC). Com `--sc`, o mesmo desenho roda
com eventos SC/VSC amostrados do modelo do Nível 4b, usando o mesmo plano de
eventos entre estratégias (common random numbers).

Roda estratégias fixas para um piloto-alvo, mantendo os rivais no plano
observado. Todas as estratégias usam a mesma fonte de números aleatórios
(*common random numbers*), então as diferenças são pareadas.

Estratégias avaliadas:
- replay do plano observado;
- continuar sem parar;
- parar em voltas fixas (21, 25, 30, 35, 40) com HARD ou SOFT.

Contrafactuais: para VER e PER, deslocar o próximo pit observado em −2 e +2
voltas, mantendo o composto.

Métricas: média/desvio de posição, P(vitória), P(pódio), P(pontos), CVaR 10%,
P(abandono) e tempo restante. Cada diferença contra o replay vem com IC 95%
por bootstrap pareado.

O teste de 2025 não é usado; 2024 é validação.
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
from src.simulation.state import build_state
from src.simulation.strategies import (
    Strategy,
    apply_strategy,
    fixed_strategies,
    shift_strategy,
)
from src.simulation.scoring import (
    bootstrap_mean_ci,
    bootstrap_two_sided_pvalue,
    expected_points,
    holm_bonferroni,
    infer_with_min_effect,
)
from src.simulation.support import (
    final_tyre_life,
    fit_tyre_support,
    support_for_strategy,
)

SEASON, EVENT, CUT_LAP = 2024, "Sakhir Grand Prix", 20
GRID_ROLLOUTS = 1_000
CF_ROLLOUTS = 2_000
SEED = 11
TARGET = "VER"
# Efeito mínimo a priori (E4): diferenças menores que 0,1 posição não são
# tratadas como relevantes, mesmo com IC excluindo zero.
MIN_EFFECT_POSITION = 0.10
DEFAULT_CF_DRIVERS = ("ZHO", "GAS", "OCO", "HUL")


def load_models():
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared, curves = prepare_laps_with_degradation(laps)
    train = prepared[
        (prepared["split"] == "train") & prepared[MODEL_TARGET].notna() & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv")
    best = grid.iloc[0]
    params = {
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "n_estimators": int(best["n_estimators"]),
    }
    lap_model = QuantileLapTimeModel(params=params, target=MODEL_TARGET).fit(train)
    loss_train = extract_pit_losses(laps[laps["season"] == 2023])
    pit_fits, _ = fit_loss_by_circuit(loss_train)
    failure_model = fit_failure_model(race_results(2023))
    return laps, lap_model, pit_fits, failure_model, curves


def evaluate(output, target_index: int, state) -> dict:
    positions = output.final_position[:, target_index]
    retired = output.retired_lap[:, target_index] >= 0
    finished = ~retired
    remaining = (
        output.cumulative_time_s[:, target_index] - state.drivers[target_index].cum_time_s
    )
    worst_count = max(1, int(np.ceil(0.10 * len(positions))))
    return {
        "mean_position": float(positions.mean()),
        "sd_position": float(positions.std()),
        "p_win": float(np.mean(positions == 1)),
        "p_podium": float(np.mean(positions <= 3)),
        "p_points": float(np.mean(positions <= 10)),
        "cvar10": float(np.sort(positions)[-worst_count:].mean()),
        "p_dnf": float(np.mean(retired)),
        "expected_points": expected_points(positions, retired),
        "mean_remaining_s": float(remaining[finished].mean()),
        "positions": positions,
    }


def paired_difference(candidate: np.ndarray, baseline: np.ndarray, seed: int = 1):
    diff = candidate - baseline
    mean, low, high = bootstrap_mean_ci(diff, seed=seed)
    pvalue = bootstrap_two_sided_pvalue(diff, seed=seed + 17)
    return mean, low, high, pvalue, diff


def run_group(
    strategies, state, lap_model, pit_fits, failure_model, rollouts, source,
    sc_plan=None, artifacts=None, deg_curves=None, policy=None,
):
    policy = ReplayPolicy() if policy is None else policy
    results = {}
    for strategy in strategies:
        strategy_state = apply_strategy(state, strategy)
        output = simulate_race(
            strategy_state, lap_model, pit_fits, failure_model, policy,
            n_rollouts=rollouts, source=source, sc_plan=sc_plan,
            calibrator=artifacts.calibrator if artifacts else None,
            failure_lap_fractions=(
                artifacts.failure_lap_fractions if artifacts else None
            ),
            deg_curves=deg_curves,
            traffic=artifacts.traffic if artifacts else None,
        )
        results[strategy.name] = (strategy, output)
    return results


def reference_in_support(results) -> str:
    """Referência dentro do suporte: stint mais longo que ainda cabe no limite.

    O replay observado de um piloto de meio de pelotão pode ter idade final
    acima do máximo visto no treino (ex.: HARD de 29 voltas contra limite 28);
    usá-lo como baseline compara contra uma ação fora do suporte. A referência
    é a estratégia de pit fixo suportada com maior idade final — escolhida por
    regra, não pelo resultado.
    """
    candidates = [
        (strategy, name)
        for name, (strategy, _) in results.items()
        if strategy.in_support
        and strategy.compound is not None
        and strategy.final_tyre_life is not None
    ]
    if not candidates:
        return next(name for name in results if name.startswith("observado"))
    strategy, name = max(candidates, key=lambda item: item[0].final_tyre_life)
    return name


def compare_table(
    results,
    state,
    target: str,
    *,
    min_effect: float = MIN_EFFECT_POSITION,
) -> tuple[pd.DataFrame, dict]:
    target_index = results[next(iter(results))][1].drivers.index(target)
    baseline_name = reference_in_support(results)
    baseline = results[baseline_name][1].final_position[:, target_index]
    rows = []
    metrics = {}
    raw_pvalues: list[float] = []
    raw_diffs: list[np.ndarray] = []
    for name, (strategy, output) in results.items():
        metric = evaluate(output, target_index, state)
        metrics[name] = metric
        diff, low, high, pvalue, diff_arr = paired_difference(
            metric["positions"], baseline
        )
        raw_pvalues.append(pvalue)
        raw_diffs.append(diff_arr)
        rows.append(
            {
                "strategy": name,
                "compound": strategy.compound,
                "pit_lap": strategy.pit_lap,
                "final_tyre_life": strategy.final_tyre_life,
                "support_limit": strategy.support_limit,
                "in_support": strategy.in_support,
                "mean_position": round(metric["mean_position"], 3),
                "sd_position": round(metric["sd_position"], 3),
                "p_win": round(metric["p_win"], 4),
                "p_podium": round(metric["p_podium"], 4),
                "p_points": round(metric["p_points"], 4),
                "expected_points": round(metric["expected_points"], 3),
                "cvar10": round(metric["cvar10"], 3),
                "p_dnf": round(metric["p_dnf"], 4),
                "mean_remaining_s": round(metric["mean_remaining_s"], 2),
                "reference": baseline_name,
                "diff_position_vs_referencia": round(diff, 3),
                "diff_ci95_low": round(low, 3),
                "diff_ci95_high": round(high, 3),
                "pvalue": round(pvalue, 4),
            }
        )
    adjusted = holm_bonferroni(raw_pvalues)
    for index, row in enumerate(rows):
        decision = infer_with_min_effect(
            raw_diffs[index],
            min_effect=min_effect,
            pvalue=raw_pvalues[index],
            p_holm=float(adjusted[index]),
        )
        row["p_holm"] = round(float(adjusted[index]), 4)
        row["min_effect"] = min_effect
        row["meets_min_effect"] = decision["meets_min_effect"]
        row["significant"] = decision["significant"]
    return pd.DataFrame(rows), metrics


def plot_strategies(table: pd.DataFrame, target: str, prefix: str, with_sc: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {"HARD": "#4c72b0", "SOFT": "#c44e52"}
    grid = table[table["strategy"].str.startswith("parar_")].sort_values("pit_lap")

    for compound, group in grid.groupby("compound"):
        color = colors.get(compound, "#888888")
        axes[0].errorbar(
            group["pit_lap"], group["mean_position"],
            yerr=1.96 * group["sd_position"] / np.sqrt(GRID_ROLLOUTS),
            marker="o", color=color, label=compound,
        )
        axes[1].plot(group["pit_lap"], group["p_podium"], marker="o",
                     color=color, label=compound)

    reference = table[table["strategy"] == "continuar"]
    if len(reference):
        axes[0].axhline(reference["mean_position"].iloc[0], color="gray",
                        linestyle="--", linewidth=1, label="continuar")
        axes[1].axhline(reference["p_podium"].iloc[0], color="gray",
                        linestyle="--", linewidth=1, label="continuar")

    observed = table[table["strategy"] == "observado"]
    if len(observed):
        axes[0].scatter(observed["pit_lap"], observed["mean_position"],
                        marker="*", s=140, color="black", zorder=5,
                        label="observado")
        axes[1].scatter(observed["pit_lap"], observed["p_podium"],
                        marker="*", s=140, color="black", zorder=5,
                        label="observado")

    for axis, label in zip(axes, ("posição final média", "P(pódio)")):
        axis.set_xlabel("volta do pit do piloto-alvo")
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    axes[0].invert_yaxis()
    suffix = "com SC/VSC" if with_sc else "sem SC"
    axes[0].set_title(f"Estratégias de {target} ({suffix})")
    axes[1].set_title(f"Risco/benefício — {target} ({suffix})")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{prefix}_strategies.png", dpi=150)
    plt.close(figure)


def plot_counterfactual(table: pd.DataFrame, prefix: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = table["driver"] + " — " + table["strategy"]
    figure, axis = plt.subplots(figsize=(10, 3.8))
    positions = np.arange(len(table))
    axis.barh(positions, table["mean_position"], color="#4c72b0", alpha=0.75)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("posição final média")
    axis.set_title("Contrafactuais — deslocar o pit em 2 voltas")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{prefix}_counterfactual.png", dpi=150)
    plt.close(figure)


def available_drivers(state) -> set[str]:
    return {driver.driver for driver in state.drivers}


def resolve_cf_drivers(state, targets: list[str], explicit: str | None) -> list[str]:
    """Pilotos dos contrafactuais: CLI, senão alvos midfield presentes no estado."""
    present = available_drivers(state)
    if explicit:
        chosen = [name.strip() for name in explicit.split(",") if name.strip()]
    else:
        preferred = [name for name in targets if name in present]
        midfield = [name for name in DEFAULT_CF_DRIVERS if name in present]
        chosen = preferred + [name for name in midfield if name not in preferred]
        if len(chosen) < 2:
            # Fallback: pilotos com plano de pit restante, ordenados por posição.
            ordered = sorted(state.drivers, key=lambda d: d.position)
            chosen = [
                d.driver for d in ordered
                if d.pit_plan and 5 <= d.position <= 15
            ][:4]
    return [name for name in chosen if name in present]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sc", action="store_true", help="incluir SC/VSC (Nível 4b)")
    parser.add_argument(
        "--target", default=TARGET,
        help="piloto-alvo (use um do meio do pelotão, ex. ZHO/P11, para ver "
             "estratégia mexer em pontos)",
    )
    parser.add_argument(
        "--targets", default=None,
        help="lista de pilotos separada por vírgula; sobrepõe --target. Um "
             "resultado de estratégia deve ser reportado para vários pilotos.",
    )
    parser.add_argument("--season", type=int, default=SEASON)
    parser.add_argument("--event", default=EVENT)
    parser.add_argument("--cut-lap", type=int, default=CUT_LAP)
    parser.add_argument(
        "--cf-drivers",
        default=None,
        help="pilotos dos contrafactuais (vírgula). Padrão: alvos + meio de pelotão.",
    )
    parser.add_argument(
        "--min-effect",
        type=float,
        default=MIN_EFFECT_POSITION,
        help="efeito mínimo de posição a priori (E4); padrão 0.1",
    )
    parser.add_argument("--prefix", default=None)
    parser.add_argument(
        "--reactive", action="store_true",
        help="usar ReactiveRivalPolicy (rivais reagem a SC/VSC e undercut)",
    )
    args = parser.parse_args()
    targets = (
        [name.strip() for name in args.targets.split(",") if name.strip()]
        if args.targets
        else [args.target]
    )
    prefix = args.prefix or ("level4b" if args.sc else "level4")
    season, event, cut_lap = args.season, args.event, args.cut_lap

    laps, lap_model, pit_fits, failure_model, curves = load_models()
    artifacts = load_engine_artifacts()
    state = build_state(laps, season, event, cut_lap, curves=curves)
    support = fit_tyre_support(laps, 2023, state.circuit)
    print(
        f"Estado: {event} {season}, volta {cut_lap}, "
        f"alvos {', '.join(targets)}, min_effect={args.min_effect}"
    )
    print("Suporte de pneu (treino 2023, limite = máximo observado):")
    for compound, rule in sorted(support.items()):
        print(
            f"  {compound}: n={rule.n_laps}, max={rule.max_life:.0f}, "
            f"p95={rule.p95_life:.1f}"
        )
    sc_model = (
        fit_safety_car_model(laps, global_hazard=load_global_hazard())
        if args.sc else None
    )
    if sc_model is not None:
        print(f"SC/VSC ativo: hazard global {sc_model.global_start_probability:.4f}/volta")
    else:
        print("SC/VSC desativado.")

    pit_laps = (cut_lap + 1, cut_lap + 5, cut_lap + 10, cut_lap + 15, cut_lap + 20)
    source = make_source(GRID_ROLLOUTS, len(state.drivers), state.laps_total,
                         state.lap, SEED, noise=artifacts.noise,
                         level_laps=level_laps_from_state(state))
    sc_plan = (
        sc_model.sample_plan(GRID_ROLLOUTS, state.laps_total, state.lap,
                             state.circuit, SEED + 100)
        if sc_model is not None else None
    )
    tables = []
    for target in targets:
        if target not in available_drivers(state):
            print(f"\n{target}: ausente no estado; pulando.")
            continue
        grid_strategies = fixed_strategies(
            state, target, pit_laps, ("HARD", "SOFT"), support=support
        )
        print(
            f"\n{target}: {len(grid_strategies)} estratégias × "
            f"{GRID_ROLLOUTS} rollouts..."
        )
        support_limits = {c: float(r.max_life) for c, r in support.items()}
        grid_policy = (
            ReactiveRivalPolicy(target_driver=target, support_limits=support_limits)
            if args.reactive
            else ReplayPolicy()
        )
        results = run_group(
            grid_strategies, state, lap_model, pit_fits, failure_model,
            GRID_ROLLOUTS, source, sc_plan=sc_plan,
            artifacts=artifacts, deg_curves=curves, policy=grid_policy,
        )
        table, metrics = compare_table(
            results, state, target, min_effect=args.min_effect
        )
        table.insert(0, "target", target)
        table.insert(1, "event", event)
        table = table.sort_values(
            ["in_support", "expected_points", "mean_position"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
        print(table.to_string(index=False))
        supported = table[table["in_support"]]
        if len(supported):
            best = supported.iloc[0]
            sig = supported[supported["significant"]]
            print(
                f"\n{target} — melhor dentro do suporte: {best['strategy']} "
                f"(pontos {best['expected_points']:.2f}, posição "
                f"{best['mean_position']:.3f}), referência pareada "
                f"{best['reference']}; significativas (Holm+min_effect): "
                f"{len(sig)}/{len(supported)}."
            )
        else:
            print(f"\n{target}: nenhuma estratégia dentro do suporte.")
        tables.append(table)
    if not tables:
        raise SystemExit("nenhum piloto-alvo disponível no estado")
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(OUTPUT_DIR / f"{prefix}_strategies.csv", index=False)
    plot_strategies(tables[0], tables[0]["target"].iloc[0], prefix, args.sc)

    cf_drivers = resolve_cf_drivers(state, targets, args.cf_drivers)
    print(
        f"\nContrafactuais (pit ±2 voltas; Holm + min_effect={args.min_effect}) "
        f"para {', '.join(cf_drivers)}..."
    )
    cf_source = make_source(CF_ROLLOUTS, len(state.drivers), state.laps_total,
                            state.lap, SEED + 1, noise=artifacts.noise,
                            level_laps=level_laps_from_state(state))
    cf_sc_plan = (
        sc_model.sample_plan(CF_ROLLOUTS, state.laps_total, state.lap,
                             state.circuit, SEED + 101)
        if sc_model is not None else None
    )
    cf_rows = []
    for driver in cf_drivers:
        observed = next(d for d in state.drivers if d.driver == driver)
        if not observed.pit_plan:
            print(f"  {driver}: sem pit restante após o corte; pulando.")
            continue
        last_pit = sorted(observed.pit_plan.items())[-1]
        observed_strategy = Strategy(
            f"observado_{driver}",
            driver,
            dict(observed.pit_plan),
            last_pit[1],
            last_pit[0],
        )
        ok, limit = support_for_strategy(state, observed_strategy, support)
        observed_strategy.in_support = ok
        observed_strategy.support_limit = limit
        observed_strategy.final_tyre_life = final_tyre_life(state, observed_strategy)
        candidates = [
            observed_strategy,
            shift_strategy(state, driver, -2, "2_voltas_antes", support=support),
            shift_strategy(state, driver, +2, "2_voltas_depois", support=support),
        ]
        cf_results = run_group(candidates, state, lap_model, pit_fits,
                               failure_model, CF_ROLLOUTS, cf_source,
                               sc_plan=cf_sc_plan, artifacts=artifacts,
                               deg_curves=curves)
        cf_table, _ = compare_table(
            cf_results, state, driver, min_effect=args.min_effect
        )
        cf_table.insert(0, "driver", driver)
        cf_table.insert(1, "event", event)
        cf_rows.append(cf_table)
    if not cf_rows:
        raise SystemExit("nenhum contrafactual pôde ser avaliado")
    counterfactual = pd.concat(cf_rows, ignore_index=True)
    print(counterfactual.to_string(index=False))
    counterfactual.to_csv(OUTPUT_DIR / f"{prefix}_counterfactual.csv", index=False)
    plot_counterfactual(counterfactual, prefix)

    print(f"\nArquivos gerados em outputs/: {prefix}_strategies.csv, "
          f"{prefix}_counterfactual.csv, {prefix}_strategies.png, "
          f"{prefix}_counterfactual.png")


if __name__ == "__main__":
    main()
