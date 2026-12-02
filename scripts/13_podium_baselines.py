"""Baselines de pódio: persistência e classificador, com Brier (2023 -> 2024).

Pergunta: a P(pódio) que o motor reporta é melhor que o que se obtém sem
simulação? Dois baselines, ajustados em 2023 e avaliados em 2024:

- **persistência**: frequência histórica de pódio dada a posição atual;
- **classificador**: regressão logística sobre posição, gap ao líder, idade do
  composto, composto, stint e fração de corrida restante — só o que está em S_t.

Também reportamos a taxa-base constante (prevalência), que é o piso: um modelo
que não bata nela não agrega informação. O Brier é a métrica principal.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.jolpica import race_results
from src.data.preprocess import prepare_laps_with_degradation
from src.evaluation.podium import (
    PodiumPersistence,
    brier_score,
    build_podium_table,
    calibration_bins,
    classifier_features,
    cluster_bootstrap_brier,
    gbdt_features,
    log_loss,
    reliability_diagram_ci,
)
from src.models.failures import fit_failure_model
from src.models.lap_time import MODEL_TARGET, QuantileLapTimeModel
from src.models.pitloss import extract_pit_losses, fit_loss_by_circuit
from src.simulation.artifacts import load_engine_artifacts
from src.simulation.engine import level_laps_from_state, make_source, simulate_race
from src.simulation.policy import ReplayPolicy, fit_age_policy
from src.simulation.state import build_state

TRAIN_SEASON = 2023
VALID_SEASON = 2024
ROLLOUTS = 400
SEED = 41


def main() -> None:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    train = build_podium_table(laps, TRAIN_SEASON)
    valid = build_podium_table(laps, VALID_SEASON)
    if train.empty or valid.empty:
        raise RuntimeError("tabela de pódio vazia; verifique o dataset")
    print(
        f"Treino: {len(train)} estados de {train['event'].nunique()} corridas "
        f"({TRAIN_SEASON}); validação: {len(valid)} estados de "
        f"{valid['event'].nunique()} corridas ({VALID_SEASON})."
    )
    print(
        f"Prevalência de pódio: treino {train['podium'].mean():.3f}, "
        f"validação {valid['podium'].mean():.3f}."
    )

    observed = valid["podium"].to_numpy()
    rows = []

    def add_model(name: str, probability: np.ndarray, mask: np.ndarray | None = None) -> None:
        keep = np.ones(len(valid), dtype=bool) if mask is None else mask
        table_keep = valid.loc[keep].reset_index(drop=True)
        y_keep = observed[keep]
        p_keep = np.asarray(probability, dtype=float)[keep]
        brier, low, high = cluster_bootstrap_brier(
            table_keep, p_keep, y_keep, cluster_cols=("event", "cut_lap")
        )
        rows.append(
            {
                "model": name,
                "brier": brier_score(p_keep, y_keep),
                "brier_ci95_low": low,
                "brier_ci95_high": high,
                "log_loss": log_loss(p_keep, y_keep),
                "probabilities": p_keep,
                "observed": y_keep,
                "table": table_keep,
            }
        )

    base_rate = float(train["podium"].mean())
    add_model("taxa_base_constante", np.full(len(valid), base_rate))

    persistence = PodiumPersistence().fit(train)
    add_model("persistencia_posicao", persistence.predict_proba(valid))

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=0),
    )
    model.fit(classifier_features(train), train["podium"].to_numpy())
    add_model(
        "classificador_logistico",
        model.predict_proba(classifier_features(valid))[:, 1],
    )

    # V5: baseline mais forte (GBDT com gap, idade e equipe).
    train_x = gbdt_features(train)
    valid_x = gbdt_features(valid)
    for col in set(train_x.columns) | set(valid_x.columns):
        if col not in train_x.columns:
            train_x[col] = 0.0
        if col not in valid_x.columns:
            valid_x[col] = 0.0
    train_x = train_x[sorted(train_x.columns)]
    valid_x = valid_x[sorted(valid_x.columns)]
    gbdt = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, random_state=0
    )
    gbdt.fit(train_x, train["podium"].to_numpy())
    add_model("gbdt_gap_tyre_team", gbdt.predict_proba(valid_x)[:, 1])

    # A pergunta que faltava: a P(pódio) do simulador bate os baselines? Rodamos
    # o motor nos mesmos estados da tabela (mesmas corridas e voltas de corte).
    prepared, curves = prepare_laps_with_degradation(laps)
    train_laps = prepared[
        (prepared["split"] == "train")
        & prepared[MODEL_TARGET].notna()
        & ~prepared["is_level_lap"]
    ]
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv").iloc[0]
    lap_model = QuantileLapTimeModel(
        params={
            "max_depth": int(grid["max_depth"]),
            "learning_rate": float(grid["learning_rate"]),
            "n_estimators": int(grid["n_estimators"]),
        },
        target=MODEL_TARGET,
    ).fit(train_laps)
    pit_fits, _ = fit_loss_by_circuit(
        extract_pit_losses(laps[laps["season"] == TRAIN_SEASON])
    )
    failure_model = fit_failure_model(race_results(TRAIN_SEASON))
    artifacts = load_engine_artifacts()

    for policy_name in ("replay", "idade"):
        simulated = np.full(len(valid), np.nan)
        for (event, cut), group in valid.groupby(["event", "cut_lap"]):
            state = build_state(
                laps, VALID_SEASON, str(event), int(cut), curves=curves
            )
            if any(
                (str(state.circuit), str(d.compound)) not in curves
                or any((str(state.circuit), str(c)) not in curves for c in d.pit_plan.values())
                for d in state.drivers
            ):
                continue
            policy = (
                ReplayPolicy()
                if policy_name == "replay"
                else fit_age_policy(laps, (TRAIN_SEASON,), str(state.circuit))
            )
            source = make_source(
                ROLLOUTS, len(state.drivers), state.laps_total, state.lap,
                SEED + int(cut), noise=artifacts.noise,
                level_laps=level_laps_from_state(state),
            )
            output = simulate_race(
                state, lap_model, pit_fits, failure_model, policy,
                n_rollouts=ROLLOUTS, source=source,
                failure_lap_fractions=artifacts.failure_lap_fractions,
                deg_curves=curves,
            )
            probability = {
                driver: float(np.mean(output.final_position[:, index] <= 3))
                for index, driver in enumerate(output.drivers)
            }
            for row_index in group.index:
                simulated[valid.index.get_loc(row_index)] = probability.get(
                    valid.loc[row_index, "driver"], np.nan
                )
        keep = np.isfinite(simulated)
        add_model(f"simulador_{policy_name}", simulated, mask=keep)
        print(
            f"Simulador ({policy_name}) avaliado em {int(keep.sum())} estados: "
            f"Brier {rows[-1]['brier']:.4f}."
        )

    table = pd.DataFrame(
        [
            {
                "model": row["model"],
                "brier": round(float(row["brier"]), 4),
                "brier_ci95_low": round(float(row["brier_ci95_low"]), 4),
                "brier_ci95_high": round(float(row["brier_ci95_high"]), 4),
                "log_loss": round(float(row["log_loss"]), 4),
            }
            for row in rows
        ]
    )
    enriched = rows
    print("\nBaselines de pódio (validação 2024, IC bootstrap por corrida×corte):")
    print(table.to_string(index=False))

    best = table.sort_values("brier").iloc[0]
    print(
        f"\nMenor Brier: {best['model']} ({best['brier']:.4f}, "
        f"IC [{best['brier_ci95_low']}, {best['brier_ci95_high']}]). "
        f"A taxa-base constante tem Brier {table.loc[0, 'brier']:.4f}."
    )

    bins = pd.concat(
        [
            calibration_bins(
                row["probabilities"], row["observed"]
            ).assign(model=row["model"])
            for row in enriched
        ],
        ignore_index=True,
    )
    # Diagrama de confiabilidade com IC (V7) para o melhor modelo e o GBDT.
    reliability_rows = []
    for row in enriched:
        if row["model"] not in {
            "gbdt_gap_tyre_team",
            "classificador_logistico",
            "simulador_replay",
            "persistencia_posicao",
        }:
            continue
        table_keep = row["table"]
        clusters = (
            table_keep["event"].astype(str) + "|" + table_keep["cut_lap"].astype(str)
        ).to_numpy()
        reliability_rows.append(
            reliability_diagram_ci(
                row["probabilities"],
                row["observed"],
                clusters=clusters,
            ).assign(model=row["model"])
        )
    reliability = (
        pd.concat(reliability_rows, ignore_index=True) if reliability_rows else pd.DataFrame()
    )
    bins.round(4).to_csv(OUTPUT_DIR / "podium_calibration.csv", index=False)
    reliability.round(4).to_csv(OUTPUT_DIR / "podium_reliability.csv", index=False)
    table.to_csv(OUTPUT_DIR / "podium_baselines.csv", index=False)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14.5, 3.9))
    axes[0].bar(table["model"], table["brier"], color="#4c72b0", yerr=[
        table["brier"] - table["brier_ci95_low"],
        table["brier_ci95_high"] - table["brier"],
    ], capsize=3)
    axes[0].set_ylabel("Brier (menor é melhor)")
    axes[0].set_title("Baselines de pódio — validação 2024")
    axes[0].tick_params(axis="x", labelsize=6, rotation=12)
    axes[0].grid(axis="y", alpha=0.2)

    for name, group in bins.groupby("model"):
        axes[1].plot(
            group["predicted"], group["observed"], marker="o", label=name
        )
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("probabilidade prevista de pódio")
    axes[1].set_ylabel("frequência observada")
    axes[1].set_title("Calibração dos baselines")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=7)

    if not reliability.empty:
        for name, group in reliability.groupby("model"):
            axes[2].errorbar(
                group["predicted"],
                group["observed"],
                yerr=[
                    group["observed"] - group["observed_ci_low"],
                    group["observed_ci_high"] - group["observed"],
                ],
                marker="o",
                capsize=3,
                label=name,
            )
        axes[2].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        axes[2].set_xlabel("probabilidade prevista")
        axes[2].set_ylabel("frequência observada")
        axes[2].set_title("Confiabilidade com IC (cluster)")
        axes[2].grid(alpha=0.2)
        axes[2].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "podium_baselines.png", dpi=150)
    plt.close(figure)
    print(
        "\nArquivos: outputs/podium_baselines.csv, podium_calibration.csv, "
        "podium_reliability.csv, podium_baselines.png"
    )


if __name__ == "__main__":
    main()
