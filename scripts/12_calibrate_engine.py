"""Estrutura de ruído e incerteza de nível do motor — fora da amostra.

A recalibração de quantis foi **removida**: em 2025 ela piorava RPS e log score
e em 2026 reduzia a cobertura, então não há motivo para aplicá-la (o resultado
negativo fica documentado em NOTAS_RELATORIO.md). O que este script estima é o
que o motor precisa e o que a revisão apontou:

1. `outputs/engine_noise.csv` — frações de variância do choque comum por volta
   e do AR(1), com φ identificado por ACF nos lags 1–3 (`ρ_k = s·φ^k`), de modo
   que o ruído idiossincrático não fica zero por construção. Também guarda o
   desvio do resíduo relativo (`relative_sd_s`).
2. `level_sd_s` — desvio do erro de nível (mediana até o corte vs. mediana da
   corrida inteira), para o motor sortear a incerteza que sobra do nível.

Tudo é estimado em **leave-one-race-out** sobre 2023–2025: cada corrida é
prevista por um modelo treinado nas outras oito, com a curva refeita no treino
do fold. Nada de resíduo in-sample do modelo final.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.data.preprocess import add_car_level, add_degradation_curve, prepare_laps
from src.models.degradation import curve_values, fit_stint_curves
from src.models.lap_time import MODEL_TARGET, QuantileLapTimeModel
from src.simulation.noise import fit_noise_model, save_noise_model, sum_variance_check

SEASONS = (2023, 2024, 2025)
CUT_FRACTIONS = (0.3, 0.5, 0.7)


def main() -> None:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    prepared = prepare_laps(laps)
    prepared = prepared[prepared["season"].isin(SEASONS)].copy()
    races = (
        prepared[["season", "event", "circuit"]]
        .drop_duplicates()
        .sort_values(["season", "event"])
        .reset_index(drop=True)
    )
    grid = pd.read_csv(OUTPUT_DIR / "level1b_grid.csv").iloc[0]
    params = {
        "max_depth": int(grid["max_depth"]),
        "learning_rate": float(grid["learning_rate"]),
        "n_estimators": int(grid["n_estimators"]),
    }
    print(f"{len(races)} corridas em {SEASONS}; previsões fora da amostra.", flush=True)

    predictions = []
    level_errors = []
    level_counts: list[int] = []
    for fold in races.itertuples():
        held_mask = (prepared["season"] == fold.season) & (
            prepared["event"] == fold.event
        )
        train = prepared[~held_mask & ~prepared["is_level_lap"]]
        curves = fit_stint_curves(train)
        curved = add_degradation_curve(add_car_level(prepared, curves=curves), curves)
        train_rows = curved[
            ~held_mask
            & curved[MODEL_TARGET].notna()
            & ~curved["is_level_lap"]
        ]
        model = QuantileLapTimeModel(params=params, target=MODEL_TARGET).fit(train_rows)
        held = curved[held_mask & curved[MODEL_TARGET].notna()]
        median = model.quantiles.index(0.50)
        predicted = pd.DataFrame(
            {
                "season": held["season"].to_numpy(),
                "event": held["event"].to_numpy(),
                "driver": held["driver"].to_numpy(),
                "lap_number": held["lap_number"].to_numpy(),
                "tyre_life": held["tyre_life"].to_numpy(),
                "stint": held["stint"].to_numpy(),
                "lap_time_corrected_s": held["lap_time_corrected_s"].to_numpy(),
                "xgb_q50": model.predict(held)[:, median],
            }
        )
        predictions.append(predicted)

        # Erro de nível no alvo certo (R2): média do resíduo realizado nas
        # voltas restantes menos o ritmo previsto no corte (recent_pace - curva).
        race = prepared[held_mask]
        total = int(race["laps_total"].iloc[0])
        for fraction in CUT_FRACTIONS:
            cut = max(2, min(total - 2, int(round(fraction * total))))
            at_cut = add_car_level(race, max_lap=cut, curves=curves)
            cut_n = at_cut.groupby("driver")["level_laps_n"].first()
            past = race[
                (race["lap_number"] <= cut)
                & race["lap_time_corrected_s"].notna()
                & race["tyre_life"].notna()
            ].sort_values("lap_number")
            rem = race[
                (race["lap_number"] > cut)
                & race["lap_time_corrected_s"].notna()
                & race["tyre_life"].notna()
            ].copy()
            if rem.empty:
                continue
            rem["resid"] = rem["lap_time_corrected_s"] - np.array(
                [
                    curve_values(curves, r.circuit, r.compound, [r.tyre_life])[0]
                    for r in rem.itertuples()
                ]
            )
            rem_mean = rem.groupby("driver")["resid"].mean()
            for driver, grp in past.groupby("driver"):
                if driver not in rem_mean.index:
                    continue
                recent_pace = float(grp.tail(3)["lap_time_corrected_s"].median())
                last_row = grp.iloc[-1]
                c_rec = float(
                    curve_values(
                        curves, last_row["circuit"], last_row["compound"], [float(last_row["tyre_life"])]
                    )[0]
                )
                pred_level = recent_pace - c_rec
                level_errors.append(float(rem_mean[driver] - pred_level))
                level_counts.append(max(int(cut_n.get(driver, 1) or 1), 1))
        print(f"  fold {fold.season} {fold.circuit:12s} ok", flush=True)

    crossfit = pd.concat(predictions, ignore_index=True)
    crossfit.to_parquet(OUTPUT_DIR / "noise_crossfit.parquet", index=False)
    noise = fit_noise_model(crossfit)
    # O erro de nível medido inclui a variância de amostragem da mediana até o
    # corte. Guardamos só a parte **persistente**: somar
    # relative_sd²/n de novo no motor contaria a amostragem duas vezes.
    level_total_sd = float(np.std(level_errors, ddof=1))
    sampling_variance = float(
        np.mean((noise.relative_sd_s / np.sqrt(np.asarray(level_counts))) ** 2)
    )
    level_sd = float(
        np.sqrt(max(0.0, level_total_sd**2 - sampling_variance))
    )
    noise = replace(noise, level_sd_s=round(level_sd, 4))
    save_noise_model(noise, OUTPUT_DIR / "engine_noise.csv")

    from src.simulation.artifacts import fit_traffic_model, save_traffic_model

    traffic = fit_traffic_model(laps, train_seasons=(2023,))
    save_traffic_model(traffic, OUTPUT_DIR / "engine_traffic.csv")
    print(
        f"\nTráfego/ar sujo (treino 2023, janela < {traffic.threshold_s:.1f} s): "
        f"penalidade={traffic.dirty_air_penalty_s:.4f} s "
        f"(n_dirty={traffic.n_dirty}, n_clear={traffic.n_clear}), "
        f"margem_ultrapassagem={traffic.overtake_margin_s:.2f} s"
    )
    print("Arquivo: outputs/engine_traffic.csv")

    print("\nEstrutura de ruído (resíduos fora da amostra, LORO 2023–2025):")
    for key, value in noise.summary().items():
        print(f"  {key:14s} {value:.4f}")
    print("\nChecagem da variância da soma de n voltas (R1):")
    print(sum_variance_check(crossfit, noise).to_string(index=False))
    print(
        "\nA componente comum desloca o tempo absoluto e é quase neutra para o "
        "ranking; o AR(1) e o erro de nível (sorteado por rollout) afetam a "
        "ordem. Incerteza de nível: "
        f"sqrt(({noise.relative_sd_s:.3f})²/n_i + ({noise.level_sd_s:.3f})²), "
        f"com n_i = level_laps_n do piloto (total medido {level_total_sd:.3f}, "
        f"amostragem média {np.sqrt(sampling_variance):.3f})."
    )
    print("\nArquivo: outputs/engine_noise.csv")


if __name__ == "__main__":
    main()
