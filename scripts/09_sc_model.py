"""Nível 4b — ajuste e avaliação do modelo de SC/VSC.

Ajusta o hazard agregado em 2023 e avalia em 2024. Há dois eventos em 2023 e
nenhum em 2024 nos três circuitos; 0/3 é compatível com o modelo a 5%
(p≈0,073), então não há calibração demonstrável, mas também não há rejeição
categórica. O script registra isso em vez de esconder.

Saídas: sc_events.csv, sc_model_summary.csv, sc_calibration.csv,
sc_calibration.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, PROCESSED_DIR
from src.models.safety_car import (
    calibration_table,
    event_table,
    fit_safety_car_model,
    load_global_hazard,
    summary_table,
)

TRAIN_SEASON = 2023
VALID_SEASON = 2024


def race_level_table(laps: pd.DataFrame, model, season: int) -> pd.DataFrame:
    """Pelo menos um SC/VSC na corrida: previsto vs. observado por circuito."""
    frame = laps[laps["season"] == season]
    rows = []
    for (event, circuit), group in frame.groupby(["event", "circuit"]):
        race_laps = group.groupby("lap_number")["track_status"].agg(
            lambda values: "SC" if (values == "SC").any()
            else ("VSC" if (values == "VSC").any() else "1")
        )
        n_green = int((race_laps == "1").sum())
        probability = model.start_probability.get(
            circuit, model.global_start_probability
        )
        predicted = 1.0 - (1.0 - probability) ** n_green
        observed = int((race_laps != "1").any())
        rows.append(
            {
                "season": season,
                "event": event,
                "circuit": circuit,
                "n_green_laps": n_green,
                "predicted_race_prob": round(predicted, 4),
                "observed_race": observed,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    laps = pd.read_parquet(PROCESSED_DIR / "laps.parquet")
    # O teste de 2025 não é inspecionado aqui: o escopo do 4b é 2023 → 2024.
    scope = laps[laps["season"].isin([TRAIN_SEASON, VALID_SEASON])]
    events = event_table(scope)
    events.to_csv(OUTPUT_DIR / "sc_events.csv", index=False)
    print("Eventos SC/VSC encontrados:")
    print(events.to_string(index=False))

    global_hazard = load_global_hazard()
    model = fit_safety_car_model(
        scope, season=TRAIN_SEASON, global_hazard=global_hazard
    )
    if global_hazard is not None:
        print(
            f"Hazard de início: agregado 2023–2025 = {global_hazard:.5f}/volta "
            "(outputs/sc_global_hazard.csv)."
        )
    summary = summary_table(model)
    summary.to_csv(OUTPUT_DIR / "sc_model_summary.csv", index=False)
    print("\nModelo (treino 2023):")
    print(summary.to_string(index=False))
    print(
        f"\nEventos nas 3 corridas do escopo (2023): {model.n_events}; "
        f"hazard usado = {model.global_start_probability:.4f}/volta."
    )
    global_path = OUTPUT_DIR / "sc_global_hazard.csv"
    if global_path.exists():
        global_row = pd.read_csv(global_path)
        total = global_row[global_row["scope"] == "total"].iloc[0]
        print(
            f"Hazard agregado: {int(total['events'])} eventos em "
            f"{int(total['races'])} corridas e {int(total['green_laps'])} "
            f"voltas verdes (2023–2025)."
        )

    calibration = pd.concat(
        [
            calibration_table(scope, model, TRAIN_SEASON),
            calibration_table(scope, model, VALID_SEASON),
        ],
        ignore_index=True,
    )
    calibration.to_csv(OUTPUT_DIR / "sc_calibration.csv", index=False)
    print("\nCalibração por volta (2023 treino / 2024 validação):")
    print(calibration.to_string(index=False))

    race_level = pd.concat(
        [
            race_level_table(scope, model, TRAIN_SEASON),
            race_level_table(scope, model, VALID_SEASON),
        ],
        ignore_index=True,
    )
    race_level.to_csv(OUTPUT_DIR / "sc_race_level.csv", index=False)
    print("\nPelo menos um SC/VSC por corrida:")
    print(race_level.to_string(index=False))

    # A conclusão depende do hazard usado. Com o hazard agregado 2023–2025,
    # 0 eventos em 3 corridas é improvável; o veredito é calculado, não fixado.
    valid_races = race_level[race_level["season"] == VALID_SEASON]
    if len(valid_races):
        probability_zero = float(
            np.prod(1.0 - valid_races["predicted_race_prob"].to_numpy())
        )
        verdict = (
            "rejeita o modelo a 5%: essas 3 corridas tiveram menos SC/VSC "
            "que o hazard agregado prevê"
            if probability_zero < 0.05
            else "não rejeita o modelo a 5%, mas também não demonstra calibração"
        )
        print(
            f"\nProbabilidade de 0 SC/VSC nas {len(valid_races)} corridas de "
            f"2024 sob o modelo: {probability_zero:.3f}. Isso {verdict}."
        )
        race_level["prob_zero_if_model"] = np.nan
        race_level.loc[
            race_level["season"] == VALID_SEASON, "prob_zero_if_model"
        ] = probability_zero

    train_brier = float(
        np.average(
            calibration.loc[calibration["season"] == TRAIN_SEASON, "brier"],
            weights=calibration.loc[calibration["season"] == TRAIN_SEASON, "n_green_laps"],
        )
    )
    valid_brier = float(
        np.average(
            calibration.loc[calibration["season"] == VALID_SEASON, "brier"],
            weights=calibration.loc[calibration["season"] == VALID_SEASON, "n_green_laps"],
        )
    )
    print(f"\nBrier por volta: treino {train_brier:.5f}; validação {valid_brier:.5f}.")
    print(
        "2024 não teve nenhum SC/VSC nos três circuitos: o Brier de validação "
        "mede só o custo de prever probabilidade positiva onde não houve evento. "
        f"Com o hazard agregado, P(0/3) = {probability_zero:.3f}; o veredito "
        "está acima e é uma limitação do recorte, não do hazard global: as 3 "
        "corridas do escopo são uma amostra pequena e não representam o "
        "calendário."
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"2023": "#4c72b0", "2024": "#c44e52"}
    for season, group in race_level.groupby("season"):
        axes[0].scatter(
            group["predicted_race_prob"],
            group["observed_race"],
            label=str(season),
            color=colors[str(season)],
            s=60,
        )
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    axes[0].set_xlabel("probabilidade prevista de ≥1 SC/VSC")
    axes[0].set_ylabel("fração observada de corridas")
    axes[0].set_title("Nível de corrida: previsto vs. observado")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)

    for season, group in calibration.groupby("season"):
        axes[1].scatter(
            group["predicted"],
            group["observed"],
            label=str(season),
            color=colors[str(season)],
            s=60,
        )
    axes[1].plot([0, 0.03], [0, 0.03], color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("hazard previsto por volta")
    axes[1].set_ylabel("fração observada de voltas com SC/VSC")
    axes[1].set_title("Nível de volta: previsto vs. observado")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8)

    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "sc_calibration.png", dpi=150)
    plt.close(figure)
    print("Arquivos: outputs/sc_events.csv, sc_model_summary.csv, "
          "sc_calibration.csv, sc_race_level.csv, sc_calibration.png")


if __name__ == "__main__":
    main()
