"""Hazard global de SC/VSC com **todas** as corridas de 2023–2025.

O modelo do Nível 4b usava a taxa de início calculada só nas três corridas do
escopo por temporada. Um hazard por circuito não é identificável com uma
corrida por circuito, mas o hazard **agregado** é: basta a exposição em voltas
verdes e o número de eventos. Aqui baixamos (com cache) as mensagens de race
control e as voltas de todas as corridas de 2023–2025 e estimamos essa taxa.

Saídas:
- `outputs/sc_global_races.csv` — uma linha por corrida (eventos, voltas
  verdes, duração dos eventos);
- `outputs/sc_global_hazard.csv` — taxa agregada por temporada e total, que
  `fit_safety_car_model` usa quando o arquivo existe.

O hazard não depende do recorte de três circuitos; duração e tempo extra
continuam vindo dos dados de volta dos três circuitos (ver `safety_car.py`).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.data.openf1 import get, track_status_by_lap
from src.models.safety_car import _event_runs

SEASONS = (2023, 2024, 2025)


def race_rows(season: int) -> list[dict]:
    sessions = get("sessions", year=season)
    if sessions.empty:
        return []
    races = sessions[sessions["session_name"] == "Race"].sort_values("date_start")
    rows = []
    for race in races.itertuples():
        key = int(race.session_key)
        try:
            messages = get("race_control", session_key=key)
            laps = get("laps", session_key=key)
        except Exception as exc:  # corrida ausente/bloqueada: registra e segue
            print(f"[skip] {season} {race.circuit_short_name}: {exc}", flush=True)
            continue
        if messages.empty or laps.empty or "lap_number" not in laps:
            print(f"[skip] {season} {race.circuit_short_name}: sem dados", flush=True)
            continue
        total = int(laps["lap_number"].max())
        status = track_status_by_lap(messages, total)
        events = _event_runs(status)
        green = int((status == "1").sum())
        rows.append(
            {
                "season": season,
                "circuit": race.circuit_short_name,
                "session_key": key,
                "laps_total": total,
                "green_laps": green,
                "n_events": len(events),
                "event_laps": sum(end - start + 1 for start, end, _ in events),
                "durations": ",".join(str(end - start + 1) for start, end, _ in events),
            }
        )
        print(
            f"  {season} {race.circuit_short_name:18s} "
            f"verdes={green:3d} eventos={len(events)}",
            flush=True,
        )
    return rows


def main() -> None:
    rows: list[dict] = []
    for season in SEASONS:
        print(f"Temporada {season}:", flush=True)
        rows.extend(race_rows(season))
    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("nenhuma corrida carregada")

    summary = []
    for season, group in table.groupby("season"):
        events = int(group["n_events"].sum())
        green = int(group["green_laps"].sum())
        summary.append(
            {
                "scope": str(season),
                "races": int(len(group)),
                "events": events,
                "green_laps": green,
                "hazard_per_lap": round((events + 0.5) / (green + 1.0), 6),
            }
        )
    events = int(table["n_events"].sum())
    green = int(table["green_laps"].sum())
    summary.append(
        {
            "scope": "total",
            "races": int(len(table)),
            "events": events,
            "green_laps": green,
            "hazard_per_lap": round((events + 0.5) / (green + 1.0), 6),
        }
    )
    summary = pd.DataFrame(summary)

    table.to_csv(OUTPUT_DIR / "sc_global_races.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "sc_global_hazard.csv", index=False)
    print("\nHazard agregado (2023–2025):")
    print(summary.to_string(index=False))
    print(
        "\nArquivos: outputs/sc_global_races.csv, outputs/sc_global_hazard.csv"
    )


if __name__ == "__main__":
    main()
