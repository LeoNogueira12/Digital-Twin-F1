"""Fase 1 — Validar acesso aos dados antes de confiar no plano.

Critério de pronto (README): saber quais colunas existem, onde há `NaN`, como
pit stop, composto e idade do pneu aparecem nos dados, e qual a cobertura das
temporadas que a divisão treino/validação/teste exige.

Uso: python scripts/01_validate_data.py [temporada] [circuito]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import CIRCUITS, SPLITS
from src.data.openf1 import build_race_laps, get
from src.data.preprocess import clean_laps

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)


def report_coverage() -> None:
    print("=" * 78)
    print("Cobertura por temporada (sessões de corrida no OpenF1)")
    print("=" * 78)
    for season in sorted({s for years in SPLITS.values() for s in years} | {2026}):
        sessions = get("sessions", year=season)
        races = sessions[sessions["session_name"] == "Race"] if not sessions.empty else sessions
        circuits = ", ".join(sorted(races["circuit_short_name"].unique())) if not races.empty else "—"
        print(f"  {season}: {len(races):2d} corridas | {circuits or 'sem dados'}")


def main(season: int = 2023, circuit: str = "Sakhir") -> None:
    report_coverage()

    laps = build_race_laps(season, circuit)
    clean = clean_laps(laps)

    print("\n" + "=" * 78)
    print(f"Corrida: {laps['event'].iloc[0]} {season} | {laps['session_key'].iloc[0]}")
    print(f"Pilotos: {laps['driver'].nunique()} | voltas: {len(laps)} | "
          f"distância: {laps['laps_total'].iloc[0]}")
    print("=" * 78)

    print(f"\nColunas ({len(laps)}) e valores ausentes:")
    for column in laps.columns:
        print(f"  {column:16s} {str(laps[column].dtype):10s} "
              f"NaN={int(laps[column].isna().sum()):4d}")

    print("\nCompostos:")
    print(laps["compound"].value_counts(dropna=False).to_string())

    print("\nStatus de pista por volta-piloto (1 = verde):")
    print(laps["track_status"].value_counts(dropna=False).to_string())

    print("\nPrimeiras voltas com pit (entrada/saída):")
    pits = laps[laps["pit_in"].fillna(False) | laps["pit_out"].fillna(False)]
    print(pits[["driver", "lap_number", "compound", "tyre_life",
                "pit_in", "pit_out", "lap_time_s"]].head(8).to_string(index=False))

    print("\nIdade do pneu (tyre_life):")
    print(laps["tyre_life"].describe().to_string())

    print("\n" + "=" * 78)
    print(f"Voltas representativas após o filtro: {len(clean)}/{len(laps)} "
          f"({len(clean) / len(laps):.1%})")
    print("\nAmostra do schema normalizado:")
    print(clean.head(5).to_string(index=False))

    print("\nChecagem rápida de sanidade:")
    print(f"  tempo de volta [s]: min={clean['lap_time_s'].min():.2f} "
          f"mediana={clean['lap_time_s'].median():.2f} max={clean['lap_time_s'].max():.2f}")
    print(f"  pilotos na amostra limpa: {clean['driver'].nunique()}")
    print(f"  circuitos previstos no escopo: {', '.join(CIRCUITS)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 2023, args[1] if len(args) > 1 else "Sakhir")
