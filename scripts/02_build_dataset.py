"""Fase 2 — Baixar e consolidar as voltas das temporadas do escopo.

Gera `data/processed/laps.parquet` com o schema único do projeto, cobrindo
treino (2023), validação (2024), teste (2025) e estresse (2026) nos circuitos
de `config.CIRCUITS`. O cache do OpenF1 evita rebaixar tudo a cada execução.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import CIRCUITS, PROCESSED_DIR, SPLITS
from src.data.preprocess import build_dataset

OUTPUT = PROCESSED_DIR / "laps.parquet"


def main() -> None:
    seasons = tuple(sorted({year for years in SPLITS.values() for year in years}))
    print(f"Temporadas: {seasons}")
    print(f"Circuitos:  {', '.join(CIRCUITS)}")

    dataset = build_dataset(seasons, CIRCUITS, save_to=OUTPUT)

    print(f"\nSalvo em {OUTPUT.relative_to(OUTPUT.parents[2])}: {len(dataset)} voltas")
    print("\nVoltas por temporada/circuito:")
    print(dataset.groupby(["season", "circuit"], observed=True)
          .size().unstack(fill_value=0).to_string())

    print("\nCobertura de compostos:")
    print(dataset["compound"].value_counts(dropna=False).to_string())

    print("\nVoltas com composto/idade ausentes (serão descartadas ao ajustar):")
    missing = dataset[["compound", "tyre_life"]].isna().any(axis=1)
    print(int(missing.sum()))


if __name__ == "__main__":
    main()
