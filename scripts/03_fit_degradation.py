"""Nível 1a — Baseline polinomial de degradação por composto.

Ajusta `tempo_corrigido ~ polinômio(idade do pneu) + offset por piloto` na
temporada de treino (2023) e gera:
- tabela de ajustes (n, RMSE, R², degradação marginal em 10 voltas);
- gráfico dados vs. curva por evento e composto.

O XGBoost probabilístico (Nível 1b) será comparado contra este baseline na
validação (2024), com métrica explícita de erro e calibração.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import OUTPUT_DIR, POLY_DEGREE, PROCESSED_DIR
from src.data.preprocess import prepare_laps
from src.models.degradation import (
    curve_table,
    fit_degradation,
    fit_stint_curves,
    plot_degradation_grid,
    summary_table,
)

INPUT = PROCESSED_DIR / "laps.parquet"


def main(degree: int = POLY_DEGREE) -> None:
    laps = pd.read_parquet(INPUT)
    prepared = prepare_laps(laps)

    train = prepared[prepared["split"] == "train"]
    print(f"Voltas de treino utilizáveis: {len(train)} "
          f"(de {len(prepared[prepared['split'] == 'train'])} brutas)")

    fits = fit_degradation(train, degree=degree)
    if not fits:
        raise SystemExit("nenhum grupo com voltas suficientes para ajustar")

    summary = summary_table(fits)
    print(f"\nAjustes (grau {degree}):")
    print(summary.to_string(index=False))

    summary_path = OUTPUT_DIR / "degradation_summary.csv"
    summary.to_csv(summary_path, index=False)

    plot_path = OUTPUT_DIR / "degradation_fit.png"
    plot_degradation_grid(train, fits, plot_path)

    # Diagnóstico da curva física do motor (grau 1): inclinação dentro do
    # suporte, no limite e logo acima dele. Mostra por que a quadrática foi
    # trocada: ela achatava a inclinação além do máximo observado.
    curves = fit_stint_curves(train)
    curve_diagnostics = curve_table(curves)
    curve_diagnostics["slope_at_max_life"] = [
        round(curves[(row.circuit, row.compound)].slope(curves[(row.circuit, row.compound)].max_life), 4)
        for row in curve_diagnostics.itertuples()
    ]
    curve_diagnostics["slope_10_laps_above_support"] = [
        round(
            curves[(row.circuit, row.compound)].slope(
                curves[(row.circuit, row.compound)].max_life + 10
            ),
            4,
        )
        for row in curve_diagnostics.itertuples()
    ]
    curve_diagnostics.to_csv(OUTPUT_DIR / "stint_curve_diagnostics.csv", index=False)
    print("\nCurva física do motor (grau 1, treino):")
    print(curve_diagnostics.to_string(index=False))
    print(f"\nTabela: {summary_path.relative_to(OUTPUT_DIR.parent)}")
    print(f"Gráfico: {plot_path.relative_to(OUTPUT_DIR.parent)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else POLY_DEGREE)
