"""Recalibração dos quantis do XGBoost (limitação declarada no Nível 1b).

O XGBoost quantílico é mais afiado que o baseline, mas subcobre: em 2024 o
intervalo nominal de 80% cobria 73,5% das voltas. A causa é que a perda pinball
é otimizada nos dados de treino e o modelo não garante cobertura empírica fora
dele. Como o simulador amostra a função quantílica prevista, essa subcobertura
se propaga para as distribuições de posição e tempo.

Correção implementada: **recalibração quantil a quantil pelos resíduos de um
conjunto de calibração** (a validação de 2024, nunca o teste de 2025). Para cada
quantil `q`, o offset é o quantil `q` dos resíduos `y - pred_q`; somando esse
offset, a fração de observações abaixo da previsão passa a ser exatamente `q` no
conjunto de calibração. É a versão aditiva da recalibração de Kuleshov et al.
(2018) e a mesma ideia de `conformalized quantile regression` restrita a um
deslocamento por quantil. O teste de 2025 mede se a correção vale fora da
amostra.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QuantileCalibrator:
    """Deslocamentos aditivos por quantil, aplicados às previsões do modelo."""

    quantiles: tuple[float, ...]
    offsets: tuple[float, ...]
    n_calibration: int = 0

    def transform(self, predictions: np.ndarray) -> np.ndarray:
        values = np.asarray(predictions, dtype=float)
        if values.shape[1] != len(self.offsets):
            raise ValueError(
                f"previsões com {values.shape[1]} quantis; calibrador tem "
                f"{len(self.offsets)}"
            )
        return values + np.asarray(self.offsets, dtype=float)[None, :]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "quantile": list(self.quantiles),
                "offset_s": list(self.offsets),
            }
        )


def fit_quantile_calibration(
    y_true: np.ndarray,
    quantile_predictions: np.ndarray,
    quantiles: tuple[float, ...] | list[float],
) -> QuantileCalibrator:
    """Ajusta os offsets que fazem cada quantil cobrir sua fração nominal.

    `y_true` e `quantile_predictions` vêm do conjunto de calibração (2024).
    """
    y = np.asarray(y_true, dtype=float)
    predictions = np.asarray(quantile_predictions, dtype=float)
    quantiles = tuple(float(q) for q in quantiles)
    if predictions.ndim != 2 or predictions.shape[1] != len(quantiles):
        raise ValueError("quantile_predictions deve ter uma coluna por quantil")
    if len(y) != len(predictions):
        raise ValueError("y_true e previsões com tamanhos diferentes")

    offsets = []
    for index, quantile in enumerate(quantiles):
        residual = y - predictions[:, index]
        offsets.append(float(np.quantile(residual, quantile)))
    return QuantileCalibrator(quantiles, tuple(offsets), n_calibration=len(y))


def empirical_coverage(
    y_true: np.ndarray,
    quantile_predictions: np.ndarray,
    quantiles: tuple[float, ...] | list[float],
) -> dict[float, float]:
    """Fração de observações abaixo de cada quantil previsto."""
    y = np.asarray(y_true, dtype=float)
    predictions = np.asarray(quantile_predictions, dtype=float)
    return {
        float(q): float(np.mean(y <= predictions[:, index]))
        for index, q in enumerate(quantiles)
    }


def save_calibrator(calibrator: QuantileCalibrator, path: Path) -> None:
    calibrator.to_frame().to_csv(path, index=False)


def load_calibrator(path: Path) -> QuantileCalibrator | None:
    """Carrega o calibrador salvo; `None` se o arquivo não existir."""
    path = Path(path)
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return QuantileCalibrator(
        quantiles=tuple(float(q) for q in frame["quantile"]),
        offsets=tuple(float(o) for o in frame["offset_s"]),
        n_calibration=int(frame["n_calibration"].iloc[0])
        if "n_calibration" in frame
        else 0,
    )


def fit_conformal_position_margin(
    low: np.ndarray,
    high: np.ndarray,
    real_positions: np.ndarray,
    alpha: float = 0.05,
) -> float:
    """Margem conformal aditiva para intervalos de posição [low, high].

    Calcula o escore de não-conformidade ``max(low - y, y - high, 0)`` em um
    conjunto de calibração e devolve o quantil finito-amostral ``(1 - alpha)``.
    """
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    y = np.asarray(real_positions, dtype=float)
    if len(y) == 0:
        return 0.0
    scores = np.maximum.reduce([lo - y, y - hi, np.zeros_like(y)])
    n = len(scores)
    q_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / n)
    return float(np.quantile(scores, q_level))


def apply_conformal_margin(
    low: float | np.ndarray,
    high: float | np.ndarray,
    margin: float,
    n_positions: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Alarga ``[low, high]`` pela margem conformal dentro de ``[1, n_positions]``."""
    lo = np.maximum(1.0, np.asarray(low, dtype=float) - float(margin))
    hi = np.minimum(float(n_positions), np.asarray(high, dtype=float) + float(margin))
    return lo, hi


@dataclass(frozen=True)
class ConformalIntervalCalibrator:
    """Calibrador conformal simétrico (CQR) para intervalos [low, high]."""

    margin_s: float
    alpha: float
    n_calibration: int = 0

    def transform(self, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(low, dtype=float) - self.margin_s
        hi = np.asarray(high, dtype=float) + self.margin_s
        return lo, hi


def fit_cqr_calibration(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    alpha: float = 0.20,
) -> ConformalIntervalCalibrator:
    """Conformalized Quantile Regression (Romano et al., 2019) sem alterar a mediana."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    if not (len(y) == len(lo) == len(hi)):
        raise ValueError("y_true, low e high devem ter o mesmo tamanho")
    if len(y) == 0:
        return ConformalIntervalCalibrator(0.0, float(alpha), 0)
    scores = np.maximum(lo - y, y - hi)
    n = len(scores)
    level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    margin = float(np.quantile(scores, level))
    return ConformalIntervalCalibrator(margin, float(alpha), n)
