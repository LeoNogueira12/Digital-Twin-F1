"""Modelo principal de tempo de volta: XGBoost probabilístico (README, Nível 1b).

Escolha: **regressão quantílica** (um único modelo com vários quantis) em vez de
média e variância. Os resíduos de tempo de volta são assimétricos — tráfego,
erros e bandeiras só pioram o tempo —, então uma gaussiana com desvio único
descreveria mal as caudas. Com os quantis também medimos calibração e a largura
do intervalo de 80% diretamente.

O alvo do Nível 1b é `pace_above_level_s` = tempo corrigido menos o **nível
fixo do carro na corrida** (mediana das duas primeiras voltas limpas do
primeiro stint). A versão anterior usava uma mediana móvel de 3 voltas, o que
cancelava a degradação: a âncora subia junto com o pneu e o alvo ficava plano.
Com o nível fixo, o modelo aprende o efeito da idade do pneu e o motor consegue
acumular degradação. O nível absoluto entre temporadas continua removido do
alvo (só a forma é aprendida) e o tempo absoluto é reconstruído somando
`car_level_s`, que também é feature e está em `S_t`.
As features vêm só de informação disponível em `S_t` (nada de composto futuro
ou resultado). O alvo absoluto `lap_time_corrected_s` continua disponível para
os outros níveis.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import XGB_FIXED_PARAMS, XGB_QUANTILES

TARGET = "lap_time_corrected_s"
# Alvo do modelo: resíduo depois do nível e da curva física de degradação.
MODEL_TARGET = "pace_residual_s"
# Ritmo acima do nível: usado para diagnóstico e reconstrução absoluta.
PACE_TARGET = "pace_above_level_s"
# Nomes antigos, mantidos para não quebrar importações de terceiros.
DELTA_TARGET = MODEL_TARGET

CATEGORICAL_FEATURES = ("compound", "circuit", "driver", "team")
NUMERIC_FEATURES = (
    "tyre_life",
    "lap_number",
    "position",
    "stint",
    "fresh_tyre",
    "car_level_s",  # nível fixo do carro na corrida, só passado
)
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
# Conjunto causal/sem identidade para ablação (L7): remove `position` (proxy
# de tráfego/carro) e `driver`/`team` (identidade de temporada).
FEATURES_NO_IDENTITY = ("compound", "circuit") + NUMERIC_FEATURES
FEATURES_CAUSAL = ("compound", "circuit", "tyre_life", "lap_number", "stint", "fresh_tyre", "car_level_s")


def build_features(
    laps: pd.DataFrame,
    categories: dict[str, pd.Index] | None = None,
    features: tuple[str, ...] = FEATURES,
) -> tuple[pd.DataFrame, dict[str, pd.Index]]:
    """Monta a matriz de features, fixando as categorias nas do treino.

    Valores de categoria ausentes no treino (ex.: composto que só apareceu em
    2024) viram `NaN`, e o XGBoost os trata como valor ausente em vez de criar
    uma coluna nova. Isso evita que a validação "invente" categorias.

    `features` permite treinar sem `driver`/`team` (ablação de identidade),
    mantendo as demais colunas.
    """
    categorical = tuple(c for c in features if c in CATEGORICAL_FEATURES)
    numeric = tuple(c for c in features if c in NUMERIC_FEATURES)
    levels = dict(categories) if categories is not None else {
        column: pd.Index(sorted(laps[column].dropna().astype(str).unique()))
        for column in categorical
    }

    frame = laps[list(features)].copy()
    for column in categorical:
        frame[column] = pd.Categorical(
            frame[column].astype("string"), categories=levels[column]
        )
    for column in numeric:
        if pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column].astype("float64")
        else:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    return frame, levels


@dataclass
class QuantileLapTimeModel:
    """XGBoost de regressão quantílica para tempo de volta."""

    params: dict = field(default_factory=dict)
    quantiles: tuple[float, ...] = XGB_QUANTILES
    target: str = TARGET
    features: tuple[str, ...] = FEATURES
    categories: dict[str, pd.Index] = field(default_factory=dict)
    estimator: xgb.XGBRegressor | None = None

    def fit(self, laps: pd.DataFrame) -> "QuantileLapTimeModel":
        features, self.categories = build_features(
            laps, features=self.features
        )
        target = laps[self.target].to_numpy(dtype=float)

        self.estimator = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=list(self.quantiles),
            **{**XGB_FIXED_PARAMS, **self.params},
        )
        self.estimator.fit(features, target)
        return self

    def encode_category_values(self, column: str, values) -> np.ndarray:
        """Mapeia valores de uma coluna categórica para códigos float64 (NaN se ausente)."""
        levels = self.categories.get(column)
        if levels is None:
            return np.full(len(values), np.nan, dtype=np.float64)
        codes = levels.get_indexer(pd.Index(values, dtype="object")).astype(np.float64)
        codes[codes < 0] = np.nan
        return codes

    def predict(self, laps: pd.DataFrame) -> np.ndarray:
        """Devolve uma matriz (n_voltas, n_quantis), na ordem de `quantiles`."""
        if self.estimator is None:
            raise RuntimeError("chame fit() antes de predict()")
        features, _ = build_features(
            laps, self.categories, features=self.features
        )
        return np.asarray(self.estimator.predict(features), dtype=float)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        """Prediz quantis direto de matriz float64 (n_voltas, n_features), sem DataFrame."""
        if self.estimator is None:
            raise RuntimeError("chame fit() antes de predict_matrix()")
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.features):
            raise ValueError(
                f"matriz com forma {matrix.shape}; esperado (N, {len(self.features)})"
            )
        n_rows = len(matrix)
        if n_rows == 0:
            return np.empty((0, len(self.quantiles)), dtype=float)
        booster = self.estimator.get_booster()
        if n_rows > 64:
            # Em rollouts de Monte Carlo, milhares de linhas compartilham exatamente
            # as mesmas features discretas; deduplicar reduz chamadas às 2.100 árvores
            # em 100x–500x mantendo saída bit-a-bit idêntica.
            key_arr = np.ascontiguousarray(np.nan_to_num(matrix, nan=-1e300))
            row_view = key_arr.view(np.dtype((np.void, key_arr.dtype.itemsize * key_arr.shape[1]))).ravel()
            _, first_idx, inverse = np.unique(row_view, return_index=True, return_inverse=True)
            if len(first_idx) < n_rows:
                unique_out = np.asarray(booster.inplace_predict(matrix[first_idx]), dtype=float)
                if unique_out.ndim == 1:
                    unique_out = unique_out[:, None]
                return unique_out[inverse]
        out = np.asarray(booster.inplace_predict(matrix), dtype=float)
        if out.ndim == 1:
            out = out[:, None]
        return out

    def predict_frame(self, laps: pd.DataFrame) -> pd.DataFrame:
        """Previsões com nomes de coluna legíveis (`q05`, `q50`, ...)."""
        predictions = self.predict(laps)
        return pd.DataFrame(
            predictions,
            index=laps.index,
            columns=[f"q{int(round(q * 100)):02d}" for q in self.quantiles],
        )
