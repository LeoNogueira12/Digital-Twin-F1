"""Estrutura de correlação do ruído de ritmo no motor de Monte Carlo.

Limitação que este módulo corrige: o motor amostrava cada volta de forma
independente. Isso ignora três coisas que os resíduos de 2024 mostram:

1. **choque comum por volta** — todas as voltas do mesmo trecho compartilham
   temperatura de pista, evolução da pista e erro de especificação do efeito do
   combustível. É a maior componente da variância do resíduo (~47% em 2023–2025);
2. **persistência AR(1)** — o resíduo relativo de um piloto tem autocorrelação
   positiva: uma volta ruim tende a ser seguida por outra pior. A ACF nos lags
   1–3 identifica φ ≈ 0,75 e uma fração AR de ~38% (acf1 ≈ 0,54);
3. **erro de nível por stint** — o desvio persistente de ritmo de um carro.
   O motor estima o nível no corte (mediana de corrigido − curva em todas as
   voltas limpas) e o deslocamento pelo ritmo recente; como essas estimativas
   têm erro, o motor sorteia **um** erro de nível por rollout (constante, não
   um passeio aleatório) com sd = sqrt(σ_rel²/n_i + σ_nível²). `level_sd_s`
   guarda só a parte **persistente** (a variância de amostragem já foi
   descontada em `scripts/12`), e n_i é o `level_laps_n` de cada piloto. A
   estimação aqui remove a média por stint antes de decompor o que sobra, e
   `level_share` fica em zero por construção — o nível errôneo entra como
   incerteza explícita, não como componente de variância por volta.

A correlação entra por uma **cópula gaussiana**: os fatores latentes são
combinados com pesos cuja soma é 1 (variância unitária) e passados por
`Phi`, de modo que cada volta continua tendo marginal uniforme. Assim a
marginal (e a calibração dos quantis) não muda; apenas a dependência entre
voltas e entre pilotos. A componente comum é compartilhada por todos os pilotos
na mesma volta: ela desloca o tempo absoluto, mas é quase neutra para o
ranking, que é o que a posição final mede.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

COLUMNS = ("common_share", "level_share", "ar_share", "phi")


@dataclass(frozen=True)
class NoiseModel:
    """Pesos de variância e persistência do ruído de ritmo."""

    common_share: float = 0.0
    level_share: float = 0.0
    ar_share: float = 0.0
    phi: float = 0.0
    relative_sd_s: float = 0.0
    level_sd_s: float = 0.0
    acf1: float = 0.0
    acf2: float = 0.0
    acf3: float = 0.0

    def __post_init__(self) -> None:
        total = self.common_share + self.level_share + self.ar_share
        if total > 1.0 + 1e-9:
            raise ValueError(
                "as frações de variância (comum + nível + AR) excedem 1"
            )
        if not (-0.999 < self.phi < 0.999):
            raise ValueError("phi deve estar em (-1, 1)")

    @property
    def idio_share(self) -> float:
        return max(
            0.0,
            1.0 - self.common_share - self.level_share - self.ar_share,
        )

    @property
    def is_white_noise(self) -> bool:
        return (
            self.common_share == 0.0
            and self.level_share == 0.0
            and self.ar_share == 0.0
        )

    def summary(self) -> dict[str, float]:
        return {
            "common_share": self.common_share,
            "level_share": self.level_share,
            "ar_share": self.ar_share,
            "idio_share": self.idio_share,
            "phi": self.phi,
            "relative_sd_s": self.relative_sd_s,
            "level_sd_s": self.level_sd_s,
            "acf1": self.acf1,
            "acf2": self.acf2,
            "acf3": self.acf3,
        }

    def level_error_sd(self, n_laps):
        """sd do erro de nível para `n_laps` voltas de estimativa.

        `level_sd_s` guarda o desvio **persistente** (já descontada a variância
        de amostragem); aqui só se recompõe a parte de amostragem de cada
        piloto, `relative_sd/sqrt(n_i)`. Antes o arquivo guardava o desvio
        total e esta função somava a amostragem de novo, contando duas vezes.
        Aceita escalar ou um vetor com o `level_laps_n` de cada piloto.
        """
        n = np.maximum(np.asarray(n_laps, dtype=float), 1.0)
        sampling = self.relative_sd_s / np.sqrt(n)
        sd = np.hypot(sampling, self.level_sd_s)
        return float(sd) if np.ndim(sd) == 0 else sd

    def sample_level_errors(
        self,
        n_rollouts: int,
        n_drivers: int,
        n_laps,
        rng: np.random.Generator,
    ) -> np.ndarray | None:
        """Erro de nível (N, K), constante dentro de cada rollout."""
        sd = np.asarray(self.level_error_sd(n_laps), dtype=float)
        if np.all(sd <= 0):
            return None
        if sd.ndim == 0:
            sd = np.full(n_drivers, float(sd))
        if sd.shape != (n_drivers,):
            raise ValueError(
                f"level_laps com forma {sd.shape}; esperado ({n_drivers},)"
            )
        return rng.standard_normal((n_rollouts, n_drivers)) * sd[None, :]

    def sample_uniforms(
        self,
        n_rollouts: int,
        n_drivers: int,
        n_laps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Uniformes (N, K, T) com dependência entre voltas e entre pilotos.

        A marginal é uniforme(0, 1) para cada célula; os quantis continuam
        válidos e só a estrutura de dependência muda.
        """
        if self.is_white_noise:
            return rng.random((n_rollouts, n_drivers, n_laps))

        z = np.zeros((n_rollouts, n_drivers, n_laps), dtype=float)
        if self.common_share > 0:
            common = rng.standard_normal((n_rollouts, n_laps))
            z += np.sqrt(self.common_share) * common[:, None, :]
        if self.level_share > 0:
            level = rng.standard_normal((n_rollouts, n_drivers))
            z += np.sqrt(self.level_share) * level[:, :, None]
        if self.ar_share > 0:
            z += np.sqrt(self.ar_share) * self._stationary_ar1(
                n_rollouts, n_drivers, n_laps, rng
            )
        if self.idio_share > 0:
            z += np.sqrt(self.idio_share) * rng.standard_normal(z.shape)
        return ndtr(z)

    def _stationary_ar1(
        self,
        n_rollouts: int,
        n_drivers: int,
        n_laps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Processo AR(1) estacionário com variância unitária em toda volta."""
        phi = float(self.phi)
        innovation = np.sqrt(max(0.0, 1.0 - phi * phi))
        series = np.empty((n_rollouts, n_drivers, n_laps), dtype=float)
        series[:, :, 0] = rng.standard_normal((n_rollouts, n_drivers))
        for lap in range(1, n_laps):
            series[:, :, lap] = (
                phi * series[:, :, lap - 1]
                + innovation * rng.standard_normal((n_rollouts, n_drivers))
            )
        return series


def _acf(values: pd.DataFrame, lags: int) -> list[float]:
    """Autocorrelação de 1..lags de uma série ordenada por (corrida, piloto, stint)."""
    # `event` repete entre temporadas (mesmo circuito): o grupo tem de incluir
    # a temporada, senão o shift atravessa corridas e a ACF é lixo.
    keys = ["season", "event", "driver", "stint"]
    ordered = values.sort_values(keys + ["lap_number"])
    out = []
    for lag in range(1, lags + 1):
        lagged = ordered.groupby(keys)["relative"].shift(lag)
        valid = lagged.notna()
        if valid.sum() <= 2:
            out.append(float("nan"))
            continue
        current = ordered.loc[valid, "relative"]
        previous = lagged[valid]
        if current.std() == 0 or previous.std() == 0:
            out.append(float("nan"))
            continue
        value = float(np.corrcoef(current, previous)[0, 1])
        out.append(value if np.isfinite(value) else float("nan"))
    return out


def fit_noise_model(predictions: pd.DataFrame) -> NoiseModel:
    """Estima os pesos de variância a partir dos resíduos fora da amostra.

    `predictions` deve ter `event`, `driver`, `lap_number`, `tyre_life`, o alvo
    observado (`lap_time_corrected_s`), o quantil mediano (`xgb_q50`) e o
    `stint`. Use previsões fora da amostra do modelo final (leave-one-race-out),
    nunca o próprio treino.

    Duas identificações: (a) ACF nos lags 1–3. Para AR(1) + ruído branco,
    ρ_k = s·φ^k, com s a fração de variância do AR; estimar φ e s pelos três
    lags evita o artefato de antes, em que φ = ρ1 e toda a variância relativa
    ia para o AR, deixando o idiossincrático em zero por construção. (b) A
    componente comum por volta, descontada a variância de amostragem.
    """
    frame = predictions.copy()
    if "season" not in frame.columns:
        frame["season"] = 0  # garante o agrupamento por corrida única
    frame["residual"] = (
        frame["lap_time_corrected_s"] - frame["xgb_q50"]
    ).astype(float)
    frame = frame.dropna(subset=["residual"])
    if len(frame) < 10:
        raise ValueError("poucos resíduos para estimar a estrutura de ruído")
    if "stint" not in frame.columns:
        frame["stint"] = stint_ids(frame)
    # Remove a média por (temporada, corrida, piloto) em vez da média por stint:
    # séries de stint são curtas (~15 voltas) e remover a média de séries curtas
    # induz viés negativo de Nickell (-1/T) na ACF nos lags 6–12.
    frame["residual"] = frame["residual"] - frame.groupby(
        ["season", "event", "driver"]
    )["residual"].transform("mean")
    total_variance = float(frame["residual"].var(ddof=1))
    if not np.isfinite(total_variance) or total_variance <= 0:
        raise ValueError("variância residual nula")

    # Componente comum: variância das médias por volta, descontada a variância
    # de amostragem dentro da volta.
    per_lap = frame.groupby(["season", "event", "lap_number"])["residual"]
    lap_means = per_lap.mean()
    lap_counts = per_lap.size()
    within = per_lap.var(ddof=1).fillna(0.0)
    common_variance = max(
        0.0,
        float(lap_means.var(ddof=1)) - float((within / lap_counts).mean()),
    )

    # Componente relativa (dentro da volta) — é a que decide posições.
    frame["relative"] = frame["residual"] - frame.groupby(
        ["season", "event", "lap_number"]
    )["residual"].transform("mean")
    relative_sd = float(frame["relative"].std(ddof=1))
    acf = _acf(frame, 3)

    # ρ_k = s·φ^k. Em escala log, log ρ_k = log s + k log φ: regressão linear
    # nos lags com correlação positiva identifica os dois parâmetros juntos.
    usable = [(k + 1, value) for k, value in enumerate(acf) if value > 0.02]
    if len(usable) >= 2:
        x = np.array([k for k, _ in usable], dtype=float)
        y = np.log(np.array([value for _, value in usable], dtype=float))
        slope, intercept = np.polyfit(x, y, 1)
        phi = float(np.exp(np.clip(slope, np.log(0.05), np.log(0.95))))
        ar_fraction = float(np.clip(np.exp(intercept), 0.0, 1.0))
    else:
        acf1 = max(0.0, acf[0]) if np.isfinite(acf[0]) else 0.0
        phi = float(np.clip(acf1 if acf1 > 0 else 0.01, 0.05, 0.95))
        ar_fraction = 1.0 if acf1 > 0 else 0.0

    common_share = float(np.clip(common_variance / total_variance, 0.0, 0.99))
    relative_share = max(0.0, 1.0 - common_share)
    ar_share = float(ar_fraction * relative_share)
    return NoiseModel(
        common_share=round(common_share, 4),
        level_share=0.0,
        ar_share=round(ar_share, 4),
        phi=round(phi, 4),
        relative_sd_s=round(relative_sd, 4),
        acf1=round(float(acf[0]), 4) if np.isfinite(acf[0]) else 0.0,
        acf2=round(float(acf[1]), 4) if np.isfinite(acf[1]) else 0.0,
        acf3=round(float(acf[2]), 4) if np.isfinite(acf[2]) else 0.0,
    )


def stint_ids(frame: pd.DataFrame) -> pd.Series:
    """Reconstrói o stint a partir do reset de `tyre_life`."""
    keys = ["season", "event", "driver"] if "season" in frame.columns else [
        "event", "driver"
    ]
    ordered = frame.sort_values(keys + ["lap_number"])
    reset = (
        ordered.groupby(keys)["tyre_life"].diff().fillna(1.0) <= 0
    ).astype(int)
    return (
        reset.groupby([ordered[key] for key in keys])
        .cumsum()
        .reindex(frame.index)
    )


def sum_variance_check(
    predictions: pd.DataFrame,
    model: NoiseModel,
    horizons: tuple[int, ...] = (10, 20, 40),
) -> pd.DataFrame:
    """Compara a variância observada da soma de `n` voltas com a prevista pelo AR(1)."""
    frame = predictions.copy()
    if "season" not in frame.columns:
        frame["season"] = 0
    frame["residual"] = (frame["lap_time_corrected_s"] - frame["xgb_q50"]).astype(float)
    frame = frame.dropna(subset=["residual"])
    frame["residual"] = frame["residual"] - frame.groupby(
        ["season", "event", "driver"]
    )["residual"].transform("mean")
    frame["relative"] = frame["residual"] - frame.groupby(
        ["season", "event", "lap_number"]
    )["residual"].transform("mean")
    ordered = frame.sort_values(["season", "event", "driver", "lap_number"])

    rel_share = max(1e-9, 1.0 - model.common_share)
    s_ar = model.ar_share / rel_share
    phi = model.phi
    var1 = model.relative_sd_s ** 2

    rows = []
    for n in horizons:
        sums = []
        for _, grp in ordered.groupby(["season", "event", "driver"]):
            vals = grp["relative"].to_numpy(dtype=float)
            if len(vals) >= n:
                cs = np.concatenate([[0.0], np.cumsum(vals)])
                sums.extend(cs[n:] - cs[:-n])
        obs_var = float(np.var(sums, ddof=1)) if len(sums) > 1 else float("nan")
        # Variância teórica da soma de n passos de AR(1) + ruído branco com variância total var1:
        # Var(sum) = var1 * [ n + 2 * s_ar * sum_{k=1}^{n-1} (n - k) * phi^k ]
        cov_sum = sum((n - k) * (phi**k) for k in range(1, n))
        pred_var = float(var1 * (n + 2.0 * s_ar * cov_sum))
        rows.append(
            {
                "horizon_n": int(n),
                "n_windows": len(sums),
                "observed_sum_var": round(obs_var, 4),
                "predicted_sum_var": round(pred_var, 4),
                "ratio": round(obs_var / pred_var, 4) if pred_var > 0 and np.isfinite(obs_var) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def save_noise_model(model: NoiseModel, path: Path) -> None:
    pd.DataFrame([model.summary()]).to_csv(path, index=False)


def load_noise_model(path: Path) -> NoiseModel | None:
    """Carrega o modelo de ruído salvo; `None` se o arquivo não existir."""
    path = Path(path)
    if not path.exists():
        return None
    row = pd.read_csv(path).iloc[0]
    return NoiseModel(
        common_share=float(row["common_share"]),
        level_share=float(row["level_share"]),
        ar_share=float(row["ar_share"]),
        phi=float(row["phi"]),
        relative_sd_s=float(row.get("relative_sd_s", 0.0)),
        level_sd_s=float(row.get("level_sd_s", 0.0)),
    )
