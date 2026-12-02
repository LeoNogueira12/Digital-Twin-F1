"""Pré-processamento: voltas representativas, correção de combustível e dataset.

Referência: README, Nível 1. As três armadilhas tratadas aqui são (1) voltas de
pit/SC/entrada que não representam ritmo, (2) o efeito do combustível, que se
confunde com o desgaste, e (3) a mistura de pilotos com ritmos-base diferentes.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    FUEL_EFFECT_S_PER_LAP,
    MAX_LAP_TIME_RATIO,
    MIN_LAP_NUMBER,
    RECENT_PACE_WINDOW,
    SPLITS,
    TRACK_STATUS_CLEAR,
)
from src.data.openf1 import build_race_laps
from src.models.degradation import StintCurve, curve_values, fit_stint_curves


def clean_laps_report(laps: pd.DataFrame) -> dict[str, int]:
    """Contagem de voltas removidas por motivo no filtro de representatividade (D2)."""
    best_lap = laps.groupby(["season", "event"])["lap_time_s"].transform("min")
    return {
        "total": int(len(laps)),
        "missing_time_or_life": int((laps["lap_time_s"].isna() | laps["tyre_life"].isna()).sum()),
        "deleted": int(laps["deleted"].fillna(False).astype(bool).sum()),
        "not_accurate": int((~laps["is_accurate"].fillna(True).astype(bool)).sum()),
        "non_green_track": int((laps["track_status"] != TRACK_STATUS_CLEAR).sum()),
        "pit_in": int(laps["pit_in"].fillna(False).astype(bool).sum()),
        "pit_out": int(laps["pit_out"].fillna(False).astype(bool).sum()),
        "lap_1": int((laps["lap_number"] < MIN_LAP_NUMBER).sum()),
        "outlier_107pct": int((laps["lap_time_s"] > MAX_LAP_TIME_RATIO * best_lap).sum()),
    }


def clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Mantém apenas voltas representativas de ritmo.

    Descarta pit in/out, bandeira amarela/SC/VSC, volta de largada, voltas
    invalidadas e voltas acima de `MAX_LAP_TIME_RATIO` da melhor volta da
    corrida (perda de tempo por incidente ou tráfego).
    """
    best_lap = laps.groupby(["season", "event"])["lap_time_s"].transform("min")
    keep = (
        laps["lap_time_s"].notna()
        & laps["tyre_life"].notna()
        & ~laps["deleted"]
        & laps["is_accurate"]
        & (laps["track_status"] == TRACK_STATUS_CLEAR)
        & ~laps["pit_in"].fillna(False).astype(bool)
        & ~laps["pit_out"].fillna(False).astype(bool)
        & (laps["lap_number"] >= MIN_LAP_NUMBER)
        & (laps["lap_time_s"] <= MAX_LAP_TIME_RATIO * best_lap)
    )
    return laps.loc[keep].copy()


def add_fuel_corrected_time(
    laps: pd.DataFrame,
    fuel_s_per_lap: float | dict[str, float] = FUEL_EFFECT_S_PER_LAP,
) -> pd.DataFrame:
    """Normaliza o tempo de volta para 'tanque cheio' (início da corrida).

    O carro fica mais leve a cada volta, então voltas tardias são mais rápidas
    por combustível, não por pneu. Devolvemos ao tempo de volta o ganho que o
    combustível já queimado proporcionou (proporcional às voltas completadas),
    de modo que o restante da variação seja atribuível ao pneu.
    `fuel_s_per_lap` pode ser um escalar ou um dicionário por circuito.
    """
    out = laps.copy()
    laps_completed = (out["lap_number"] - 1).clip(lower=0)
    if isinstance(fuel_s_per_lap, dict):
        default_rate = fuel_s_per_lap.get("__global__", FUEL_EFFECT_S_PER_LAP)
        rate = out["circuit"].astype(str).map(lambda c: fuel_s_per_lap.get(c, default_rate))
    else:
        rate = float(fuel_s_per_lap)
    out["fuel_effect_s"] = rate * laps_completed
    out["lap_time_corrected_s"] = out["lap_time_s"] + out["fuel_effect_s"]
    return out


def add_recent_pace(
    laps: pd.DataFrame,
    window: int = RECENT_PACE_WINDOW,
) -> pd.DataFrame:
    """Mediana das últimas `window` voltas limpas do piloto, anteriores à volta.

    É a âncora que informa ao modelo o nível de ritmo daquele carro naquela
    corrida. Usa apenas voltas passadas (`shift(1)`), então não vaza futuro.
    A primeira volta limpa de cada piloto fica com NaN, assim como o delta
    correspondente (`recent_pace_delta_s`).
    """
    out = laps.sort_values(["session_key", "driver", "lap_number"]).copy()
    out["recent_pace_s"] = (
        out.groupby(["session_key", "driver"])["lap_time_corrected_s"]
        .transform(lambda series: series.shift(1).rolling(window, min_periods=1).median())
    )
    # Alvo do Nível 1b: quanto a volta é mais lenta/rápida que o ritmo recente.
    # Prever o delta (e não o tempo absoluto) evita que a diferença de nível
    # entre temporadas — que nenhum modelo consegue conhecer — domine o erro.
    out["recent_pace_delta_s"] = out["lap_time_corrected_s"] - out["recent_pace_s"]
    return out.sort_index()


def curve_shift(
    laps: pd.DataFrame,
    curves: dict[tuple[str, str], StintCurve],
) -> pd.Series:
    """Avalia a curva física de cada volta (0 quando não há ajuste)."""
    shift = pd.Series(0.0, index=laps.index, dtype=float)
    for (circuit, compound), curve in curves.items():
        mask = (laps["circuit"].astype(str) == circuit) & (
            laps["compound"].astype(str) == compound
        )
        if mask.any():
            shift.loc[mask] = curve_values(
                curves, circuit, compound,
                laps.loc[mask, "tyre_life"].to_numpy(dtype=float),
            )
    return shift


def add_car_level(
    laps: pd.DataFrame,
    max_lap: int | None = None,
    curves: dict[tuple[str, str], StintCurve] | None = None,
) -> pd.DataFrame:
    """Nível fixo do carro na corrida e alvo de ritmo acima desse nível.

    O alvo antigo (volta menos a mediana das últimas 3 voltas) cancela a
    degradação por construção: a mediana móvel sobe junto com o pneu, então a
    diferença fica plana e o motor não fazia o ritmo piorar com a idade.

    Com `curves`, o nível é a mediana de `corrigido − curva` em **todas as
    voltas limpas até o corte**, não só nas duas primeiras: duas voltas deixam
    um erro de nível de ~0,55 s por volta, que vira ~20 s em um stint de 37
    voltas. A curva é subtraída antes da mediana para que o nível seja o
    intercepto do carro, não uma média contaminada pela idade do pneu. O
    número de voltas usadas fica em `level_laps_n`, que o motor usa para
    quantificar a incerteza do nível.

    Sem `curves`, mantém a estimativa antiga (duas primeiras voltas limpas do
    primeiro stint), usada por chamadas legadas e pelos testes.
    """
    out = laps.sort_values(["session_key", "driver", "lap_number"]).copy()
    frame = out if max_lap is None else out[out["lap_number"] <= max_lap]

    first_stint = frame.groupby(["session_key", "driver"])["stint"].transform("min")
    fresh = frame[
        (frame["stint"] == first_stint)
        & frame["lap_time_corrected_s"].notna()
    ].sort_values(["session_key", "driver", "tyre_life"])
    level_laps = fresh.groupby(["session_key", "driver"], sort=False).head(2)

    if curves is None:
        # Estimativa legada (compatibilidade e testes): duas primeiras voltas.
        level = level_laps.groupby(["session_key", "driver"])[
            "lap_time_corrected_s"
        ].median()
        level_n = level_laps.groupby(["session_key", "driver"])[
            "lap_time_corrected_s"
        ].count()
    else:
        adjusted = frame["lap_time_corrected_s"] - curve_shift(frame, curves)
        usable = frame.assign(_adjusted=adjusted).dropna(
            subset=["_adjusted", "tyre_life"]
        )
        grouped = usable.groupby(["session_key", "driver"])["_adjusted"]
        level = grouped.median()
        level_n = grouped.size()

    keys = pd.MultiIndex.from_frame(out[["session_key", "driver"]])
    out["car_level_s"] = level.reindex(keys).to_numpy(dtype=float)
    out["level_laps_n"] = level_n.reindex(keys).to_numpy(dtype=float)
    level_keys = pd.MultiIndex.from_frame(
        level_laps[["session_key", "driver", "lap_number"]]
    )
    lap_keys = pd.MultiIndex.from_frame(
        out[["session_key", "driver", "lap_number"]]
    )
    out["is_level_lap"] = lap_keys.isin(level_keys)
    out["pace_above_level_s"] = out["lap_time_corrected_s"] - out["car_level_s"]
    return out.sort_index()


def add_causal_car_level(
    laps: pd.DataFrame,
    curves: dict[tuple[str, str], StintCurve] | None = None,
) -> pd.DataFrame:
    """Nível causal do carro: mediana expansiva usando apenas voltas anteriores.

    Evita o nível oráculo (mediana da corrida inteira) na avaliação do Nível 1b.
    """
    out = laps.sort_values(["session_key", "driver", "lap_number"]).copy()
    adjusted = out["lap_time_corrected_s"] - (
        curve_shift(out, curves) if curves is not None else 0.0
    )
    out["_adjusted"] = adjusted
    out["car_level_s"] = out.groupby(["session_key", "driver"])["_adjusted"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).median()
    )
    out = out.drop(columns=["_adjusted"])
    out["pace_above_level_s"] = out["lap_time_corrected_s"] - out["car_level_s"]
    return out.sort_index()


def add_degradation_curve(
    laps: pd.DataFrame,
    curves: dict[tuple[str, str], StintCurve],
) -> pd.DataFrame:
    """Separa o ritmo em nível + curva física + resíduo.

    `deg_curve_s` é `f(idade, composto, circuito)` ajustada dentro do stint;
    `pace_residual_s` é o que sobra para o modelo aprender. O motor reconstrói
    `corrigido = nível + curva + resíduo`, então a degradação entra pela curva e
    não depende mais de o XGBoost dividir o efeito entre `tyre_life` e
    `lap_number`.
    """
    out = laps.copy()
    out["deg_curve_s"] = 0.0
    for (circuit, compound), curve in curves.items():
        mask = (out["circuit"].astype(str) == circuit) & (
            out["compound"].astype(str) == compound
        )
        if mask.any():
            out.loc[mask, "deg_curve_s"] = curve.predict(
                out.loc[mask, "tyre_life"].to_numpy(dtype=float)
            )
    out["pace_residual_s"] = out["pace_above_level_s"] - out["deg_curve_s"]
    return out


def add_gap_ahead(laps: pd.DataFrame) -> pd.DataFrame:
    """Calcula `gap_ahead_s` (diferença de tempo acumulado para o carro à frente).

    Usa o tempo acumulado por `(session_key, driver)` ordenado por `lap_number`.
    O líder de cada volta fica com `NaN`. Se `cum_time_s` já existir no
    DataFrame, reutiliza-o para preservar o gap mesmo após filtragem de voltas.
    """
    if laps.empty:
        out = laps.copy()
        out["gap_ahead_s"] = np.nan
        return out
    out = laps.sort_values(["session_key", "driver", "lap_number"]).copy()
    if "cum_time_s" not in out.columns:
        out["cum_time_s"] = out.groupby(["session_key", "driver"])["lap_time_s"].cumsum()
    out = out.sort_values(["session_key", "lap_number", "cum_time_s"])
    out["gap_ahead_s"] = out.groupby(["session_key", "lap_number"])["cum_time_s"].diff()
    return out.sort_values(["session_key", "driver", "lap_number"]).reset_index(drop=True)


def prepare_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Pipeline completo de limpeza + correção usado por todos os modelos."""
    prepared = add_fuel_corrected_time(clean_laps(laps))
    prepared = add_recent_pace(prepared)
    return add_car_level(prepared)


def prepare_laps_with_degradation(
    laps: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, str], StintCurve]]:
    """Prepara as voltas e ajusta a curva física **só no treino**.

    A curva é aplicada a todos os conjuntos (treino, validação, teste), mas
    estimada apenas com as voltas de treino, para não vazar a temporada de
    avaliação para dentro do modelo.
    """
    prepared = prepare_laps(laps)
    train = prepared[prepared["split"] == "train"]
    curves = fit_stint_curves(train)
    # O nível é reestimado com a curva já ajustada: `corrigido − curva` em todas
    # as voltas limpas, e não só nas duas primeiras.
    prepared = add_car_level(prepared, curves=curves)
    return add_degradation_curve(prepared, curves), curves


def split_of(season: int) -> str:
    """Temporada -> conjunto (treino/validação/teste), conforme o README."""
    for name, seasons in SPLITS.items():
        if season in seasons:
            return name
    return "extra"


def build_dataset(
    seasons: tuple[int, ...],
    circuits: tuple[str, ...],
    save_to=None,
) -> pd.DataFrame:
    """Baixa e concatena as voltas de várias temporadas/circuitos."""
    frames = []
    for season in seasons:
        for circuit in circuits:
            try:
                frames.append(build_race_laps(season, circuit))
            except Exception as exc:  # corrida ausente no calendário daquele ano
                print(f"[skip] {season} {circuit}: {exc}")
    if not frames:
        raise RuntimeError("nenhuma corrida carregada; verifique temporadas/circuitos")

    dataset = pd.concat(frames, ignore_index=True)
    dataset["split"] = dataset["season"].map(split_of)
    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(save_to, index=False)
    return dataset
