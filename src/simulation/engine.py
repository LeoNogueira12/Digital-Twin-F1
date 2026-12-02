"""Motor de Monte Carlo volta a volta (README, Níveis 3, 4 e 4b).

Dado o estado na volta de corte, roda N rollouts até a bandeirada. A cada volta:

1. para cada piloto ativo, o XGBoost quantílico prevê a distribuição do delta
   de tempo em relação ao ritmo recente; amostra-se um quantil por interpolação
   da função quantílica;
2. o tempo absoluto é reconstruído somando o **nível fixo do carro** e
   removendo o efeito do combustível já queimado; como o alvo do modelo é o
   ritmo acima desse nível, a degradação do pneu acumula ao longo do stint;
3. se a política manda parar, soma-se a perda de pit em pista amostrada do
   modelo do Nível 2 e troca-se composto/idade do pneu;
4. falhas são pré-sorteadas por piloto (probabilidade por corrida do modelo
   Beta-Binomial), convertidas em uma volta de abandono;
5. posições são recalculadas pelo tempo acumulado — não há modelo de
   ultrapassagem, então a ordem reflete o tempo total, não o duelo em pista.

Simplificações declaradas: a duração amostrada é o tempo **total na pit lane**,
ligeiramente acima da perda real em pista; não há ultrapassagem explícita nem
recompressão de gaps sob SC. A política é passada pelo chamador (replay no
Nível 3, planos fixos no Nível 4; SC/VSC como evento opcional no 4b).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.config import FUEL_EFFECT_S_PER_LAP, resolve_team_jolpica
from src.models.calibration import QuantileCalibrator
from src.models.degradation import StintCurve, curve_values
from src.models.failures import BetaBinomialFailureModel
from src.models.lap_time import QuantileLapTimeModel
from src.models.pitstop import PitStopDistribution
from src.models.safety_car import SafetyCarPlan
from src.simulation.artifacts import TrafficModel
from src.simulation.noise import NoiseModel
from src.simulation.policy import AgePolicy, ReactiveRivalPolicy, ReplayPolicy
from src.simulation.state import RaceState


@dataclass
class SimulationOutput:
    drivers: list[str]
    final_position: np.ndarray   # (N, K), 1 = melhor
    cumulative_time_s: np.ndarray  # (N, K), relativo ao líder inicial
    retired_lap: np.ndarray      # (N, K), -1 = terminou
    n_rollouts: int
    runtime_s: float


@dataclass
class MonteCarloSource:
    """Números aleatórios pré-gerados para *common random numbers*.

    As mesmas realizações são reutilizadas por todas as estratégias avaliadas a
    partir do mesmo estado. Sem isso, a diferença entre estratégias incluiria
    ruído de amostragem diferente em cada uma, inflando a variância da
    comparação. As matrizes têm eixos (rollout, piloto, volta).
    """

    lap_uniform: np.ndarray
    pit_uniform: np.ndarray
    failure_uniform: np.ndarray
    failure_lap_uniform: np.ndarray
    level_error: np.ndarray | None = None


def make_source(
    n_rollouts: int,
    n_drivers: int,
    laps_total: int,
    cut_lap: int,
    seed: int,
    noise: NoiseModel | None = None,
    level_laps: int | Sequence[int] = 3,
) -> MonteCarloSource:
    """Gera a fonte de aleatoriedade comum a todas as estratégias.

    Com `noise`, os uniformes de tempo de volta deixam de ser independentes e
    passam a ter a estrutura estimada em `src/simulation/noise.py` (choque
    comum, AR(1) e nível por piloto). A marginal continua uniforme, então os
    quantis calibrados seguem válidos.
    """
    rng = np.random.default_rng(seed)
    n_laps = laps_total - cut_lap
    lap_uniform = (
        rng.random((n_rollouts, n_drivers, n_laps))
        if noise is None
        else noise.sample_uniforms(n_rollouts, n_drivers, n_laps, rng)
    )
    level_error = (
        None
        if noise is None
        else noise.sample_level_errors(n_rollouts, n_drivers, level_laps, rng)
    )
    return MonteCarloSource(
        lap_uniform=lap_uniform,
        pit_uniform=rng.random((n_rollouts, n_drivers, n_laps)),
        failure_uniform=rng.random((n_rollouts, n_drivers)),
        failure_lap_uniform=rng.random((n_rollouts, n_drivers)),
        level_error=level_error,
    )


def level_laps_from_state(state: RaceState) -> list[int]:
    """Número de voltas limpas usadas no nível de cada piloto (mínimo 1)."""
    return [max(int(driver.level_laps_n or 0), 1) for driver in state.drivers]


def quantile_from_uniform(
    quantile_values: np.ndarray,
    quantiles: Iterable[float],
    u: np.ndarray,
) -> np.ndarray:
    """Interpola a função quantílica prevista em `u` (um por linha)."""
    values = np.asarray(quantile_values, dtype=float)
    q = np.asarray(list(quantiles), dtype=float)
    u = np.asarray(u, dtype=float)

    index = np.clip(np.searchsorted(q, u, side="right") - 1, 0, len(q) - 2)
    rows = np.arange(values.shape[0])
    x0, x1 = q[index], q[index + 1]
    y0, y1 = values[rows, index], values[rows, index + 1]
    return y0 + (u - x0) / (x1 - x0) * (y1 - y0)


def sample_from_quantiles(
    quantile_values: np.ndarray,
    quantiles: Iterable[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Amostra uma linha por vez da função quantílica empírica.

    Interpolação linear entre quantis previstos, com extrapolação pela inclinação
    do primeiro/último segmento nas caudas. Evita truncar a distribuição em 5% e
    95%, que subestimaria o risco.
    """
    return quantile_from_uniform(
        quantile_values, quantiles, rng.random(quantile_values.shape[0])
    )


def _compress_pack(
    cumulative: np.ndarray,
    active: np.ndarray,
    row_mask: np.ndarray,
    max_gap_s: float = 1.0,
) -> None:
    """Comprime o pelotão ao fim de um SC completo (gaps consecutivos <= max_gap_s)."""
    for r in np.nonzero(row_mask)[0]:
        act_cols = np.nonzero(active[r])[0]
        if len(act_cols) < 2:
            continue
        order = act_cols[np.argsort(cumulative[r, act_cols])]
        times = cumulative[r, order].copy()
        for idx in range(1, len(times)):
            gap = times[idx] - times[idx - 1]
            if gap > max_gap_s:
                times[idx] = times[idx - 1] + max_gap_s
        cumulative[r, order] = times


_COMPOUND_SOFTNESS = {
    "SOFT": 3,
    "MEDIUM": 2,
    "HARD": 1,
    "INTERMEDIATE": 0,
    "WET": 0,
}


def _resolve_overtakes(
    cumulative: np.ndarray,
    active: np.ndarray,
    pitted: np.ndarray,
    prev_order: np.ndarray,
    prev_gap_ahead: np.ndarray,
    compound: np.ndarray,
    sc_row_mask: np.ndarray,
    traffic: TrafficModel,
    base_margin: float,
) -> None:
    """Aplica resistência de ultrapassagem em pista para carros sem pit na volta (vetorizado)."""
    green_rows = np.nonzero(~sc_row_mask)[0]
    n_green = len(green_rows)
    if n_green == 0:
        return
    n_drivers = cumulative.shape[1]
    if n_drivers < 2:
        return
    min_gap = float(traffic.min_follow_gap_s)
    drs_disc = float(traffic.drs_discount_s)
    comp_disc = float(traffic.compound_discount_s)

    ord_g = prev_order[green_rows]
    on_track_g = active[green_rows] & ~pitted[green_rows]
    mask_g = np.take_along_axis(on_track_g, ord_g, axis=1)
    pack = np.argsort(~mask_g, axis=1, kind="stable")
    packed_order = np.take_along_axis(ord_g, pack, axis=1)
    packed_valid = np.take_along_axis(mask_g, pack, axis=1)

    comp_g = compound[green_rows]
    soft_g = np.zeros(comp_g.shape, dtype=np.int8)
    soft_g[comp_g == "SOFT"] = 3
    soft_g[comp_g == "MEDIUM"] = 2
    soft_g[comp_g == "HARD"] = 1

    for idx in range(1, n_drivers):
        pair_ok = packed_valid[:, idx - 1] & packed_valid[:, idx]
        if not pair_ok.any():
            break
        g_idx = np.nonzero(pair_ok)[0]
        r_idx = green_rows[g_idx]
        ah = packed_order[g_idx, idx - 1]
        bh = packed_order[g_idx, idx]
        c_ah = cumulative[r_idx, ah]
        c_bh = cumulative[r_idx, bh]
        passing = c_bh < c_ah
        if not passing.any():
            continue

        g_p = g_idx[passing]
        r_p = r_idx[passing]
        ah_p = ah[passing]
        bh_p = bh[passing]
        c_ah_p = c_ah[passing]
        c_bh_p = c_bh[passing]

        margin = np.full(len(g_p), float(base_margin), dtype=float)
        margin -= drs_disc * (prev_gap_ahead[r_p, bh_p] < 1.0)
        margin -= comp_disc * (soft_g[g_p, bh_p] > soft_g[g_p, ah_p])
        np.maximum(margin, 0.0, out=margin)

        blocked = (c_ah_p - c_bh_p) < margin
        if blocked.any():
            cumulative[r_p[blocked], bh_p[blocked]] = c_ah_p[blocked] + min_gap
        passed = ~blocked
        if passed.any():
            gp_ok = g_p[passed]
            packed_order[gp_ok, idx - 1] = bh_p[passed]
            packed_order[gp_ok, idx] = ah_p[passed]


def _update_positions(cumulative: np.ndarray, active: np.ndarray, position: np.ndarray) -> None:
    """Recalcula posições pelo tempo acumulado, só entre pilotos ativos."""
    masked = np.where(active, cumulative, np.inf)
    order = np.argsort(masked, axis=1)
    n_rollouts, n_drivers = order.shape
    ranks = np.empty_like(order)
    np.put_along_axis(
        ranks,
        order,
        np.broadcast_to(np.arange(1, n_drivers + 1), (n_rollouts, n_drivers)),
        axis=1,
    )
    position[active] = ranks[active]


def conditional_failure_rate(
    rate: np.ndarray | float,
    remaining_laps: int,
    total_laps: int,
    failure_lap_fractions: np.ndarray | None = None,
    cut_lap: int | None = None,
) -> np.ndarray | float:
    """P(falhar no restante | vivo no corte).

    Quando `failure_lap_fractions` e `cut_lap` são informados, deriva a
    probabilidade condicional da própria distribuição empírica de frações de
    corrida (`q = P(fração > cut_lap / total_laps)`), evitando a inconsistência
    entre hazard constante e amostragem empírica da volta de abandono.
    """
    r = np.clip(np.asarray(rate, dtype=float), 0.0, 1.0 - 1e-12)
    if failure_lap_fractions is not None and cut_lap is not None and total_laps > 0:
        fractions = np.asarray(failure_lap_fractions, dtype=float)
        fractions = fractions[np.isfinite(fractions) & (fractions > 0)]
        if len(fractions) > 0:
            q = float(np.mean(fractions > (cut_lap / total_laps)))
            denom = np.maximum(1.0 - r * (1.0 - q), 1e-12)
            out = np.clip((r * q) / denom, 0.0, 1.0)
            return float(out) if np.ndim(rate) == 0 else out
    return 1.0 - np.power(
        np.clip(1.0 - r, 1e-12, 1.0),
        remaining_laps / total_laps,
    )


def simulate_race(
    state: RaceState,
    lap_model: QuantileLapTimeModel,
    pit_fits: dict[str, PitStopDistribution],
    failure_model: BetaBinomialFailureModel,
    policy: ReplayPolicy,
    n_rollouts: int,
    seed: int = 0,
    source: MonteCarloSource | None = None,
    stop_lap: int | None = None,
    sc_plan: SafetyCarPlan | None = None,
    calibrator: QuantileCalibrator | None = None,
    noise: NoiseModel | None = None,
    failure_lap_fractions: np.ndarray | None = None,
    deg_curves: dict[tuple[str, str], StintCurve] | None = None,
    fuel_s_per_lap: float | dict[str, float] = FUEL_EFFECT_S_PER_LAP,
    pit_shift_s: float = 0.0,
    pit_race_effect_sd: float = 0.0,
    pit_team_offsets: dict[str, float] | None = None,
    sc_retirement_prob: float = 0.0,
    traffic: TrafficModel | None = None,
) -> SimulationOutput:
    """Roda `n_rollouts` corridas a partir de `state` até a última volta.

    `source` permite reutilizar as mesmas realizações entre estratégias; se for
    omitido, é criado a partir de `seed` (e de `noise`, se houver). `stop_lap`
    interrompe a simulação em uma volta intermediária (usado pelo MPC).
    `sc_plan` adiciona SC/VSC como evento. `calibrator` corrige os quantis do
    modelo antes da amostragem. `failure_lap_fractions` substitui a volta de
    abandono uniforme pela distribuição empírica (fração da distância da
    corrida em que os abandonos de 2023 ocorreram). `deg_curves` é a curva
    física `f(idade, composto, circuito)` somada ao nível; o modelo prevê só o
    resíduo. Sem `deg_curves` o motor cai no comportamento antigo (só nível).
    """
    import time

    start = time.perf_counter()
    if source is None:
        source = make_source(
            n_rollouts, len(state.drivers), state.laps_total,
            state.lap, seed, noise=noise,
            level_laps=level_laps_from_state(state),
        )
    end_lap = state.laps_total if stop_lap is None else int(stop_lap)
    if not (state.lap < end_lap <= state.laps_total):
        raise ValueError(f"stop_lap inválido: {stop_lap}")
    if sc_plan is not None:
        expected = (n_rollouts, state.laps_total + 1)
        shapes = (
            sc_plan.active.shape,
            sc_plan.extra_s.shape,
            sc_plan.pit_extra_s.shape,
        )
        if any(shape != expected for shape in shapes):
            raise ValueError(f"sc_plan com formas {shapes}; esperado {expected}")
    fuel_rate = (
        float(fuel_s_per_lap.get(state.circuit, fuel_s_per_lap.get("__global__", FUEL_EFFECT_S_PER_LAP)))
        if isinstance(fuel_s_per_lap, dict)
        else float(fuel_s_per_lap)
    )
    drivers = state.drivers
    names = np.array([driver.driver for driver in drivers])
    teams = np.array([driver.team for driver in drivers])
    n_drivers = len(drivers)

    compound = np.empty((n_rollouts, n_drivers), dtype=object)
    compound[:] = [driver.compound for driver in drivers]
    tyre_life = np.tile([driver.tyre_life for driver in drivers], (n_rollouts, 1)).astype(float)
    stint = np.tile([driver.stint for driver in drivers], (n_rollouts, 1)).astype(float)
    position = np.tile([driver.position for driver in drivers], (n_rollouts, 1)).astype(int)
    level = np.tile(
        [
            driver.car_level_s
            if driver.car_level_s is not None
            and np.isfinite(driver.car_level_s)
            else driver.recent_pace_s
            for driver in drivers
        ],
        (n_rollouts, 1),
    ).astype(float)
    initial = np.tile([driver.cum_time_s for driver in drivers], (n_rollouts, 1)).astype(float)

    # O erro persistente de nível do stint é **observável no corte**: o ritmo
    # recente do piloto já mostra se o modelo está otimista/pessimista para
    # aquele carro. Fixamos esse deslocamento com as últimas voltas limpas em
    # vez de sorteá-lo. Sem isso, um erro de 0,5 s/volta viraria 18 s em 37
    # voltas e o motor ficaria superdisperso. O deslocamento NÃO é atualizado
    # durante o rollout (isso reintroduziria o passeio aleatório).
    level_offset = np.zeros(n_drivers, dtype=float)
    for index, driver in enumerate(drivers):
        if deg_curves:
            age_recent = max(float(driver.tyre_life) - 1.0, 1.0)
            curve_recent = float(
                curve_values(
                    deg_curves, state.circuit, driver.compound,
                    np.array([age_recent]),
                )[0]
            )
        else:
            curve_recent = 0.0
        level_offset[index] = float(
            driver.recent_pace_s - (level[0, index] + curve_recent)
        )

    # O deslocamento acima é uma estimativa (3 voltas recentes + nível até o
    # corte), não um valor exato. Um erro de nível constante no rollout desloca
    # o tempo acumulado em (erro × voltas restantes); sorteá-lo por rollout
    # devolve a incerteza que faltava sem transformar o nível em passeio
    # aleatório (o sorteio é único por rollout).
    cumulative = initial.copy()
    active = np.ones((n_rollouts, n_drivers), dtype=bool)
    retired_lap = np.full((n_rollouts, n_drivers), -1, dtype=int)
    pit_count = np.zeros((n_rollouts, n_drivers), dtype=int)

    # Falha: a probabilidade do modelo é por corrida inteira. Como o rollout
    # começa na volta de corte, é preciso condicionar em ter sobrevivido até
    # ali: com hazard constante, P(falhar no restante | vivo no corte) =
    # 1 - (1-p)^(voltas_restantes/voltas_totais). Usar `p` diretamente no
    # restante superestimava o abandono (e alargava a cauda de posições).
    rates = np.array(
        [failure_model.probability(resolve_team_jolpica(driver.team)) for driver in drivers]
    )
    remaining_laps = state.laps_total - state.lap
    conditional_rates = conditional_failure_rate(
        rates,
        remaining_laps,
        state.laps_total,
        failure_lap_fractions=failure_lap_fractions,
        cut_lap=state.lap,
    )
    will_fail = source.failure_uniform < conditional_rates
    # A volta do abandono não é uniforme: no histórico, falhas se concentram
    # cedo e perto do fim. Usamos a distribuição empírica das frações de
    # corrida completadas no abandono, condicionada a ocorrer após o corte.
    offsets = None
    if failure_lap_fractions is not None:
        fractions = np.asarray(failure_lap_fractions, dtype=float)
        fractions = fractions[np.isfinite(fractions) & (fractions > 0)]
        if len(fractions):
            lap_when_failed = np.ceil(fractions * state.laps_total).astype(int)
            candidate = lap_when_failed - state.lap
            candidate = candidate[(candidate >= 1) & (candidate <= remaining_laps)]
            if len(candidate):
                offsets = candidate
    if offsets is None:
        fail_offset = np.minimum(
            (source.failure_lap_uniform * remaining_laps).astype(int),
            remaining_laps - 1,
        )
    else:
        index = (source.failure_lap_uniform * len(offsets)).astype(int)
        fail_offset = np.minimum(offsets[index], remaining_laps)
    fail_lap = np.where(will_fail, state.lap + fail_offset, -1)

    # O nível do carro é fixo durante todo o rollout, por construção: é a
    # mediana das primeiras voltas limpas da corrida, não uma mediana móvel.
    # Atualizá-lo com as voltas simuladas transformaria o ruído de uma volta em
    # informação sobre o nível e o tempo acumulado integraria esse passeio
    # aleatório. Como o modelo prevê o ritmo ACIMA do nível, o efeito da idade
    # do pneu entra em cada volta e a degradação acumula.
    if pit_race_effect_sd > 0.0:
        from scipy.stats import norm

        pit_race_shift = (
            norm.ppf(np.clip(source.pit_uniform[:, 0, 0], 1e-6, 1.0 - 1e-6))
            * float(pit_race_effect_sd)
        )
    else:
        pit_race_shift = np.zeros(n_rollouts, dtype=float)
    team_pit_shift = np.array(
        [pit_team_offsets.get(str(t), 0.0) if pit_team_offsets else 0.0 for t in teams],
        dtype=float,
    )

    if sc_plan is not None and sc_retirement_prob > 0.0:
        sc_active = sc_plan.active.copy()
        sc_extra = sc_plan.extra_s.copy()
        sc_pit_extra = sc_plan.pit_extra_s.copy()
        sc_full = (
            sc_plan.is_full_sc.copy()
            if sc_plan.is_full_sc is not None
            else np.zeros_like(sc_active)
        )
        pos_extra = sc_extra[sc_active & (sc_extra > 0)]
        pos_pit = sc_pit_extra[sc_active & (sc_pit_extra > 0)]
        sc_ret_extra = float(np.median(pos_extra)) if len(pos_extra) else 38.0
        sc_ret_pit = float(np.median(pos_pit)) if len(pos_pit) else 28.0
    elif sc_plan is not None:
        sc_active = sc_plan.active
        sc_extra = sc_plan.extra_s
        sc_pit_extra = sc_plan.pit_extra_s
        sc_full = sc_plan.is_full_sc
    else:
        sc_active = sc_extra = sc_pit_extra = sc_full = None

    use_matrix = (
        hasattr(lap_model, "predict_matrix")
        and hasattr(lap_model, "features")
        and hasattr(lap_model, "encode_category_values")
    )
    if use_matrix:
        feat_idx = {name: i for i, name in enumerate(lap_model.features)}
        X_buffer = np.empty((n_rollouts * n_drivers, len(lap_model.features)), dtype=np.float64)
        circuit_code = (
            float(lap_model.encode_category_values("circuit", [state.circuit])[0])
            if "circuit" in feat_idx
            else np.nan
        )
        driver_codes = (
            lap_model.encode_category_values("driver", names)
            if "driver" in feat_idx
            else None
        )
        team_codes = (
            lap_model.encode_category_values("team", teams)
            if "team" in feat_idx
            else None
        )
        compound_levels = lap_model.categories.get("compound")
        compound_code_cache: dict[str, float] = (
            {str(cat): float(idx) for idx, cat in enumerate(compound_levels)}
            if compound_levels is not None
            else {}
        )

        def _compound_code(name: str) -> float:
            key = str(name)
            if key not in compound_code_cache:
                compound_code_cache[key] = float(
                    lap_model.encode_category_values("compound", [key])[0]
                )
            return compound_code_cache[key]

        compound_codes = np.tile(
            np.array([_compound_code(driver.compound) for driver in drivers], dtype=np.float64),
            (n_rollouts, 1),
        )
    else:
        feat_idx = {}
        X_buffer = None
        circuit_code = np.nan
        driver_codes = team_codes = compound_codes = None
        _compound_code = lambda _name: np.nan  # noqa: E731

    circuit_curves = (
        {
            str(comp): curve
            for (circ, comp), curve in deg_curves.items()
            if str(circ) == str(state.circuit)
        }
        if deg_curves
        else {}
    )

    is_reactive = isinstance(policy, ReactiveRivalPolicy)
    if is_reactive:
        target_col = next(
            (i for i, d in enumerate(drivers) if d.driver == policy.target_driver),
            None,
        )
        rival_reacted = np.zeros((n_rollouts, n_drivers), dtype=bool)
        target_pitted_prev = np.zeros(n_rollouts, dtype=bool)
        target_cum_prev = np.zeros(n_rollouts, dtype=float)
        rival_cum_prev = np.zeros((n_rollouts, n_drivers), dtype=float)
    else:
        target_col = None
        rival_reacted = target_pitted_prev = target_cum_prev = rival_cum_prev = None

    for lap in range(state.lap + 1, end_lap + 1):
        rows, columns = np.nonzero(active)
        if len(rows) == 0:
            break
        count = len(rows)

        # `tyre_life` guarda as voltas já completadas no pneu atual; a idade
        # durante a volta simulada é uma a mais. Após um pit o contador volta a
        # zero, então a primeira volta do pneu novo tem idade 1.
        age = tyre_life[rows, columns] + 1
        if use_matrix and X_buffer is not None and compound_codes is not None:
            X = X_buffer[:count]
            if "compound" in feat_idx:
                X[:, feat_idx["compound"]] = compound_codes[rows, columns]
            if "circuit" in feat_idx:
                X[:, feat_idx["circuit"]] = circuit_code
            if "driver" in feat_idx and driver_codes is not None:
                X[:, feat_idx["driver"]] = driver_codes[columns]
            if "team" in feat_idx and team_codes is not None:
                X[:, feat_idx["team"]] = team_codes[columns]
            if "tyre_life" in feat_idx:
                X[:, feat_idx["tyre_life"]] = age
            if "lap_number" in feat_idx:
                X[:, feat_idx["lap_number"]] = float(lap)
            if "position" in feat_idx:
                X[:, feat_idx["position"]] = position[rows, columns]
            if "stint" in feat_idx:
                X[:, feat_idx["stint"]] = stint[rows, columns]
            if "fresh_tyre" in feat_idx:
                X[:, feat_idx["fresh_tyre"]] = (age == 1).astype(np.float64)
            if "car_level_s" in feat_idx:
                X[:, feat_idx["car_level_s"]] = level[rows, columns]
            predicted = lap_model.predict_matrix(X)
        else:
            frame = pd.DataFrame(
                {
                    "compound": compound[rows, columns],
                    "circuit": state.circuit,
                    "driver": names[columns],
                    "team": teams[columns],
                    "tyre_life": age,
                    "lap_number": lap,
                    "position": position[rows, columns],
                    "stint": stint[rows, columns],
                    "fresh_tyre": age == 1,
                    "car_level_s": level[rows, columns],
                }
            )
            predicted = lap_model.predict(frame)
        if calibrator is not None:
            predicted = calibrator.transform(predicted)
        lap_index = lap - state.lap - 1
        delta = quantile_from_uniform(
            predicted,
            lap_model.quantiles,
            source.lap_uniform[rows, columns, lap_index],
        )

        curve = np.zeros(count, dtype=float)
        if deg_curves:
            compounds = compound[rows, columns]
            matched = np.zeros(count, dtype=bool)
            for comp_name, curve_obj in circuit_curves.items():
                mask = compounds == comp_name
                if mask.any():
                    curve[mask] = curve_obj.predict(age[mask])
                    matched |= mask
            if not matched.all():
                for value in np.unique(compounds[~matched]):
                    mask = compounds == value
                    curve[mask] = curve_values(
                        deg_curves, state.circuit, str(value), age[mask]
                    )

        offset = level_offset[columns]
        if source.level_error is not None:
            offset = offset + source.level_error[rows, columns]
        corrected = level[rows, columns] + offset + curve + delta
        actual = corrected - fuel_rate * (lap - 1)

        if sc_active is None:
            sc_today = np.zeros(count, dtype=bool)
            sc_extra_today = np.zeros(count, dtype=float)
        else:
            sc_today = sc_active[rows, lap]
            sc_extra_today = sc_extra[rows, lap]

        if isinstance(policy, ReplayPolicy):
            plan_for_lap = [driver.pit_plan.get(lap) for driver in drivers]
            if any(c is not None for c in plan_for_lap):
                pit_driver_mask = np.array([c is not None for c in plan_for_lap], dtype=bool)
                pit_mask = pit_driver_mask[columns]
                new_compounds = np.array(plan_for_lap, dtype=object)[columns]
            else:
                pit_mask = np.zeros(count, dtype=bool)
                new_compounds = None
        elif isinstance(policy, AgePolicy):
            pit_mask, new_compounds = policy.compounds_after_pit(
                compound[rows, columns],
                age,
                lap,
                laps_total=state.laps_total,
            )
        elif is_reactive and rival_reacted is not None:
            plan_for_lap = [driver.pit_plan.get(lap) for driver in drivers]
            if any(c is not None for c in plan_for_lap):
                pit_driver_mask = np.array([c is not None for c in plan_for_lap], dtype=bool)
                pit_mask = pit_driver_mask[columns] & ~rival_reacted[rows, columns]
                new_compounds = np.where(
                    pit_mask,
                    np.array(plan_for_lap, dtype=object)[columns],
                    None,
                )
            else:
                pit_mask = np.zeros(count, dtype=bool)
                new_compounds = np.full(count, None, dtype=object)

            if (state.laps_total - lap) >= policy.min_laps_remaining:
                # 1. Reação a SC/VSC
                sc_eligible = sc_today & ~pit_mask & ~rival_reacted[rows, columns]
                if target_col is not None:
                    sc_eligible &= columns != target_col
                if sc_eligible.any():
                    for pos_idx in np.nonzero(sc_eligible)[0]:
                        r = int(rows[pos_idx])
                        c = int(columns[pos_idx])
                        comp_now = str(compound[r, c])
                        thresh = policy.threshold_for(comp_now, policy.sc_tyre_fraction)
                        if age[pos_idx] >= thresh:
                            nxt = policy.next_compound(
                                drivers[c], comp_now, lap, int(stint[r, c])
                            )
                            if nxt is not None:
                                pit_mask[pos_idx] = True
                                new_compounds[pos_idx] = nxt
                                rival_reacted[r, c] = True

                # 2. Defesa de undercut na volta seguinte à parada do piloto-alvo
                if (
                    target_col is not None
                    and target_pitted_prev is not None
                    and target_cum_prev is not None
                    and rival_cum_prev is not None
                    and target_pitted_prev.any()
                ):
                    uc_eligible = (
                        target_pitted_prev[rows]
                        & ~sc_today
                        & ~pit_mask
                        & ~rival_reacted[rows, columns]
                        & (columns != target_col)
                    )
                    if uc_eligible.any():
                        gaps = target_cum_prev[rows] - rival_cum_prev[rows, columns]
                        uc_eligible &= (gaps > 0.0) & (gaps <= policy.undercut_gap_s)
                        for pos_idx in np.nonzero(uc_eligible)[0]:
                            r = int(rows[pos_idx])
                            c = int(columns[pos_idx])
                            comp_now = str(compound[r, c])
                            thresh = policy.threshold_for(
                                comp_now, policy.undercut_tyre_fraction
                            )
                            if age[pos_idx] >= thresh:
                                nxt = policy.next_compound(
                                    drivers[c], comp_now, lap, int(stint[r, c])
                                )
                                if nxt is not None:
                                    pit_mask[pos_idx] = True
                                    new_compounds[pos_idx] = nxt
                                    rival_reacted[r, c] = True

            if (
                target_col is not None
                and target_pitted_prev is not None
                and target_cum_prev is not None
                and rival_cum_prev is not None
            ):
                rival_cum_prev[:] = cumulative
                target_cum_prev[:] = cumulative[:, target_col]
                target_pitted_prev[:] = False
                target_pit_rows = rows[(columns == target_col) & pit_mask]
                if len(target_pit_rows):
                    target_pitted_prev[target_pit_rows] = True
        else:
            new_compounds = np.array(
                [
                    policy.compound_after_pit(
                        drivers[column], lap, tyre_life=float(age[pos])
                    )
                    for pos, column in enumerate(columns)
                ],
                dtype=object,
            )
            pit_mask = np.array([c is not None for c in new_compounds], dtype=bool)
        if pit_mask.any():
            fit = pit_fits.get(
                state.pit_circuit_id, pit_fits.get(state.circuit)
            )
            if fit is None:
                raise KeyError(
                    f"sem modelo de pit para {state.pit_circuit_id}/{state.circuit}"
                )
            green_pit = pit_mask & ~sc_today
            if green_pit.any():
                stop_idx = np.minimum(
                    pit_count[rows[green_pit], columns[green_pit]],
                    source.pit_uniform.shape[2] - 1,
                )
                actual[green_pit] += (
                    fit.ppf(
                        source.pit_uniform[
                            rows[green_pit], columns[green_pit], stop_idx
                        ]
                    )
                    + float(pit_shift_s)
                    + pit_race_shift[rows[green_pit]]
                    + team_pit_shift[columns[green_pit]]
                )
            sc_pit = pit_mask & sc_today
            if sc_pit.any():
                # Sob SC/VSC, o custo é medido diretamente das voltas de pit
                # históricas sob SC, não da duração da pit lane em verde.
                actual[sc_pit] += sc_pit_extra[rows[sc_pit], lap]

        # Sob SC, quem não para paga a volta lenta. Quem para troca esse extra
        # pelo custo de pit sob SC; é isso que torna o pit sob SC mais barato.
        if sc_active is not None:
            slow = sc_today & ~pit_mask
            actual[slow] += sc_extra_today[slow]

        if traffic is not None and n_drivers >= 2:
            prev_masked = np.where(active, cumulative, np.inf)
            prev_order = np.argsort(prev_masked, axis=1)
            prev_sorted_cum = np.take_along_axis(prev_masked, prev_order, axis=1)
            prev_gaps_sorted = np.full_like(prev_sorted_cum, np.inf)
            both_finite = np.isfinite(prev_sorted_cum[:, 1:]) & np.isfinite(prev_sorted_cum[:, :-1])
            with np.errstate(invalid="ignore"):
                raw_diffs = prev_sorted_cum[:, 1:] - prev_sorted_cum[:, :-1]
            prev_gaps_sorted[:, 1:] = np.where(both_finite, raw_diffs, np.inf)
            prev_gap_ahead = np.empty_like(prev_gaps_sorted)
            np.put_along_axis(prev_gap_ahead, prev_order, prev_gaps_sorted, axis=1)
            in_dirty_air = (
                (~sc_today)
                & (~pit_mask)
                & (prev_gap_ahead[rows, columns] > 0.0)
                & (prev_gap_ahead[rows, columns] < traffic.threshold_s)
            )
            if in_dirty_air.any():
                actual[in_dirty_air] += traffic.dirty_air_penalty_s
        else:
            prev_order = prev_gap_ahead = None

        cumulative[rows, columns] += actual

        if traffic is not None and n_drivers >= 2 and prev_order is not None and prev_gap_ahead is not None:
            pitted_matrix = np.zeros((n_rollouts, n_drivers), dtype=bool)
            if pit_mask.any():
                pitted_matrix[rows[pit_mask], columns[pit_mask]] = True
            sc_row_mask = (
                sc_active[:, lap]
                if sc_active is not None
                else np.zeros(n_rollouts, dtype=bool)
            )
            _resolve_overtakes(
                cumulative,
                active,
                pitted_matrix,
                prev_order,
                prev_gap_ahead,
                compound,
                sc_row_mask,
                traffic,
                traffic.margin_for_circuit(state.circuit),
            )

        tyre_life[rows, columns] += 1
        if pit_mask.any() and new_compounds is not None:
            pit_rows, pit_columns = rows[pit_mask], columns[pit_mask]
            tyre_life[pit_rows, pit_columns] = 0
            stint[pit_rows, pit_columns] += 1
            pit_count[pit_rows, pit_columns] += 1
            pit_new = new_compounds[pit_mask]
            compound[pit_rows, pit_columns] = pit_new
            if compound_codes is not None:
                for comp_val in set(pit_new):
                    c_mask = pit_new == comp_val
                    compound_codes[pit_rows[c_mask], pit_columns[c_mask]] = _compound_code(
                        str(comp_val)
                    )

        retired_now = active & (fail_lap == lap)
        retired_lap[retired_now] = lap
        active[retired_now] = False

        if sc_active is not None and sc_retirement_prob > 0.0 and lap < end_lap:
            ret_rows = np.nonzero(retired_now.any(axis=1))[0]
            for r in ret_rows:
                if not sc_active[r, lap + 1]:
                    u_ret = float(
                        source.lap_uniform[r, 0, min(lap_index, source.lap_uniform.shape[2] - 1)]
                    )
                    if u_ret < sc_retirement_prob:
                        end_sc = min(end_lap, lap + 3)
                        sc_active[r, lap + 1 : end_sc + 1] = True
                        sc_full[r, lap + 1 : end_sc + 1] = True
                        sc_extra[r, lap + 1 : end_sc + 1] = sc_ret_extra
                        sc_pit_extra[r, lap + 1 : end_sc + 1] = sc_ret_pit

        if sc_active is not None and sc_full is not None:
            sc_ending = sc_active[:, lap] & sc_full[:, lap]
            if lap < end_lap:
                sc_ending = sc_ending & ~sc_active[:, lap + 1]
            if sc_ending.any():
                _compress_pack(cumulative, active, sc_ending, max_gap_s=1.0)

        _update_positions(cumulative, active, position)

    order = np.lexsort((cumulative, -retired_lap, ~active), axis=1)
    final_position = np.empty_like(order)
    np.put_along_axis(
        final_position,
        order,
        np.broadcast_to(np.arange(1, n_drivers + 1), (n_rollouts, n_drivers)),
        axis=1,
    )

    return SimulationOutput(
        drivers=names.tolist(),
        final_position=final_position,
        cumulative_time_s=cumulative,
        retired_lap=retired_lap,
        n_rollouts=n_rollouts,
        runtime_s=time.perf_counter() - start,
    )
