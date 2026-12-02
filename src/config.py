"""Configuração central: caminhos, divisão treino/validação/teste e constantes do modelo.

Toda decisão numérica que precisa aparecer no relatório fica aqui, em um único
lugar, para não ficar espalhada pelo código.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

for _directory in (RAW_DIR, PROCESSED_DIR, OUTPUT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# --- Divisão por temporada (README, decisão 5) -------------------------------
# Nunca dividir por volta ou por corrida: voltas da mesma corrida são
# correlacionadas e isso vazaria informação entre treino e teste.
# O README previa 2022+2023 no treino, mas o OpenF1 não tem 2022 (ver
# data/NOTES.md); a temporada de treino efetiva é 2023.
# 2025 foi consumido na v3/v4 e 2026 já foi avaliado; as correções desta rodada
# (curva grau 1, ruído ACF lags 1–3, level_sd, SC global) foram feitas depois de
# ver esses resultados. Portanto 2025/2026 são desenvolvimento, não teste limpo.
# O resultado principal passa a ser o leave-one-race-out em 2023–2025.
SPLITS: dict[str, tuple[int, ...]] = {
    "train": (2023,),
    "valid": (2024,),
    "test": (2025,),   # reutilizado (consumido na v3, antes da correção)
    "stress": (2026,),  # avaliado 2x; desenvolvimento, não teste limpo
}

# --- Escopo de dados (ampliado para 6 circuitos) -----------------------------
# Inclui pista urbana (Jeddah) e baixa degradação (Monza, Spielberg) além
# dos 3 circuitos iniciais (Sakhir, Catalunya, Silverstone).
# Nomes curtos usados pelo OpenF1 (`circuit_short_name`).
CIRCUITS: tuple[str, ...] = (
    "Sakhir",
    "Catalunya",
    "Silverstone",
    "Jeddah",
    "Monza",
    "Spielberg",
)

# --- Efeito do combustível (README, Nível 1) --------------------------------
# O carro fica mais leve ao longo da corrida, o que confunde o sinal de
# desgaste do pneu. Normalizamos o tempo de volta para "tanque cheio".
# 0.03 s/kg é a ordem de grandeza usual em F1; 1.8 kg/volta é o consumo médio
# típico. Ambos são calibráveis na validação (2024) e devem ser documentados.
FUEL_EFFECT_S_PER_KG = 0.03
FUEL_BURN_KG_PER_LAP = 1.8
FUEL_EFFECT_S_PER_LAP = FUEL_EFFECT_S_PER_KG * FUEL_BURN_KG_PER_LAP

# --- Filtro de voltas representativas (README, Nível 1) --------------------
# Voltas descartadas antes de ajustar qualquer modelo de ritmo.
MIN_LAP_NUMBER = 2  # volta de largada não é representativa
TRACK_STATUS_CLEAR = "1"  # 1 = bandeira verde no FastF1
# Voltas acima de 107% da melhor volta da corrida não representam ritmo
# (spin, ida à grama, tráfego pesado). O OpenF1 não marca voltas invalidadas,
# então esse filtro substitui o `Deleted` do FastF1.
MAX_LAP_TIME_RATIO = 1.07

# --- Âncora de ritmo recente (README, Nível 1b) ----------------------------
# Mediana das últimas N voltas limpas do piloto na mesma corrida, sempre
# anteriores à volta prevista. Sem isso, o modelo não sabe se o carro está
# rápido ou lento naquele fim de semana e o desvio entre temporadas domina o
# erro absoluto (ver NOTAS_RELATORIO.md, Nível 1b). É informação disponível em
# S_t, nunca do futuro.
RECENT_PACE_WINDOW = 3

# --- Baseline de degradação (README, Nível 1a) -----------------------------
POLY_DEGREE = 2  # baseline do Nível 1a: polinômio quadrático (Heilmeier et al.)
# Curva física de stint usada pelo motor. Grau 1 vence ou empata com grau 2
# fora da amostra (RMSE por composto praticamente idêntico) e não achata a
# inclinação além do suporte observado: em Sakhir HARD a quadrática caía de
# 0,087 s/volta (inclinação dentro do stint) para 0,046 na idade 40, o que
# fazia "continuar" parecer melhor do que é. Ver NOTAS_RELATORIO.md (1.3).
STINT_CURVE_DEGREE = 1

# --- XGBoost probabilístico (README, Nível 1b) -----------------------------
# Regressão quantílica em vez de média/variância: os resíduos de tempo de volta
# são assimétricos (tráfego e erros de pilotagem só pioram o tempo), então uma
# gaussiana com desvio único descreveria mal as caudas. Os quantis abaixo também
# permitem medir calibração e a largura do intervalo de 80%.
XGB_QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Grade pequena: a validação (2024) escolhe os hiperparâmetros; o teste (2025)
# continua intocado. Seleção pelo pinball loss médio, que é uma scoring rule
# própria para previsão probabilística (não escolher pelo erro pontual).
XGB_PARAM_GRID: dict[str, tuple] = {
    "max_depth": (3, 5),
    "learning_rate": (0.05, 0.1),
    "n_estimators": (300, 600),
}
XGB_FIXED_PARAMS: dict = {
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "enable_categorical": True,
    "random_state": 0,
    "n_jobs": 4,
}

# --- Pit stops e falhas (README, Nível 2) ----------------------------------
# Circuitos no vocabulário do Jolpica/Ergast (equivalente a CIRCUITS).
JOLPICA_CIRCUITS: tuple[str, ...] = (
    "bahrain",
    "catalunya",
    "silverstone",
    "jeddah",
    "monza",
    "red_bull_ring",
)
CIRCUIT_TO_JOLPICA: dict[str, str] = {
    "Sakhir": "bahrain",
    "Catalunya": "catalunya",
    "Silverstone": "silverstone",
    "Jeddah": "jeddah",
    "Monza": "monza",
    "Spielberg": "red_bull_ring",
}
# Nomes canônicos de equipe (agrupam rebrandings entre temporadas).
TEAM_CANONICAL: dict[str, str] = {
    "Red Bull Racing": "Red Bull Racing",
    "Ferrari": "Ferrari",
    "Mercedes": "Mercedes",
    "McLaren": "McLaren",
    "Aston Martin": "Aston Martin",
    "Alpine": "Alpine",
    "Williams": "Williams",
    "Haas F1 Team": "Haas F1 Team",
    "AlphaTauri": "RB",
    "RB": "RB",
    "Racing Bulls": "RB",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Audi": "Sauber",
    "Cadillac": "Cadillac",
}

# Nomes de equipe do OpenF1 (usados no modelo de tempo de volta) para os ids do
# Jolpica (usados no modelo de falhas).
TEAM_TO_JOLPICA: dict[str, str] = {
    "Red Bull Racing": "red_bull",
    "Ferrari": "ferrari",
    "Mercedes": "mercedes",
    "McLaren": "mclaren",
    "Aston Martin": "aston_martin",
    "Alpine": "alpine",
    "Williams": "williams",
    "Haas F1 Team": "haas",
    "AlphaTauri": "rb",
    "RB": "rb",
    "Racing Bulls": "rb",
    "Alfa Romeo": "sauber",
    "Kick Sauber": "sauber",
    "Audi": "sauber",
    "Cadillac": "cadillac",
}


def canonical_team(team: str) -> str:
    """Retorna o nome canônico da equipe ou falha se desconhecida."""
    if team not in TEAM_CANONICAL:
        raise ValueError(f"Equipe sem mapeamento canônico: {team!r}")
    return TEAM_CANONICAL[team]


def resolve_team_jolpica(team: str) -> str:
    """Mapeia o nome da equipe do OpenF1 para o constructor_id do Jolpica."""
    if team not in TEAM_TO_JOLPICA:
        raise ValueError(f"Equipe sem mapeamento para Jolpica: {team!r}")
    return TEAM_TO_JOLPICA[team]


# Log-normal deslocada por circuito com fallback agregado: abaixo deste número de
# paradas o ajuste por circuito não é confiável (3 parâmetros livres).
# 20 deixa Silverstone 2023 (24 paradas) com ajuste próprio; com 30 ele cairia
# no fallback sem necessidade.
PIT_MIN_SAMPLES = 20

# Beta-Binomial para falhas: força do prior informativo, em corridas-piloto
# equivalentes. Com 20, uma equipe sem histórico fica na média agregada e
# precisa de ~20 largadas para o dado dominar o prior.
FAILURE_PRIOR_STRENGTH = 20.0

# --- Incerteza das métricas -------------------------------------------------
# Bootstrap por cluster (circuito, piloto), não por volta: voltas do mesmo
# piloto na mesma corrida são correlacionadas e o intervalo por volta seria
# artificialmente estreito.
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 0
