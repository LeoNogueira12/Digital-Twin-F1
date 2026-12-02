# Simulador Probabilístico de Estratégia de Corrida na Fórmula 1

Sistema completo de modelagem probabilística, simulação de Monte Carlo volta a volta e avaliação contrafactual de estratégias de pit stop na Fórmula 1, desenvolvido para a disciplina de **Tópicos Avançados em Inteligência Artificial**.

O projeto integra ingestão e cache de dados reais (2023–2026), modelos físicos e de aprendizado de máquina para ritmo e degradação de pneus, modelagem estatística de pit stops, abandonos e Safety Car/VSC, um motor de Monte Carlo com estrutura de ruído calibrada e otimização de estratégias via MPC (Model Predictive Control) em malha aberta.

---

## Sumário

- [Visão Geral da Arquitetura](#visão-geral-da-arquitetura)
- [Fontes de Dados e Escopo](#fontes-de-dados-e-escopo)
- [Instalação e Configuração](#instalação-e-configuração)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Pipeline de Execução](#pipeline-de-execução)
- [Comandos do Makefile](#comandos-do-makefile)
- [Principais Resultados](#principais-resultados)
- [Testes Automatizados](#testes-automatizados)
- [Limitações Conhecidas](#limitações-conhecidas)

---

## Visão Geral da Arquitetura

O sistema é organizado em níveis incrementais de modelagem e validação:

1. **Nível 1a — Degradação de Pneus (`src/models/degradation.py`)**:
   - Normalização do efeito de combustível (`0,03 s/kg × 1,8 kg/volta = 0,054 s/volta`).
   - Baseline polinomial de grau 2 e curvas lineares de stint (`STINT_CURVE_DEGREE = 1`) por circuito e composto, com efeitos fixos de stint para evitar achatamento fora do suporte observado.
2. **Nível 1b — Modelo Probabilístico de Tempo de Volta (`src/models/lap_time.py`)**:
   - Regressão quantílica com **XGBoost** (`quantis 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95`) prevendo o resíduo de ritmo acima do nível fixo do carro e da curva de degradação.
   - Usa exclusivamente features disponíveis no estado $S_t$ até a volta de corte (sem vazamento do futuro).
3. **Nível 2 — Pit Stops e Abandonos (`src/models/pitstop.py`, `src/models/pitloss.py`, `src/models/failures.py`)**:
   - Duração de pit stop modelada por distribuição **log-normal deslocada** por circuito (com fallback agregado quando há menos de 20 amostras).
   - Perda efetiva de pit em pista medida sob bandeira verde (`entrada + saída − 2 voltas limpas`).
   - Probabilidade de abandono (DNF) via modelo **Beta-Binomial** hierárquico por equipe, condicionada à sobrevivência até a volta de corte, com volta de abandono amostrada da distribuição empírica de frações de corrida completadas.
4. **Nível 3 — Motor de Monte Carlo (`src/simulation/engine.py`, `src/simulation/noise.py`)**:
   - Simulação volta a volta de todos os pilotos ativos a partir de uma volta de corte até a bandeirada.
   - Estrutura de ruído decomposta em componente comum da corrida, processo **AR(1)** ($\phi = 0{,}75$) e ruído idiossincrático, mantendo o nível do carro congelado no corte (evitando deriva de passeio aleatório).
5. **Nível 4 & 4b — Comparação de Estratégias, SC/VSC e MPC (`src/models/safety_car.py`, `src/simulation/policy.py`, `src/simulation/strategies.py`)**:
   - Avaliação de estratégias fixas e contrafactuais (±2 voltas no pit) com *Common Random Numbers* (CRN) e restrição de suporte empírico dos pneus (`src/simulation/support.py`).
   - Modelo de **Safety Car / VSC** com hazard agregado global Beta-Binomial (`0,0180/volta` em 2023–2025) e durações/custos por circuito.
   - **MPC em malha aberta** (`scripts/08_mpc.py`) reavaliando a cada volta ações elegíveis (continuar, parar agora, +5, +10, ficar até a volta X) com intervalos de confiança pareados.

---

## Fontes de Dados e Escopo

Devido a restrições de autenticação e cobertura histórica nas APIs públicas da Fórmula 1 (documentadas em [`data/NOTES.md`](data/NOTES.md)):

- **OpenF1 (`https://api.openf1.org/v1`)**: fonte principal para voltas, stints (composto e idade do pneu), pilotos, posições e mensagens de *race control* (SC/VSC/bandeiras). Cache em `data/raw/openf1/*.parquet`.
- **Jolpica/Ergast (`https://api.jolpi.ca/ergast/f1`)**: fonte para o Nível 2 (duração total na pit lane e resultados finais para identificar abandonos). Cache em `data/raw/jolpica/*.json`.
- **FastF1 (`src/data/ingest.py`)**: mantido como backend alternativo caso as variáveis `F1_USERNAME` e `F1_PASSWORD` estejam configuradas.

### Escopo e Divisão Temporal

- **Circuitos (6)**: `Sakhir`, `Catalunya`, `Silverstone`, `Jeddah`, `Monza`, `Spielberg`.
- **Dataset consolidado**: `data/processed/laps.parquet` com **24.167 voltas** (temporadas 2023–2026; 2026 sem Sakhir e Jeddah), com integridade registrada em [`data/SNAPSHOT.json`](data/SNAPSHOT.json).
- **Filtros de qualidade**: descarte da volta 1 (`MIN_LAP_NUMBER = 2`), voltas sob SC/VSC/bandeira vermelha, voltas de entrada/saída de box e voltas acima de **107%** da melhor volta da corrida (`MAX_LAP_TIME_RATIO = 1.07`).
- **Divisão (`src/config.py`)**:
  - Treino: `2023` | Validação: `2024` | Desenvolvimento/Reutilizado: `2025` e `2026`.
  - Avaliação principal sem vazamento: validação cruzada **Leave-One-Race-Out (LORO)** em 2023–2025 com recalibração conformal aninhada e validação **Leave-One-Circuit-Out (LOCO)**.

---

## Instalação e Configuração

Requer **Python 3.12+** (ambiente virtual recomendado em `.venv`).

```bash
# Clonar o repositório
git clone <url-do-repositorio>
cd topicosavancadosia

# Criar e ativar ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
```

### Dependências Principais

Listadas em [`requirements.txt`](requirements.txt):
- `fastf1>=3.3`, `pandas>=2.2`, `numpy>=1.26`, `scipy>=1.11`
- `scikit-learn>=1.4`, `xgboost>=2.0`
- `matplotlib>=3.8`, `pytest>=8.0`

---

## Estrutura do Repositório

```text
.
├── Makefile                    # Atalhos para testes e experimentos principais
├── pyproject.toml              # Configuração do pytest (pythonpath e testpaths)
├── requirements.txt            # Dependências Python
├── data/
│   ├── NOTES.md                # Registro detalhado de fontes, limitações e decisões
│   ├── SNAPSHOT.json           # Manifesto e hashes SHA-256 dos dados raw e processados
│   ├── raw/                    # Cache local (OpenF1 parquet, Jolpica json, FastF1 sqlite)
│   └── processed/              # Dataset consolidado (laps.parquet)
├── src/
│   ├── config.py               # Constantes globais, splits, circuitos e mapeamentos de equipes
│   ├── data/                   # Clientes OpenF1, Jolpica, FastF1, schema e pré-processamento
│   ├── models/                 # Degradação, XGBoost quantílico, pit stop, pit loss, falhas, SC, calibração
│   ├── simulation/             # Estado, políticas, motor Monte Carlo, ruído, suporte, tráfego e scoring
│   └── evaluation/             # Métricas (RPS, pinball, Brier), baselines de pódio e backtest causal
├── scripts/                    # Pipeline numerado de 01 a 19 (dados → modelos → validação → estratégia)
├── tests/                      # Suíte de testes unitários e invariantes de auditoria
└── outputs/                    # Tabelas (.csv/.parquet/.json) e gráficos (.png) gerados
```

---

## Pipeline de Execução

Os scripts em `scripts/` seguem a ordem lógica do projeto e salvam artefatos em `outputs/`:

| Script | Descrição |
|---|---|
| `scripts/01_validate_data.py` | Valida acesso às APIs, colunas, valores ausentes e cobertura das temporadas. |
| `scripts/02_build_dataset.py` | Baixa/lê cache e constrói `data/processed/laps.parquet` com schema único. |
| `scripts/03_fit_degradation.py` | Ajusta baseline polinomial de degradação por circuito e composto (Nível 1a). |
| `scripts/04_compare_laptime.py` | Treina e avalia XGBoost quantílico vs. baselines em `2023 → 2024` (Nível 1b). |
| `scripts/05_fit_pit_failures.py` | Ajusta modelos de duração de pit stop, perda em pista e falhas Beta-Binomial (Nível 2). |
| `scripts/06_monte_carlo.py` | Executa o motor de Monte Carlo em Sakhir 2024 com 100, 1.000 e 10.000 rollouts (Nível 3). |
| `scripts/07_strategy_comparison.py` | Compara grade de estratégias fixas e contrafactuais (±2 voltas), com ou sem `--sc`. |
| `scripts/08_mpc.py` | Executa MPC em malha aberta volta a volta comparando ações elegíveis no suporte. |
| `scripts/09_sc_model.py` | Ajusta e avalia o modelo de Safety Car / VSC por circuito (Nível 4b). |
| `scripts/10_validate_engine.py` | Validação multi-corrida em 2024 com RPS, log score, cobertura e calibração por faixa. |
| `scripts/11_variance_diagnostic.py` | Diagnóstico de crescimento da variância acumulada por horizonte de voltas. |
| `scripts/12_calibrate_engine.py` | Estima estrutura de ruído (comum, AR(1), idiossincrático) e incerteza do nível do carro. |
| `scripts/13_podium_baselines.py` | Compara `P(pódio)` do simulador contra baselines (taxa-base, persistência, logístico, GBDT). |
| `scripts/14_final_protocol.py` | Executa protocolo de avaliação em 2025 (reutilizado) e 2026 (estresse). |
| `scripts/15_crossval_racewise.py` | Validação cruzada Leave-One-Race-Out (LORO) com ablação de identidade e calibração conformal. |
| `scripts/16_sc_global.py` | Estima hazard global de SC/VSC usando todas as corridas de 2023–2025. |
| `scripts/17_snapshot_and_loco.py` | Gera `data/SNAPSHOT.json` e executa validação Leave-One-Circuit-Out (LOCO). |
| `scripts/18_causal_backtest.py` | Backtest causal comparando $\Delta$ simulado vs. $\Delta$ realizado em pares reais de pilotos. |
| `scripts/19_sensitivity.py` | Análise de sensibilidade da recomendação de estratégia (±0,02 s/volta combustível, ±3 s pit). |

---

## Comandos do Makefile

O [`Makefile`](Makefile) expõe alvos prontos usando `.venv/bin/python` e `.venv/bin/pytest`:

```bash
make test         # Executa toda a suíte de testes (pytest -q)
make calibrate    # Roda estimação da estrutura de ruído (scripts/12_calibrate_engine.py)
make crossval     # Roda validação cruzada LORO (scripts/15_crossval_racewise.py)
make sc           # Ajusta modelo de SC/VSC (scripts/09_sc_model.py)
make snapshot     # Gera snapshot dos dados e roda LOCO (scripts/17_snapshot_and_loco.py)
make podium       # Compara baselines de pódio (scripts/13_podium_baselines.py)
make causal       # Roda backtest causal (scripts/18_causal_backtest.py)
make strategy     # Compara estratégias para pilotos de pelotão intermediário (ZHO, GAS, OCO)
make mpc          # Executa MPC com Safety Car (scripts/08_mpc.py --sc)
make sensitivity  # Roda análise de sensibilidade (scripts/19_sensitivity.py)
```

---

## Principais Resultados

Valores extraídos diretamente dos artefatos em `outputs/`:

- **Previsão de Tempo de Volta (`outputs/level1b_metrics.csv`, validação 2024)**:
  - `xgboost_quantile`: MAE **0,4131 s**, RMSE **0,5723 s**, Pinball loss **0,1293 s** (superando `polinomio_baseline` com MAE 0,4690 s, `naive_ancora` com 0,4200 s e `random_forest` com 0,4211 s).
- **Validação Cruzada Leave-One-Race-Out (`outputs/crossval_racewise_summary.csv`, corridas secas)**:
  - `completo, replay`: RPS **1,671**, Log Score **2,267**, Cobertura 95% **90,2%** e Cobertura 95% Conformal **95,5%**.
  - Ablação `sem_identidade` (removendo piloto, equipe e proxy de posição): RPS **1,673**, Cobertura 95% Conformal **95,5%** — mostrando que o modelo generaliza pela dinâmica física, não apenas pela identidade do piloto.
- **Baselines de Pódio (`outputs/podium_baselines.csv`, 2024)**:
  - `simulador_replay`: Brier Score **0,0553** (IC 95%: `[0,0367, 0,0757]`), Log Loss **0,1753** — superando `taxa_base_constante` (0,1373), `persistencia_posicao` (0,0782), `classificador_logistico` (0,0681) e `gbdt_gap_tyre_team` (0,0931).
- **Backtest Causal (`outputs/causal_backtest_summary.csv`)**:
  - Correlação entre $\Delta$ simulado e $\Delta$ realizado no tempo restante: **r = 0,8512** em pares de estado semelhante ($n = 14$) e **r = 0,8090** em companheiros de equipe ($n = 21$); na posição final: **r = 0,5988** ($n = 29$) e **r = 0,6056** ($n = 37$).
- **Sensibilidade de Estratégia (`outputs/level4_sensitivity.csv`)**:
  - Para `ZHO` e `VER`, a estratégia ótima (`parar_35_hard`) permanece estável sob perturbações de `±0,02 s/volta` no efeito do combustível e `±3,0 s` no tempo de pit stop.

---

## Testes Automatizados

A suíte em `tests/` cobre pré-processamento, clientes de API, modelos de degradação/pit/falhas/SC, calibração, estrutura de ruído, métricas de avaliação, simulação, backtest causal e invariantes de auditoria (sem vazamento temporal).

Para rodar todos os testes:

```bash
.venv/bin/pytest -q
# ou
make test
```

*(Verificado: **94 testes passando**.)*

---

## Limitações Conhecidas

- **Sem modelo explícito de ultrapassagem/tráfego inter-carros**: a classificação final ordena pelo tempo acumulado; duelos roda a roda e perda aerodinâmica em ar sujo não são modelados explicitamente.
- **Sem recompressão de gaps sob Safety Car**: o evento de SC/VSC adiciona tempo e reduz o custo relativo de pit stop, mas não agrupa o pelotão atrás do carro de segurança.
- **Sem telemetria e sem clima**: corridas mistas/chuvosas (`INTERMEDIATE`/`WET`, como Silverstone 2024 e 2025) são excluídas das métricas secas na avaliação LORO.
- **Instabilidade inter-temporadas de abandonos e pit stops**: taxas de DNF (10,3% em 2023 vs. 1,7% em 2024 no recorte) e caudas de pit stops lentos variam significativamente entre temporadas e corridas.
