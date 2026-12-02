# Notas de dados

Registro das decisões de fonte, cobertura e limitações — exigido pelo README
("Fontes de dados" e Fase 1 do roteiro). Atualizar sempre que a fonte ou o
escopo mudar.

## Fonte de dados: FastF1 → OpenF1 (revisado em 2026-11-27)

O README previa FastF1 como fonte principal e jolpica-f1 como fallback. Na
validação de acesso (Fase 1) o FastF1 falhou:

- `https://livetiming.formula1.com/static/...` responde **HTTP 401**
  (a API de livetiming passou a exigir autenticação de conta F1);
- o mirror `livetiming-mirror.fastf1.dev` responde **HTTP 404**;
- `session.load(laps=True)` termina em `DataNotLoadedError`.

Fonte em uso: **OpenF1** (`https://api.openf1.org/v1`), sem autenticação.
Fornece tempo de volta, composto e idade do pneu (via `stints`), posição,
pit stops e mensagens de race control (SC/VSC/bandeira).

- Cache obrigatório em `data/raw/openf1/*.parquet` (um arquivo por requisição).
- Limite de requisições: o cliente espera e repete em HTTP 429 (`src/data/openf1.py`).
- O backend FastF1 continua em `src/data/ingest.py` e volta a funcionar se as
  variáveis `F1_USERNAME` / `F1_PASSWORD` estiverem configuradas.
- jolpica-f1 foi testada e responde (voltas e pit stops), mas não tem composto
  de pneu — não serve para o modelo de degradação. **É a fonte do Nível 2**
  (pit stops e abandonos), onde o OpenF1 não atende (ver abaixo).

## Fonte do Nível 2: Jolpica/Ergast (revisado em 2026-11-27)

Em 2026-11-27 o OpenF1 passou a responder **HTTP 401** a consultas históricas
enquanto havia sessão ao vivo:

> "Live F1 session in progress. Global API access (including past sessions) is
> restricted to authenticated users until the session ends."

O cache já baixado de voltas/posições/race control continua válido, mas não há
cache de `pit` e o endpoint não pôde ser consultado. Para o Nível 2 usamos o
**Jolpica/Ergast** (`https://api.jolpi.ca/ergast/f1`), sem autenticação:

- `pitstops`: duração de cada parada, disponível desde 2012;
- `results`: status final de cada piloto, que define abandono em pista.

Semântica: `duration` é o **tempo total na pit lane** (entrada + parada +
saída), não o tempo parado no box. Essa é a distribuição do Nível 2; o motor
usa a perda em pista medida separadamente (entrada+saída − 2 voltas limpas).
Valores no formato `mm:ss.sss` são convertidos para segundos. Cache em
`data/raw/jolpica/*.json`.

Equipes renomeadas são normalizadas (`alphatauri` → `rb`, `alfa` → `sauber`).
Abandono = `positionText == "R"`; quem não largou (`W`) sai do denominador e
desclassificação não conta como falha.

## Cobertura verificada (sessões de corrida)

| Temporada | Corridas no OpenF1 | Uso no projeto |
|---|---|---|
| 2022 | 0 | indisponível |
| 2023 | 23 | treino |
| 2024 | 24 | validação |
| 2025 | 24 | teste (uso único) |
| 2026 | 25 | estresse (distribution shift) |

**Desvio do README:** a divisão previa treino em 2022+2023, mas o OpenF1 começa
em 2023. O treino efetivo é **2023** (ver `src/config.py`, `SPLITS`).

Outras lacunas de cobertura:

- **2026 Sakhir**: sem voltas no OpenF1 na data da verificação → descartado.
- **Duração de pit stop**: o endpoint `pit` do OpenF1 não tem dados de 2023.
  O Nível 2 usa o Jolpica, que tem 2023 em diante, então treino (2023) e
  validação (2024) são respeitados. Cobertura nos 3 circuitos: 117 paradas em
  2023 (50 Sakhir, 43 Catalunya, 24 Silverstone) e 130 em 2024.
- **Abandonos**: Jolpica tem todas as etapas; o modelo é ajustado nas 23 etapas
  de 2023 (435 largadas) e validado só nos 3 circuitos de 2024 (59 largadas).

## Circuitos do escopo

- Escopo inicial: `Sakhir`, `Catalunya`, `Silverstone` (3 circuitos, 12.229 voltas).
- Ampliação concluída (Fase 4 do `ROTEIRO_IMPLEMENTACAO.md`): **6 circuitos** (`Sakhir`, `Catalunya`, `Silverstone`, `Jeddah`, `Monza`, `Spielberg`), temporadas 2023–2026 (`24.167` voltas em `data/processed/laps.parquet`; 2026 sem Sakhir e sem Jeddah), com `data/SNAPSHOT.json` e `outputs/` regenerados para o conjunto ampliado.

## Limitações da fonte que viraram filtros

- OpenF1 não tem coluna de volta invalidada (`Deleted`) nem de qualidade
  (`IsAccurate`). No lugar delas: descarte de voltas acima de **107% da melhor
  volta da corrida** (`MAX_LAP_TIME_RATIO`), além de pit in/out, SC/VSC e volta
  de largada.
- Status de pista é **derivado** das mensagens de race control
  (`track_status_by_lap`): SC e VSC por janela de voltas; bandeira vermelha
  marca apenas a volta da mensagem. **Amarelas setoriais são ignoradas** —
  limitação declarada.
- Sem telemetria e sem clima; clima fica para o Nível 5.

## Decisões numéricas documentadas

- **Combustível**: 0,03 s/kg × 1,8 kg/volta = **0,054 s/volta**, somado
  proporcionalmente às voltas já completadas (normaliza para "tanque cheio").
  Calibrar em 2024 e reportar o valor final.
- **Baseline de degradação**: polinômio de grau 2 por (temporada, corrida,
  composto) com offsets por piloto (ritmo-base diferente entre carros).

## Estado do Nível 1a (treino 2023)

`outputs/degradation_summary.csv` e `outputs/degradation_fit.png`.
8 grupos ajustados; todos com degradação positiva; R² entre 0,51 e 0,73;
RMSE entre 0,35 s e 0,46 s.

## Estado do Nível 2 (treino 2023, validação 2024)

`outputs/pitstop_*.csv/png` e `outputs/failure_*.csv/png`.

- **Pit stop**: log-normal deslocada por circuito (a log-logística foi testada
  e rejeitada no próprio treino). A distribuição de 2023 não passa no KS de
  2024 nos três circuitos (p ≤ 0,0035): a frequência de paradas lentas varia
  muito de uma corrida para outra. Média simulada fica a 0,3–0,6 s da
  observada. Limitação declarada, não escondida.
- **Perda de pit em pista**: medida como entrada + saída − 2 voltas limpas, só
  em verde (`outputs/pitloss_*.csv`). Média 2023: Sakhir 26,8 s, Catalunya
  24,3 s, Silverstone 25,3 s (fallback agregado, 12 pits verdes). Em 2024, as
  médias observadas são 27,9/22,9/26,0 s; o KS rejeita Sakhir (p=0,009) e
  Catalunya (p=0,001) e não rejeita Silverstone (p=0,086). O simulador usa essa
  perda, não a duração total na pit lane.
- **Falhas**: taxa de abandono de 10,3% em 2023 (45/435) contra 1,7% em 2024
  (1/59 nas etapas do escopo). O posterior de 2023 superestima 2024, e o Brier
  (0,025) fica levemente pior que o da taxa constante (0,024). As checagens
  preditivas por equipe não rejeitam (p ≥ 0,75), porque os intervalos são
  largos com 5–6 largadas por equipe. Esse contraste é um resultado a
  discutir: taxa de falha não é estável entre temporadas.

## Estado do Nível 3 (motor de Monte Carlo)

`outputs/level3_*.csv/parquet/png` e `level3_validation_multi.*`. Estado
inicial: **Sakhir 2024, volta 20 de 57** (20 pilotos ativos, pista seca).
Política fixa: replay dos pits observados.

- **Correção do passeio aleatório (2026-11-27).** A âncora `recent_pace_s` era
  atualizada com a mediana das voltas amostradas; o ruído de uma volta virava
  informação sobre o nível do carro e o nível difundia. A âncora agora é um
  estado latente do stint atual no corte e **não** é atualizada durante o
  rollout. Curva sd × horizonte (4/8/16/28/37 voltas): 1,44/2,68/5,07/8,59/
  11,54 s — cresce um pouco mais rápido que √n, como esperado com φ = 0,75;
  antes era 1,7/3,8/8,5/17,4/25,5 s.
- Tempo de volta: XGBoost quantílico + amostragem da função quantílica +
  correção de combustível. O ritmo do stint atual evita congelar a mediana
  global, que logo após um pit ainda carrega o composto antigo.
- Pit stop: perda em pista medida com entrada+saída menos duas voltas limpas
  (`src/models/pitloss.py`), não o tempo total na pit lane.
- Falhas: Beta-Binomial de 2023, agora condicionada em sobreviver até o corte:
  P(falhar no restante | vivo) = 1 − (1−p)^(voltas restantes/total). O P(DNF)
  cai para 4–11%, ainda acima do zero observado em Sakhir 2024.
- **Sem modelo de ultrapassagem/tráfego**: a posição final é o ranking do tempo
  acumulado. Um carro preso atrás não perde tempo por isso.
- Resultado (10.000 rollouts, motor atual): P(vencer VER) = 0,895; cobertura
  do IC 95% = 100% neste estado; tempo restante do vencedor 3.549,3 ± 13,7 s
  contra 3.544,7 s reais (viés +4,6 s; era −13 s e −33 s antes da correção). A
  curva medida é +0,087 s/volta em Sakhir HARD. LEC é 4,99º simulado contra 4º
  real e RUS 6,85º contra 5º.
- **Volta de abandono:** distribuição empírica das frações de corrida
  completadas nos abandonos de 2023 (Jolpica), condicionada a ocorrer após o
  corte. Substitui a volta uniforme; P(DNF) 4,4–10,5%.
- **Leave-one-race-out (2023–2025, 9 corridas × 3 cortes, 300 rollouts):**
  RPS 1,806 e cobertura 81,2% com piloto/equipe; 1,818 e 81,2% sem as duas
  colunas. Por temporada: 2023 2,015; 2024 1,418; 2025 2,320 (completo). O
  viés agregado é ~0 por construção; por faixa, +1,9 no grupo 1–3 e −3,7 no
  16–20, com cobertura 85/87/83/65%.

## Estado do Nível 4 (comparação de estratégias, sem SC)

`outputs/level4_*.csv/png`. Estado: Sakhir 2024, volta 20; rivais scriptados no
plano observado; common random numbers. **Alvo principal: ZHO (P11)**, porque
com VER os pontos saturam e nenhuma estratégia se distingue.

- **Suporte de pneu (2023, Sakhir):** HARD máximo 28 (p95 23); SOFT máximo 24
  (p95 18). Continuar (48 voltas) e pit muito tardio ficam fora; o MPC marca
  essas ações como não elegíveis.
- **Grade fixa** (1.000 rollouts): para ZHO, melhor suportada 35 HARD —
  posição 11,18, 1,20 ponto esperado; continuar: 12,86 e 0,36 pt. 35 HARD vs
  30 HARD é indistinguível ([−0,139, +0,036]), mas HARD 35 (11,18) separa de
  SOFT 35 (12,07; Δ 0,89 posição). Para VER, 35 HARD: 1,866 e 23,59 pts
  (Δ vs 30 HARD −0,045 [−0,097, +0,010]); os pontos saturam.
- **Contrafactuais** (±2 voltas, 2.000 rollouts): atrasar o pit em 2 voltas é
  significativamente melhor para VER (−0,046 [−0,078, −0,018]) e PER (−0,114
  [−0,161, −0,065]); adiantar não é. Mostra que o modelo prefere stint final
  mais curto (pit loss domina, sem cliff de degradação).
- **MPC de horizonte deslizante** (1.000 rollouts/ação): reavalia de 21 a 36,
  com continuar, parar agora, +5, +10 e **ficar até a volta X** (X = pit
  observado, ou `--stay-until`). Compara as duas melhores ações **elegíveis**
  com IC pareado. Nenhuma ação "parar na volta seguinte" vence a segunda com
  95%; no fim, pit 37 vs 41 dá 0,09 [−0,07, +0,24], **indistinguível**. O MPC
  declara indiferença em vez de recomendar. `sem_acao_elegivel` continua para
  quando nenhuma ação couber no suporte.
- Limitações: rivais sem reação/undercut, sem tráfego/ultrapassagem, sem SC;
  ranking condicional ao modelo (treinado em 2023+2024 no refit do protocolo).

## Estado do Nível 4b (SC/VSC)

`outputs/sc_*.csv/png` e `outputs/level4b_*.csv/png`. O escopo tem **2 eventos
em 2023** (Sakhir, VSC de 2 voltas; Silverstone, SC de 6 voltas) e **0 em 2024**.
2025/2026 não entram no ajuste nem na avaliação.

- Um hazard por circuito não é identificável com 1 corrida por circuito, mas
  o agregado é: `scripts/16_sc_global.py` usa race control de **todas as
  corridas de 2023–2025** (70 corridas, 69 eventos, 3.866 voltas verdes) e
  estima **0,0180/volta**. Duração e extra continuam por circuito, porque
  dependem de dados de volta só disponíveis nos três circuitos. O modelo segue
  um hazard Beta-Binomial agregado, não um classificador supervisionado.
- Duração: [2] em Sakhir, [6] em Silverstone; fallback [2,6] em Catalunya.
  Extra mediano: 0,5 s (Sakhir), 47,6 s (Silverstone), 38,6 s (fallback). Custo
  de pit sob SC: 4,1 s (Sakhir/VSC) e 30,6 s (Silverstone/SC).
- **Calibração:** o modelo prevê 57–70% de chance de pelo menos um SC por
  corrida; 2023 teve 2/3 e 2024, **0/3**. Com o hazard agregado, P(0/3) =
  **0,042**, que rejeita o modelo a 5% *para essas três corridas*. 2024 teve
  1,27%/volta no calendário inteiro, abaixo de 1,80% do agregado; 3 corridas
  não são amostra para rejeitar o hazard global. Registrar como limitação do
  recorte, não como validação.
- **Comparação com SC** (1.000 rollouts, CRN, suporte de pneu): melhor
  suportada é 35 HARD, 1,888; pontos 23,46; pódio 0,951; Δ −0,058 [−0,107,
  −0,002] vs. 30 HARD. É a única ação suportada com IC excluindo zero, mas o
  efeito é de 0,058 posição e o modelo de SC é frágil; não vender como
  recomendação. Replay 1,944/23,10; continuar (fora do suporte) 1,885/23,38. A
  ação de 25 SOFT não existe no suporte.
- Contrafactuais com SC: VER +2 (39) = −0,025 [−0,057, +0,004], indistinguível;
  PER +2 (38) = −0,075 [−0,128, −0,023], significativo. Atrasar o pit continua
  ajudando, como sem SC.
- MPC com SC (400 rollouts/ação, pontos): na volta 21, continuar, parar agora
  e +5 estão fora do suporte; +10 (pit na 31) vence ficar até 37 por 0,24
  [0,06, 0,43], então o MPC aguarda. Na volta 35, parar agora (pit na 36)
  vence por 0,34 [0,07, 0,62] e o MPC recomenda parar na 36.
- Limitações: sem recompressão de gaps, sem reação dos rivais; extra/custo de
  pit vêm de um evento por circuito. Não vender como validação do SC.

## Correção da degradação, calibração, pódio e protocolo final (2026-11-30)

- **Correção da degradação (v4):** alvo antigo (`recent_pace_delta_s`) cancelava
  a piora do pneu. Agora o tempo é `nível do carro + curva(idade, composto,
  circuito) + resíduo do ML − combustível`. A curva é ajustada só no treino
  (efeitos fixos de stint); o nível é a mediana de corrigido − curva em todas
  as voltas limpas até o corte; o erro persistente do stint é fixado no corte
  com o ritmo recente (congelado). Ritmo corrigido: 96,60 → 97,89 s da idade
  ~5 para ~22 (+0,076 s/volta; na v4 era 96,15 → 97,34).
- **Curva de degradação (grau 1):** a quadrática achatava além do suporte.
  Em Sakhir HARD a inclinação caía de 0,087 s/volta (dentro do stint) para
  0,064 na idade 28 e 0,046 na 40; em SOFT, 0,122 → 0,097 → 0,080. Grau 1 e
  grau 2 empatam fora da amostra, então a curva passou a ser linear e
  extrapola com a inclinação do limite. `outputs/stint_curve_diagnostics.csv`
  guarda as inclinações.
- **Calibração e ruído** (`scripts/12`): recalibração de quantis **removida**
  (era quase identidade e piorava 2025/2026). Ruído: comum 47,1%, nível 0%
  (fixado no corte), AR(1) 37,9%, idiossincrático 14,9%, φ = 0,75, acf1 0,54.
  A ACF usa lags 1–3 e agrupa por temporada (antes o shift atravessava
  corridas e dava φ = 0,26). `level_sd` guarda só a parte persistente (0,268);
  o total medido (0,304) já incluía a amostragem (0,144), que era somada de
  novo. O motor usa o `level_laps_n` de cada piloto.
- **Calibração por grupo** (`scripts/10`): o fundo (largada 16–20) tem 0,10–0,12
  de P(top 10) prevista contra 0 observada, e cobertura 78–83%; o topo (1–5)
  tem 0,92 prevista contra 0,96 observada. O erro é compressão do pelotão, não
  largura de intervalo.
- **Viés por subgrupo** (`scripts/15`, LORO 2023–2025, replay completo):
  +1,9 posição no grupo 1–3 e −3,7 no 16–20; cobertura 85/87/83/65%. O viés
  agregado é ~0 por construção e não deve ser reportado sozinho.
- **Baselines de pódio** (`scripts/13`, Brier em 2024): taxa-base 0,1301;
  persistência 0,0790; logístico 0,0587; **simulador replay 0,0584** (log
  loss 0,1837); π_b 0,0603. Empate técnico com o logístico, à frente da
  persistência; o valor do simulador é contrafactual.
- **Protocolo final** (`scripts/14`, 500 rollouts/estado): v3 consumiu 2025
  antes da correção (RPS 1,941/1,950; cobertura 66%/65%). Na v4, 2025 é
  **reutilizado** (RPS 2,192/2,206; cobertura 60%/59%) e 2026 é o **teste
  limpo** (RPS 1,176/1,170; cobertura 83%/78%). Não há melhora uniforme; a
  cobertura de posição segue abaixo de 95% por falta de estratégia/SC/incidentes
  no replay. `final_protocol.json` guarda as duas execuções com versão e status.
- **Nível 4:** HARD e SOFT se separam. Para ZHO (P11): 35 HARD 11,18 e
  1,20 pt contra 12,86 e 0,36 de continuar; 35 HARD vs 30 HARD é
  indistinguível. Para VER os pontos saturam. O MPC reavalia a cada volta e
  compara as duas melhores ações elegíveis; nenhuma vitória é significativa,
  então ele declara "indistinguível" (pit 37 vs 41: 0,09 [−0,07, +0,24]).
  `sem_acao_elegivel` continua para os casos sem ação no suporte.
- **Protocolo final:** os números de `scripts/14` são da v4, anteriores a estas
  correções. Como 2025 e 2026 já tinham sido vistos, eles são desenvolvimento;
  o resultado principal passa a ser o LORO (`scripts/15`).

## Snapshot e validações adicionais da rodada final (2026-11-30)

- **Snapshot congelado:** `data/SNAPSHOT.json` gerado por `scripts/17_snapshot_and_loco.py`
  com hash do dataset processado (`data/processed/laps.parquet`) e manifesto dos arquivos raw.
- **LORO aninhado com recalibração conformal (`scripts/15_crossval_racewise.py`):**
  corridas mistas (`INTERMEDIATE`/`WET`: Silverstone 2024 e 2025) excluídas das métricas secas;
  `completo, replay` atinge RPS **1,829** e `coverage_95_conformal = 0,956` (`coverage_95 = 0,872`).
- **Generalização por circuito (`outputs/loco_circuit_generalization.csv`)** e **backtest causal
  E5 (`outputs/causal_backtest_summary.csv`)**: 32 pares em 2024 (r = 0,7378 em companheiros,
  n=20; r = 0,6941 em estado semelhante, n=12).
- **Sensibilidade (`scripts/19_sensitivity.py`, `outputs/level4_sensitivity.csv`):**
  conclusão de estratégia (`parar_35_hard`) estável sob ±0,02 s/volta no combustível e ±3 s no pit.
