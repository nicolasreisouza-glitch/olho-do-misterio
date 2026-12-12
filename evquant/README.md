# evquant

Sistema quantitativo +EV/CLV para apostas desportivas (stack de dados 100 % gratuita).
Projeto independente do pipeline de vídeo deste repositório.

Estado: Marco 1 completo (fundação, persistência, alinhamento as-of, risco, liquidação, CLV, feed
`mesa-feed/1`, API e Mesa v2); Marco 2 — Entrega 2A (Dixon-Coles, forças por xG, blend com o
mercado, adaptadores API-Football e soccerdata, feed `mesa-feed/2` e painel do modelo na Mesa) e
Entrega 2B (contexto do jogo, Steam/RLM, Kelly de linhas de quarto sobre a distribuição de
placares, feed `mesa-feed/3`, filtros rápidos e revisão semanal na Mesa). Orquestrador do plano
gratuito (recolha agendada → SQLite → `mesa-feed/3` ao vivo): ver
[Orquestrador](#orquestrador-plano-gratuito).

| Camada | Conteúdo |
| - | - |
| `core_contracts` | tempo UTC estrito (`timeutils`), contratos pydantic v2 congelados (`schemas`, incl. `mesa-feed/1`, `/2` e `/3`, `MatchResult`, `TeamMatchXg`, `MatchContext`, `MarketMoves`), pool logarítmico (`numeric`), `config_hash` |
| `ingestion_cache` | portas, SQLite WAL append-only, token bucket, livro de quotas, circuit breaker, TTL/planeador, `Fetcher`; adaptadores Football-Data CSV, The Odds API v4, OddsPapi v4, API-Football v3 (resultados, lesões, onzes e estatísticas de jogadores) e soccerdata/Understat (npxG) |
| `normalization_alignment` | aliases canónicos versionados (`config/aliases.example.yaml`), join as-of causal e filtro as-of genérico (`asof.filter_asof`), resultados com o mesmo `match_id` das odds |
| `modeling_calibration` | de-vig; Dixon-Coles com decaimento ξ, correção τ, L-BFGS-B com verificação de convergência e fallback determinístico (`dixon_coles`); forças casa/fora por npxG/xGOT (`xg_strength`); blend com o mercado (`market_blend`); desempenho OOS walk-forward (`walk_forward`); fadiga, viagem e ausências (`context`); Steam e proxy de RLM (`market_moves`) |
| `risk_bankroll` | Kelly em lote (`kelly`), dimensionamento sequencial face às apostas abertas (`sequential`, paridade bit a bit com `quant.js`), Kelly E[log] sobre a distribuição de liquidação nas linhas x,25/x,75 (`quarter_kelly`), liquidação com linhas de quarto, push e meios resultados (`settlement`), CLV em odd e no-vig com limites para linhas com devolução (`clv`) |
| `presentation_alerts` | `mesa-feed/1`, `/2` e `/3` em JSON e CSV com relatório de recusas e gerador a partir de CSVs históricos, com ou sem modelo e contexto (`feed`); API FastAPI (`api`) |
| `orchestration` | casca do topo: configuração e segredos (`settings`, `.env`), ciclo de recolha com sonda/calendário grátis e snapshots de odds com ritmo mensal (`collector`, planeador puro em `ingestion_cache/collection_plan`), feed ao vivo a partir do cache (`live_feed`), aliases provisórios e sugestões (`aliases`), trinco de processo único (`lock`) e CLI (`python -m evquant.orchestration`) |

Regras: nenhum dado com `effective_ts > t_decision` entra numa decisão; odds de fecho só com
`closing_ts <= kickoff`; violações levantam `CausalityViolationError` (nunca convertida em erro de
validação). Só `ingestion_cache/clock.py` lê o relógio do sistema (verificado em
`tests/test_architecture.py`). Detalhes externos não confirmados estão marcados `TODO [VERIFY]`.

Chaves de API: nunca em código nem em YAML. A casca lê-as do ambiente ou de `evquant/.env`
(ignorado pelo git; o ambiente do processo ganha) — `THE_ODDS_API_KEY`, `API_FOOTBALL_KEY`,
`ODDSPAPI_KEY` — e passa-as aos adaptadores, que as tratam como segredo
(fora de `request_key`, logs e `repr`). A resposta de `GET /v4/account` da OddsPapi contém a
chave: não a guardar em `raw_snapshots`.

```bash
pip install -e ".[dev]"
pytest
mypy --strict
ruff check . && ruff format --check .
```

## Modelo (Entrega 2A)

- **Dixon-Coles** (`dixon-coles/1`): ataque/defesa por equipa com soma zero, vantagem de casa e ρ;
  pesos `exp(−ξ·dias)` (ξ = 0,0019/dia por omissão) e ridge. Ajuste por L-BFGS-B com gradiente
  analítico; o resultado só é aceite com `success`, parâmetros finitos, ρ dentro dos limites e
  gradiente projetado < `convergence_gtol`. Se falhar, usa o último ajuste válido
  (`MODEL_FALLBACK_PREVIOUS`) ou o prior da liga (`MODEL_FALLBACK_PRIOR`), sempre com
  `MODEL_NOT_CONVERGED`. ρ é reduzido ao
  intervalo em que τ > 0 para o par (λ, μ) (`RHO_CLAMPED`). A matriz de placares soma 1 a 1e-12,
  com grelha até `MAX_GRID_GOALS = 30`; dela saem 1X2, Over/Under, handicap asiático (incl.
  linhas de quarto, com push excluído da probabilidade binária) e DNB (= AH 0).
- **xG** (`xg_strength`): rácios de ataque/defesa casa e fora a partir de npxG e xGOT
  (peso 0,25), alinhados as-of e encolhidos para a média da liga; sem dados suficientes devolve
  `XG_MISSING` (ou `XGOT_MISSING` só para o termo de finalização) e o modelo segue só com golos.
- **Blend** (`logpool-blend/1`): pool logarítmico `p ∝ p_modelᵂ · p_mercado¹⁻ᵂ` com
  `w = min(w_max, π_m / (π_m + π_mkt))`. `π_m` cresce com a vantagem OOS em log-loss sobre o
  mercado (encolhida por `n / (n + 200)`) e decai com a idade do ajuste; `π_mkt` cresce perto do
  kickoff (`1 + 3·exp(−τ/24 h)`) e decai com a idade da cotação. `MODEL_FALLBACK_PRIOR` ou
  `INSUFFICIENT_HISTORY` forçam `w = 0` (`BLEND_MARKET_ONLY`); menos de 50 jogos OOS dá
  `OOS_INSUFFICIENT`.
- **Anti-leakage**: o ajuste usa só resultados com `effective_ts <= t_decision`; o desempenho OOS é
  walk-forward (cada jogo previsto só com ajustes anteriores ao seu kickoff); o feed v2 recusa um
  `fit_t_decision_utc` posterior a `generated_at` e um modelo que não reproduza λ, μ, ρ.

## Contexto, movimentos e Kelly de quartos (Entrega 2B)

Tudo puro (sem I/O, sem relógio); cada entrada passa por `asof.filter_asof` com
`effective_ts <= t_decision < kickoff` (`CausalityViolationError` se `t_decision >= kickoff`).
Registos posteriores são contados (`FUTURE_EXCLUDED`) e nunca usados.

- **Contexto** (`context/1`): fadiga por equipa = recuperação (`0,0015 × (72 h − horas desde o
  último jogo)` se < 72 h) + densidade (`0,02` por jogo acima de 3 em 14 dias) + viagem só para
  quem joga fora (`0,02` por 1000 km, máximo `0,04`; haversine entre estádios), limitada a `0,15`.
  Ausências ponderadas pelos minutos e pelo envolvimento ofensivo (remates + passes para remate,
  meia-vida de 120 dias): onze confirmado → titular 1, suplente `min(1, 25 / minutos médios)`,
  fora da convocatória 0; sem onze → `OUT` 0, `DOUBTFUL` 0,5. Multiplicadores
  `ataque = (1 − F)·(1 − 0,35·ausência ofensiva)` e
  `defesa = (1 + 0,5·F)·(1 + 0,25·ausência de minutos)`, limitados a [0,7; 1,3];
  `λ = λ_base · ataque_casa · defesa_fora` (μ ao contrário). Coeficientes são priors
  documentados, a calibrar pelo log-loss OOS (`walk_forward_oos(adjust=…)` aplica o mesmo
  contexto). Dados em falta ficam neutros e marcados: `LINEUP_UNCONFIRMED`,
  `PLAYER_DATA_MISSING`, `CONTEXT_WINDOW_INCOMPLETE` (ex.: só o CSV da liga, sem taças),
  `TRAVEL_UNKNOWN`.
- **Steam/RLM** (`moves/1`): probabilidades justas multiplicativas por instantâneo (uma mudança
  só de margem nunca é sinal). Steam = aumento rápido e consistente numa maioria estrita das
  casas sharp, com a odd bruta a descer e as soft sem acompanhar; RLM (proxy, sem dados de
  percentagem de apostas) = sharp sobem e a mediana das soft desce. Devolve sinais com
  intensidade em [0, 1], consistência, intervalo e casas; sem série sharp suficiente,
  `MOVES_INSUFFICIENT_DATA`. Os sinais são informativos: não mudam `p_used`.
- **Kelly de quartos**: nas linhas x,25/x,75 de jogos com modelo, a seleção tem a distribuição
  (ganha, meio ganho, push, meio perdido, perdida) da grelha Dixon-Coles, inclinada para que
  `W/(W + L) = p_used`; f* maximiza `E[log(1 + f·r)]` por 100 passos de bisseção de G′(f) (verificado
  contra `scipy.optimize.minimize_scalar` e contra a forma fechada binária), e segue o mesmo
  pipeline de α = 0,25, correlação e tetos 2 %/3 %/10 %. Sem distribuição, Kelly binário e
  `KELLY_BINARY_APPROX`, com paridade JS ↔ Python.

## Feed e API

O gerador constrói o feed que existiria num instante (só dados com `effective_ts <= generated_at`;
odds de fecho nunca entram). Com `--model` gera `mesa-feed/2` (Dixon-Coles + blend, ajustado com
os resultados dos CSVs anteriores ao instante); com `--context`, `mesa-feed/3` (contexto do jogo
nos golos esperados e movimentos de linha por mercado; `--venues equipas.json` com
`{"team_id": [lat, lon]}` dá a viagem, sem ele fica `TRAVEL_UNKNOWN`); sem nenhum, `mesa-feed/1`
(só mercado). Exemplos com a Premier League da Football-Data (2024/25 dá histórico ao modelo):

```bash
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0_2425.csv --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z --model --context \
  --json app/examples/mesa-feed-exemplo.json --out-csv app/examples/mesa-feed-exemplo.csv
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0_2425.csv --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z --model \
  --json app/examples/mesa-feed-v2-exemplo.json --out-csv app/examples/mesa-feed-v2-exemplo.csv
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z \
  --json app/examples/mesa-feed-v1-exemplo.json --out-csv app/examples/mesa-feed-v1-exemplo.csv
```

`mesa-feed-exemplo` é agora o v3 (o v2 da Entrega 2A passou para `mesa-feed-v2-exemplo`). No
exemplo real o CSV da liga não traz taças nem dados de jogadores, por isso o contexto vem com
`CONTEXT_WINDOW_INCOMPLETE`, `PLAYER_DATA_MISSING`, `LINEUP_UNCONFIRMED` e `TRAVEL_UNKNOWN`, e
os mercados com `MOVES_INSUFFICIENT_DATA` (uma cotação por casa): fica neutro e marcado, nunca
inventado. O exemplo v1 não é reprodutível byte a byte (`fetched_at` vem do mtime do CSV e é
anterior à flag de Kelly da 2A); os testes validam-no como está.

A demo sintética mostra o que o exemplo real não tem (contexto completo, onze confirmado, Steam
no 1X2 e no AH, RLM no OU, valor numa linha de quarto): liga, equipas, jogadores e casas
inventados, `"synthetic": true` no feed, e a Mesa bloqueia o registo. É determinística (seed
explícita); os testes exigem que o gerador reproduza os ficheiros guardados:

```bash
PYTHONPATH=src python3 app/make_demo_feed.py app/examples/mesa-feed-demo-sintetico
```

No exemplo v2 (6 jogos, 18 mercados) o walk-forward tem 504 jogos OOS e o mercado é melhor do que o
modelo (log-loss 0,984 contra 1,002), por isso o peso do modelo fica em ≈ 10,7 %. É o resultado
esperado: o modelo só ganha peso quando bate o mercado fora da amostra.

O CSV da Football-Data só tem odds Pinnacle pré-fecho até 2026-01-08 nesta época; a hora efetiva
das odds históricas é o proxy `kickoff − 1 h` (flag `backfill_proxy_ts`). A API serve o feed, a
Mesa (mesma origem) e um registo de execuções append-only em SQLite:

```bash
pip install -e ".[api]"
PYTHONPATH=src python3 -m evquant.presentation_alerts.api --feed app/examples/mesa-feed-exemplo.json --db execucoes.db
```

`GET /v1/feed` devolve o JSON canónico (503 se o ficheiro for ilegível ou tiver look-ahead);
`POST /v1/executions` valida a causalidade (`generated_at <= t_decision <= t_execution < kickoff`)
e a existência do mercado, e responde 201 (registada), 200 (repetida) ou 409 (mesmo id, conteúdo
diferente). Escuta só em `127.0.0.1` por omissão; não há chaves no browser.

## Orquestrador (plano gratuito)

Recolha agendada a custo zero → SQLite (append-only, com cache e quotas) → `mesa-feed/3` que a API
serve. Só é precisa **uma** conta gratuita: a da The Odds API.

```bash
cp .env.example .env            # e cola a chave: THE_ODDS_API_KEY=...
cp config/orchestrator.example.yaml config/orchestrator.yaml   # opcional: ajustar ligas/casas
PYTHONPATH=src python3 -m evquant.orchestration status         # quotas e o que o ciclo pediria
PYTHONPATH=src python3 -m evquant.orchestration run            # um ciclo + feed se houver novidades
PYTHONPATH=src python3 -m evquant.orchestration run --loop     # ciclo a cada cycle_interval (15 min)
PYTHONPATH=src python3 -m evquant.orchestration aliases-missing --write config/aliases.yaml
PYTHONPATH=src python3 -m evquant.orchestration set-key THE_ODDS_API_KEY   # pede a chave sem a mostrar
PYTHONPATH=src python3 -m evquant.presentation_alerts.api --feed data/mesa-feed.json --db execucoes.db
```

`set-key NOME [--env-file .env]` (NOME = `THE_ODDS_API_KEY` ou `API_FOOTBALL_KEY`) lê a chave com
`getpass`, valida o formato e grava-a só no `.env`; mostra apenas o comprimento. `run` e `status`
escrevem `data/mesa-status.json` (`mesa-status/1`): chaves configuradas/em falta (nunca o valor),
quotas usadas/limite/restantes por fonte, último ciclo, pedidos e créditos do próximo ciclo, feed
e equipas provisórias. A API serve-o em `GET /v1/status` (404 se ainda não existir; `--status`
muda o caminho, por omissão o ficheiro ao lado de `--feed`).

Corre-se a partir de `evquant/` (os caminhos do YAML são relativos a ela). Agendamento: `--loop`
num terminal/serviço, ou cron sem `--loop` (o trinco `data/evquant.sqlite.lock` impede dois
processos ao mesmo tempo; o segundo sai com erro e não gasta nada):

```bash
*/15 * * * * cd /caminho/evquant && PYTHONPATH=src python3 -m evquant.orchestration run >> data/orquestrador.log 2>&1
```

O que cada ciclo faz (todos os pedidos passam por breaker → token bucket → quota → snapshot):

1. `GET /v4/sports` (grátis): valida a chave e realinha o livro de quotas com `x-requests-used`.
2. `GET /v4/sports/{liga}/events` (grátis, TTL 3 h): calendário.
3. `GET /v4/sports/{liga}/odds` (1 crédito com `h2h` e até 10 casas) só quando a banda do próximo
   jogo da liga o pede — longa (≤ 36 h, de 12 em 12 h), média (≤ 12 h, 6 h), curta (≤ 3 h, 2 h),
   fecho (≤ 75 min, 1 h) — e o ritmo mensal o permite: consumo ≤ 15 % + fração do mês decorrida
   × (500 − reserva 60). Curta e fecho podem usar a reserva (linha de fecho → CLV).
4. Football-Data (grátis): época atual de 12 em 12 h, anterior semanal (resultados e Pinnacle
   passada para ajustar o modelo e medir o OOS).
5. Feed: só se houve dados novos ou o atual tem mais de 30 min (`refresh_every`); escrita atómica.

Orçamento (política deste sistema, não limites da API): 8 competições × 1 crédito por snapshot;
estimativa de 300–400 créditos num mês com 4–5 jornadas e 2 semanas europeias. O ritmo e a reserva
garantem que nunca passa de 500; sem créditos, o feed continua a sair com as últimas odds (e as
cotações velhas são marcadas pelo `max_staleness` de 12 h).

Casas na The Odds API (confirmado na lista oficial, 2026-12-11): **não há casas com licença
portuguesa** (sem Betano.pt, Betclic.pt, Placard; a bet365 só existe como `bet365_au`, pago e só
AFL/NRL). Por omissão: `pinnacle` (referência sharp) + `betclic_fr`, `betano_uk`, `betfair_ex_eu`,
`sport888`, `williamhill`, `betsson`, `marathonbet`, `onexbet`, `unibet_nl` (10 casas = 1
crédito). As odds das versões FR/UK são indicativas: confirma sempre na casa onde apostas.

API-Football: desligada no exemplo. O plano gratuito (100 pedidos/dia) só cobre as épocas
Year-4..Year-2 (hoje 2022–2024), nunca a atual; com `api_football.enabled: true` cada liga
recusada entra em recuo de 24 h e o `status` explica porquê. `API_FOOTBALL_KEY` só faz sentido
com plano pago (dá ausências e onzes ao contexto).

Equipas: a tabela de aliases ainda não tem os nomes da The Odds API. Esses jogos entram com um
id provisório `toa.<nome>` (só mercado, sem modelo) até se correr `aliases-missing --write
config/aliases.yaml`, rever o ficheiro gerado (sugestões só por sufixo igual ou nome já mapeado
noutra fonte) e apontar `aliases:` para ele. A mesma ferramenta lista equipas novas do
Football-Data (promoções).

TODO [VERIFY] (marcados no código): dia de reposição dos créditos da The Odds API, nomes
"Draw"/"Over"/"Under" no futebol, limite por minuto da API-Football e ids das outras ligas nela.

## App (`app/`)

Página única (Claude artifact, ou servida pela API) que usa uma porta JS do núcleo
(`app/quant.js`): de-vig, EV, Kelly sequencial com tetos e correlação, registo v2 (migra o v1 ao
abrir), CLV, revisão semanal e o separador Feed (importar JSON/CSV `mesa-feed/1`, `/2` ou `/3`
com relatório de recusas e etiquetas de `QualityFlag`; botões «Exemplo real» e «Demo
sintética»). No v2 cada linha mostra `p_model` (modelo antes do blend), `p_market_fair` e `p_used`
com o peso do modelo; «Jogo» abre o detalhe com λ, μ, ρ, a matriz de placares e, por mercado, as
três probabilidades, o peso e os seus componentes (OOS, frescuras, fator τ). A odd mínima com
valor é `(1 + EV mín.) / p_used`.

No v3 cada linha mostra o efeito do contexto nos golos esperados, os sinais de Steam/RLM a favor
ou contra a seleção (com intensidade) e o modo de Kelly; o detalhe tem a tabela de contexto por
equipa (descanso, jogos na janela, km, onze, ausências, fadiga, multiplicadores, λ base → final)
e, por mercado, os movimentos com barra de intensidade. Filtros rápidos: por começar, com
sinais, contexto forte (≥ 3 % nos golos esperados) e linhas de quarto. Em «Analisar», uma linha
de quarto de um jogo com modelo é dimensionada com `sizeNewBetDist` e mostra a distribuição
inclinada e o Kelly binário equivalente; jogos já começados podem ser revistos, mas não
registados; feeds sintéticos nunca se registam. A revisão semanal (domingos às 18:00, hora local)
mostra um aviso no separador até ser marcada como feita, o CLV por semana e as apostas já
jogadas que continuam pendentes.

### Oportunidades do Dia e Múltiplas (Entrega 3)

O separador por omissão, **Oportunidades**, mostra um cartão por aposta com valor nos jogos por
começar (`recommend` em `presentation_alerts/opportunities.py`, porta `Q.recommend`): jogo,
competição e hora, a aposta em linguagem natural, a melhor casa e odd entre **as tuas casas**,
probabilidade estimada contra implícita (1/odd), edge em p.p., EV, stake em € e % da banca (Kelly
sequencial com tetos, já descontadas as apostas em aberto, simples e múltiplas), selo de confiança
e «Registar aposta» num clique. «Ver análise técnica» abre o detalhe do 2B (probabilidades,
blend, movimentos, matriz de placares, contexto, Kelly). Ordem: crescimento logarítmico esperado.

- **Confiança**: baixa com odds desatualizadas (`stale`, `provider_stale`), relógio da fonte
  adiantado, margem calculada por recurso ou um sinal Steam/RLM noutra seleção; média sem
  contexto, com contexto incompleto, modelo de recurso/histórico curto ou blend só de mercado;
  alta sem nenhum destes. Os motivos aparecem no cartão.
- **As minhas casas** (Configuração rápida, guardadas com as definições): só se recomenda nelas.
  Se nenhuma tiver valor e outra casa tiver, o cartão passa a **odd mínima**: mostra a odd
  mínima com valor e um campo «A minha odd» que recalcula EV e stake (com aviso se o EV for
  negativo ou abaixo do mínimo).
- **Ao vivo vs demonstração**: o selo diz se o feed vem do servidor («Ao vivo · atualizado há X
  min»; aviso se tiver mais de 90 min), de um ficheiro, do exemplo histórico ou da demo. A demo e
  o exemplo são vistos no instante em que foram gerados (relógio do ficheiro) e nunca se
  registam. Servida pelo evquant, a mesa carrega `v1/feed` sozinha e relê-o de 5 em 5 min.
- **Múltiplas** (`risk_bankroll/multiples.py`, porta JS bit a bit): duplas e triplas sugeridas (a
  melhor seleção +EV de cada jogo por casa, até 12 jogos, as 10 melhores de cada tamanho) e um
  construtor manual de 2 a 5 pernas com probabilidade, odd, EV e stake ao vivo. Regras: uma só
  casa, jogos e equipas diferentes, sem linhas x,25/x,75; P = ∏p e odd = ∏odd (independência
  assumida); stake = 0,10 × Kelly da múltipla, teto de 1 % da banca, e conta inteira para o teto
  de 3 % de cada jogo e de 10 % de cada jornada que toca. Fecho perna a perna (ganha, perdida,
  anulada): uma perdida fecha a múltipla; as anuladas saem do produto. Múltiplas com pernas
  anuladas ficam fora da calibração.
- **Configuração rápida**: banca, casas, casa principal e, servida pelo evquant, o estado de
  `GET /v1/status` (chaves configurada/em falta, créditos usados este mês, último ciclo, equipas
  sem alias). As chaves nunca passam pelo browser: o painel mostra o comando `set-key`.

```bash
PYTHONPATH=src python3 app/make_fixtures.py /tmp/fx.json && node app/quant.test.mjs /tmp/fx.json
```

O teste exige do JS o mesmo resultado que o Python: igualdade bit a bit (`Object.is`) no
dimensionamento sequencial, liquidação, CLV em odd e odd mínima; 1e-10 no de-vig; 1e-15 na matriz
de Dixon-Coles e no pool, 1e-14 nos mercados derivados; e o mesmo veredicto (aceita/recusa, com os
mesmos localizadores `linha N`) em cerca de 380 mutações de feeds v1/v2 JSON/CSV e 44 formatos de
data, e nas mutações de contexto, movimentos e `synthetic` do v3; o Kelly sobre a distribuição é
bit a bit com distribuições explícitas e a 1e-12 a partir de (λ, μ, ρ). Diferença deliberada: o leitor JSON do JS recusa só o jogo/mercado inválido e mostra o resto,
o Python recusa o ficheiro; regras do feed (versão, causalidade, Kelly em linhas de quarto) são
fatais nos dois.

## Fontes de xG e resultados

```bash
pip install -e ".[xg]"   # soccerdata (Understat), opcional
```

A casca injeta o leitor do soccerdata; o núcleo só recebe `TeamMatchXg` já alinhados. Por
confirmar (`TODO [VERIFY]` no código): quota do plano gratuito da API-Football e forma dos erros;
se a API-Football tem alguma estatística de golos esperados (não encontrada na documentação, por
isso o xG vem do Understat); fuso das datas e atraso de publicação do npxG no Understat;
assinaturas na versão do soccerdata instalada; na API-Football, se `null` em
`shots.total`/`passes.key` de `/fixtures/players` é 0 ou falta de dados (aqui: falta de dados →
`PLAYER_DATA_MISSING`) e se `player.id` dos onzes pode vir `null` (aqui: recusado com relatório).
