# evquant

Sistema quantitativo +EV/CLV para apostas desportivas (stack de dados 100 % gratuita).
Projeto independente do pipeline de vídeo deste repositório.

Estado: Marco 1 completo (fundação, persistência, alinhamento as-of, risco, liquidação, CLV, feed
`mesa-feed/1`, API e Mesa v2) e Marco 2 — Entrega 2A (Dixon-Coles, forças por xG, blend com o
mercado, adaptadores API-Football e soccerdata, feed `mesa-feed/2` e painel do modelo na Mesa).

| Camada | Conteúdo |
| - | - |
| `core_contracts` | tempo UTC estrito (`timeutils`), contratos pydantic v2 congelados (`schemas`, incl. `mesa-feed/1` e `/2`, `MatchResult`, `TeamMatchXg`), pool logarítmico (`numeric`), `config_hash` |
| `ingestion_cache` | portas, SQLite WAL append-only, token bucket, livro de quotas, circuit breaker, TTL/planeador, `Fetcher`; adaptadores Football-Data CSV, The Odds API v4, OddsPapi v4, API-Football v3 (resultados) e soccerdata/Understat (npxG) |
| `normalization_alignment` | aliases canónicos versionados (`config/aliases.example.yaml`), join as-of causal e filtro as-of genérico (`asof.filter_asof`), resultados com o mesmo `match_id` das odds |
| `modeling_calibration` | de-vig; Dixon-Coles com decaimento ξ, correção τ, L-BFGS-B com verificação de convergência e fallback determinístico (`dixon_coles`); forças casa/fora por npxG/xGOT (`xg_strength`); blend com o mercado (`market_blend`); desempenho OOS walk-forward (`walk_forward`) |
| `risk_bankroll` | Kelly em lote (`kelly`), dimensionamento sequencial face às apostas abertas (`sequential`, paridade bit a bit com `quant.js`), liquidação com linhas de quarto, push e meios resultados (`settlement`), CLV em odd e no-vig com limites para linhas com devolução (`clv`) |
| `presentation_alerts` | `mesa-feed/1` e `/2` em JSON e CSV com relatório de recusas e gerador a partir de CSVs históricos, com ou sem modelo (`feed`); API FastAPI (`api`) |

Regras: nenhum dado com `effective_ts > t_decision` entra numa decisão; odds de fecho só com
`closing_ts <= kickoff`; violações levantam `CausalityViolationError` (nunca convertida em erro de
validação). Só `ingestion_cache/clock.py` lê o relógio do sistema (verificado em
`tests/test_architecture.py`). Detalhes externos não confirmados estão marcados `TODO [VERIFY]`.

Chaves de API: nunca em código nem em YAML. A casca lê-as do ambiente
(`THE_ODDS_API_KEY`, `ODDSPAPI_KEY`) e passa-as aos adaptadores, que as tratam como segredo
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

## Feed e API

O gerador constrói o feed que existiria num instante (só dados com `effective_ts <= generated_at`;
odds de fecho nunca entram). Com `--model` gera `mesa-feed/2` (Dixon-Coles + blend, ajustado com
os resultados dos CSVs anteriores ao instante); sem ele, `mesa-feed/1` (só mercado). Exemplos com a
Premier League da Football-Data (2024/25 dá histórico ao modelo):

```bash
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0_2425.csv --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z --model \
  --json app/examples/mesa-feed-exemplo.json --out-csv app/examples/mesa-feed-exemplo.csv
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z \
  --json app/examples/mesa-feed-v1-exemplo.json --out-csv app/examples/mesa-feed-v1-exemplo.csv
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

## App (`app/`)

Página única (Claude artifact, ou servida pela API) que usa uma porta JS do núcleo
(`app/quant.js`): de-vig, EV, Kelly sequencial com tetos e correlação, registo v2 (migra o v1 ao
abrir), CLV, revisão semanal e o separador Feed (importar JSON/CSV `mesa-feed/1` ou `/2` com
relatório de recusas e etiquetas de `QualityFlag`). No v2 cada linha mostra `p_model` (modelo antes
do blend), `p_market_fair` e `p_used` com o peso do modelo; «Jogo» abre o detalhe com λ, μ, ρ, a
matriz de placares e, por mercado, as três probabilidades, o peso e os seus componentes (OOS,
frescuras, fator τ). A odd mínima com valor é `(1 + EV mín.) / p_used`.

```bash
PYTHONPATH=src python3 app/make_fixtures.py /tmp/fx.json && node app/quant.test.mjs /tmp/fx.json
```

O teste exige do JS o mesmo resultado que o Python: igualdade bit a bit (`Object.is`) no
dimensionamento sequencial, liquidação, CLV em odd e odd mínima; 1e-10 no de-vig; 1e-15 na matriz
de Dixon-Coles e no pool, 1e-14 nos mercados derivados; e o mesmo veredicto (aceita/recusa, com os
mesmos localizadores `linha N`) em cerca de 380 mutações de feeds v1/v2 JSON/CSV e 44 formatos de
data. Diferença deliberada: o leitor JSON do JS recusa só o jogo/mercado inválido e mostra o resto,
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
assinaturas na versão do soccerdata instalada.
