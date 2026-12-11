# evquant

Sistema quantitativo +EV/CLV para apostas desportivas (stack de dados 100 % gratuita).
Projeto independente do pipeline de vídeo deste repositório.

Estado: Marco 1 — Entrega 1A (fundação, persistência e alinhamento as-of) e Entrega 1B (risco,
liquidação, CLV, feed `mesa-feed/1`, API e Mesa v2) sobre o núcleo matemático (de-vigging
Shin/Power/multiplicativo, Kelly fracionado com tetos e correlação).

| Camada | Conteúdo |
| - | - |
| `core_contracts` | tempo UTC estrito (`timeutils`), contratos pydantic v2 congelados (`schemas`, incl. `mesa-feed/1`), `config_hash` |
| `ingestion_cache` | portas, SQLite WAL append-only, token bucket, livro de quotas, circuit breaker, TTL/planeador, `Fetcher`; adaptadores Football-Data CSV, The Odds API v4, OddsPapi v4 |
| `normalization_alignment` | aliases canónicos versionados (`config/aliases.example.yaml`) e join as-of causal |
| `risk_bankroll` | Kelly em lote (`kelly`), dimensionamento sequencial face às apostas abertas (`sequential`, paridade bit a bit com `quant.js`), liquidação com linhas de quarto, push e meios resultados (`settlement`), CLV em odd e no-vig com limites para linhas com devolução (`clv`) |
| `presentation_alerts` | `mesa-feed/1` em JSON e CSV com relatório de recusas e gerador a partir de CSVs históricos (`feed`); API FastAPI (`api`) |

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

## Feed e API

O gerador constrói o feed que existiria num instante (só dados com `effective_ts <= generated_at`;
odds de fecho nunca entram). Exemplo com a Premier League 2025/26 da Football-Data:

```bash
PYTHONPATH=src python3 -m evquant.presentation_alerts.feed --csv E0.csv \
  --aliases config/aliases.example.yaml --generated-at 2026-01-07T19:00:00Z \
  --json app/examples/mesa-feed-exemplo.json --out-csv app/examples/mesa-feed-exemplo.csv
```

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
abrir), CLV, revisão semanal e o separador Feed (importar JSON/CSV `mesa-feed/1` com relatório de
recusas e etiquetas de `QualityFlag`). A odd mínima com valor é `(1 + EV mín.) / p_used`.

```bash
PYTHONPATH=src python3 app/make_fixtures.py /tmp/fx.json && node app/quant.test.mjs /tmp/fx.json
```

O teste exige do JS o mesmo resultado que o Python: igualdade bit a bit (`Object.is`) no
dimensionamento sequencial, liquidação, CLV em odd e odd mínima; 1e-10 no de-vig; e o mesmo
veredicto (aceita/recusa, com os mesmos localizadores `linha N`) em cerca de 250 mutações de
feeds JSON/CSV e 44 formatos de data.
