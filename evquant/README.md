# evquant

Sistema quantitativo +EV/CLV para apostas desportivas (stack de dados 100 % gratuita).
Projeto independente do pipeline de vídeo deste repositório.

Estado: Marco 1, Entrega 1A (fundação, persistência e alinhamento as-of) sobre o núcleo
matemático (de-vigging Shin/Power/multiplicativo, Kelly fracionado com tetos e correlação).

| Camada | Conteúdo |
| - | - |
| `core_contracts` | tempo UTC estrito (`timeutils`), contratos pydantic v2 congelados (`schemas`, incl. `mesa-feed/1`), `config_hash` |
| `ingestion_cache` | portas, SQLite WAL append-only, token bucket, livro de quotas, circuit breaker, TTL/planeador, `Fetcher`; adaptadores Football-Data CSV, The Odds API v4, OddsPapi v4 |
| `normalization_alignment` | aliases canónicos versionados (`config/aliases.example.yaml`) e join as-of causal |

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

## App (`app/`)

Página única (Claude artifact) que usa uma porta JS do núcleo (`app/quant.js`): de-vig Shin/Power,
EV, Kelly fracionado com tetos e correlação, registo de apostas, CLV e revisão semanal.

```bash
PYTHONPATH=src python3 app/make_fixtures.py /tmp/fx.json && node app/quant.test.mjs /tmp/fx.json
```

O teste compara a porta JS com o núcleo Python (tolerância 1e-10) e os casos fail-closed.
O tamanho de cada nova aposta é sequencial: as apostas em aberto ficam fixas e os tetos limitam o espaço restante.
