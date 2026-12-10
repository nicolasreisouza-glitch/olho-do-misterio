# evquant

Sistema quantitativo +EV/CLV para apostas desportivas (stack de dados 100 % gratuita).
Projeto independente do pipeline de vídeo deste repositório.

Estado: núcleo matemático do Marco 1 (de-vigging Shin/Power/multiplicativo, Kelly
fracionado com tetos e correlação). Ingestão, modelos e backtesting seguem nos Marcos 1–3.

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
