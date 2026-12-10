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
