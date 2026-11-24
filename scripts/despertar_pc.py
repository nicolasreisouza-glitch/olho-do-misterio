"""Despertador no PC: lança o "Agente de Shorts" no GitHub à hora certa (o agendador do GitHub atrasa horas).

Usa o login do GitHub que já está guardado no Windows (Git Credential Manager), por isso não precisa de token.
Corre pelo Agendador de Tarefas (ver scripts/instalar-despertador-pc.ps1). Uso: python despertar_pc.py [canal]
"""
import datetime as dt
import os
import subprocess
import sys

import requests

REPO = "nicolasreisouza-glitch/olho-do-misterio"
API = f"https://api.github.com/repos/{REPO}/actions"
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "despertador.log")


def registo(msg: str) -> None:
    linha = f"{dt.datetime.now():%Y-%m-%d %H:%M} {msg}"
    print(linha)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def token() -> str:
    env = dict(os.environ, GCM_INTERACTIVE="never", GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n",
                       capture_output=True, text=True, env=env, timeout=60)
    for linha in r.stdout.splitlines():
        if linha.startswith("password="):
            return linha.split("=", 1)[1].strip()
    raise SystemExit("Sem login do GitHub guardado no Windows (corre um 'git push' uma vez para o refazer).")


def main() -> None:
    canal = sys.argv[1] if len(sys.argv) > 1 else "misterio"
    h = {"Authorization": f"Bearer {token()}", "Accept": "application/vnd.github+json"}
    # já está a correr, ou correu há menos de 2 horas? então não lança outro (nada de Shorts a dobrar)
    runs = requests.get(f"{API}/runs?per_page=10", headers=h, timeout=30).json().get("workflow_runs", [])
    agora = dt.datetime.now(dt.timezone.utc)
    for run in runs:
        criado = dt.datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
        if run["status"] in ("queued", "in_progress", "waiting") or \
                (run["conclusion"] == "success" and agora - criado < dt.timedelta(hours=2) and run["event"] != "schedule"):
            registo(f"{canal}: já há uma execução recente ({run['status']}, {run['created_at']}); nada a fazer")
            return
    r = requests.post(f"{API}/workflows/agente-shorts.yml/dispatches", headers=h, timeout=30,
                      json={"ref": "main", "inputs": {"canal": canal, "publicar": "true"}})
    registo(f"{canal}: GitHub respondeu {r.status_code} {'(lançado)' if r.status_code == 204 else r.text[:200]}")


if __name__ == "__main__":
    main()
