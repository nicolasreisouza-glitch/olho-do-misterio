"""Aplica as miniaturas que o YouTube recusou (canal ainda sem verificação) assim que o canal passar a permitir.

1) recolher: para cada vídeo recente da memória do canal sem miniatura aplicada, vai aos Artifacts da execução que o
   criou (GitHub Actions, guardados 7–14 dias) buscar a miniatura e guarda-a em estado/miniaturas/<canal>/<id>.jpg;
2) aplicar: tenta pôr cada miniatura pendente; se o YouTube ainda disser "sem permissão", pára e tenta da próxima vez.

Uso (no GitHub Actions): python scripts/miniaturas_pendentes.py <canal>   (canal: guerra, misterio, explica)
Precisa de GITHUB_TOKEN (actions: read) e das credenciais do YouTube do canal em credenciais/.
"""
import io
import json
import os
import re
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
REPO = os.environ.get("GITHUB_REPOSITORY", "nicolasreisouza-glitch/olho-do-misterio")
API = f"https://api.github.com/repos/{REPO}"
CANAIS = {  # memória, workflow e prefixo do artifact, ficheiro da miniatura no artifact
    "guerra": ("estado/memoria_guerra.json", "agente-longos.yml", "longo-guerra-", "miniatura.jpg"),
    "ese": ("estado/memoria_ese.json", "agente-longos.yml", "longo-ese-", "miniatura.jpg"),
    "misterio": ("estado/memoria.json", "agente-shorts.yml", "short-misterio-", "capa.jpg"),
    "explica": ("estado/memoria_explica.json", "agente-shorts.yml", "short-explica-", "capa.jpg"),
}


def gh(url: str, **kw):
    h = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}
    r = requests.get(url, headers=h, timeout=120, **kw)
    r.raise_for_status()
    return r


def entradas(memoria: Path) -> list[dict]:
    if not memoria.exists():
        return []
    m = json.loads(memoria.read_text(encoding="utf-8"))
    return m if isinstance(m, list) else (m.get("videos") or m.get("historico") or next(iter(m.values()), []))


def recolher(canal: str, pasta_capas: Path, feitas: set) -> None:
    memoria, workflow, prefixo, nome_capa = CANAIS[canal]
    limite = datetime.now(timezone.utc) - timedelta(days=14)
    faltam = {}
    for e in entradas(RAIZ / memoria):
        vid = (e.get("youtube") or {}).get("id") if isinstance(e.get("youtube"), dict) else None
        if not vid or vid in feitas or (pasta_capas / f"{vid}.jpg").exists():
            continue
        try:
            if datetime.fromisoformat(str(e.get("data"))).replace(tzinfo=timezone.utc) < limite:
                continue
        except ValueError:
            continue
        faltam[Path(str(e.get("arquivo") or "")).stem] = vid  # nome da pasta do vídeo = nome do mp4
    if not faltam:
        return
    print(f"{canal}: a procurar a miniatura de {len(faltam)} vídeo(s)")
    runs = gh(f"{API}/actions/workflows/{workflow}/runs?per_page=40&status=success").json()["workflow_runs"]
    for run in runs:
        if not faltam:
            break
        for art in gh(f"{API}/actions/runs/{run['id']}/artifacts").json().get("artifacts", []):
            if not art["name"].startswith(prefixo) or art.get("expired"):
                continue
            dados = gh(art["archive_download_url"], allow_redirects=True).content
            with zipfile.ZipFile(io.BytesIO(dados)) as z:
                for nome in z.namelist():
                    m = re.search(r"([^/]+)/" + re.escape(nome_capa) + "$", nome)
                    if m and m.group(1) in faltam:
                        vid = faltam.pop(m.group(1))
                        (pasta_capas / f"{vid}.jpg").write_bytes(z.read(nome))
                        print(f"  miniatura guardada: {vid} ({m.group(1)})")


def aplicar(canal: str, pasta_capas: Path, feitas: set) -> bool:
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    from modules.config import aplicar_canal, load_config
    from modules.youtube import YouTube
    if canal != "misterio":
        aplicar_canal(canal)
    yt = YouTube(load_config()).servico()
    mudou = False
    for capa in sorted(pasta_capas.glob("*.jpg")):
        vid = capa.stem
        if vid in feitas:
            continue
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(capa), mimetype="image/jpeg")).execute()
        except HttpError as exc:
            if exc.resp.status == 403:
                print(f"{canal}: o YouTube ainda não deixa pôr miniaturas (canal por verificar); tenta mais tarde.")
                return mudou
            if exc.resp.status == 404:  # vídeo apagado
                feitas.add(vid)
                mudou = True
                continue
            print(f"  {vid}: erro {exc.resp.status}; fica para a próxima")
            continue
        feitas.add(vid)
        mudou = True
        print(f"  ✓ miniatura aplicada: https://youtu.be/{vid}")
    return mudou


def main() -> None:
    canal = sys.argv[1]
    pasta_capas = RAIZ / "estado" / "miniaturas" / canal
    pasta_capas.mkdir(parents=True, exist_ok=True)
    registo = pasta_capas / "aplicadas.json"
    feitas = set(json.loads(registo.read_text())) if registo.exists() else set()
    extra = os.environ.get("PARES", "").strip()  # "videoId=runId,…" para vídeos fora da memória (ex.: reenviados)
    for par in filter(None, (p.strip() for p in extra.split(","))):
        vid, run_id = par.split("=", 1)
        if (pasta_capas / f"{vid}.jpg").exists() or vid in feitas:
            continue
        for art in gh(f"{API}/actions/runs/{run_id}/artifacts").json().get("artifacts", []):
            with zipfile.ZipFile(io.BytesIO(gh(art["archive_download_url"], allow_redirects=True).content)) as z:
                capa = next((n for n in z.namelist() if n.endswith(CANAIS[canal][3])), None)
                if capa:
                    (pasta_capas / f"{vid}.jpg").write_bytes(z.read(capa))
                    print(f"  miniatura guardada: {vid} (execução {run_id})")
    recolher(canal, pasta_capas, feitas)
    aplicar(canal, pasta_capas, feitas)
    registo.write_text(json.dumps(sorted(feitas), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
