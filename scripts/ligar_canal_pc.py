"""Liga um canal do YouTube a partir do PC: abre o login do Google no navegador, confirma o canal, põe banner,
descrição e palavras-chave, e guarda o token cifrado em credenciais-nuvem/ (a nuvem decifra com o client_secret).

Uso: python scripts/ligar_canal_pc.py ese|guerra [caminho do client_secret.json]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import requests
from google_auth_oauthlib.flow import InstalledAppFlow

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))
from ligar_canal_nuvem import ESCOPOS, MARCA  # noqa: E402

OPENSSL = r"C:\Program Files\Git\usr\bin\openssl.exe"


def main() -> None:
    canal = sys.argv[1]
    segredo_arq = Path(sys.argv[2] if len(sys.argv) > 2 else RAIZ / "credenciais" / "client_secret.json")
    fluxo = InstalledAppFlow.from_client_secrets_file(str(segredo_arq), ESCOPOS)
    print(f"\n>>> No navegador: escolhe a tua conta e depois o canal certo para '{canal}', e carrega em Permitir.\n")
    creds = fluxo.run_local_server(port=0, open_browser=True, prompt="select_account consent",
                                   success_message="Pronto! Podes fechar esta aba.")
    h = {"Authorization": f"Bearer {creds.token}"}
    canais = requests.get("https://www.googleapis.com/youtube/v3/channels", headers=h, timeout=30,
                          params={"part": "snippet,brandingSettings", "mine": "true"}).json().get("items", [])
    if not canais:
        raise SystemExit("Essa conta/marca não tem canal do YouTube.")
    ch = canais[0]
    print(f"CANAL_LIGADO={ch['snippet']['title']} ({ch['id']})")
    marca = MARCA.get(canal, {})
    branding = ch.get("brandingSettings") or {}
    branding.setdefault("channel", {})
    branding["channel"].update({"description": marca.get("descricao", ""), "keywords": marca.get("palavras", ""),
                                "defaultLanguage": "pt"})
    banner = RAIZ / "assets" / "canais" / canal / "banner.png"
    up = requests.post("https://www.googleapis.com/upload/youtube/v3/channelBanners/insert",
                       headers={**h, "Content-Type": "image/png"}, data=banner.read_bytes(), timeout=120)
    if up.ok:
        branding.setdefault("image", {})["bannerExternalUrl"] = up.json()["url"]
    else:
        print(f"Banner: falhou ({up.status_code}) {up.text[:150]}")
    upd = requests.put("https://www.googleapis.com/youtube/v3/channels", params={"part": "brandingSettings"},
                       headers=h, json={"id": ch["id"], "brandingSettings": branding}, timeout=60)
    print("Banner e descrição: " + ("OK" if upd.ok else f"falhou ({upd.status_code}) {upd.text[:200]}"))
    dados = json.loads(creds.to_json())
    destino = RAIZ / "credenciais-nuvem" / f"youtube_token_{canal}.enc"
    destino.parent.mkdir(exist_ok=True)
    subprocess.run([OPENSSL, "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-salt", "-out", str(destino),
                    "-pass", "env:CHAVE_TOKENS"], input=json.dumps(dados).encode(), check=True,
                   env={**os.environ, "CHAVE_TOKENS": dados["client_secret"] + ":tokens-canais"})
    print(f"Token cifrado em {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
