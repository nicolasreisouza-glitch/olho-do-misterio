"""Liga um canal novo do YouTube à automação SEM o PC (corre no GitHub Actions).

Passo 1 (link):   gera o link de autorização do Google para o canal escolhido.
Passo 2 (trocar): recebe o endereço para onde o Google redirecionou (http://localhost…?code=…), troca o código por um
                  token, confirma o nome do canal, põe banner/descrição/palavras-chave e guarda o token CIFRADO em
                  credenciais-nuvem/youtube_token_<canal>.enc (a chave é o client_secret, que só existe nos Secrets).

Usa o mesmo cliente OAuth do Olho do Mistério (segredo YOUTUBE_TOKEN_JSON). Uso:
  python scripts/ligar_canal_nuvem.py link ese
  python scripts/ligar_canal_nuvem.py trocar ese "http://localhost:8765/?state=ese&code=…"
"""
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

import requests

RAIZ = Path(__file__).resolve().parent.parent
REDIRECT = "http://localhost:8765/"
ESCOPOS = ["https://www.googleapis.com/auth/youtube.upload",
           "https://www.googleapis.com/auth/youtube.readonly",
           "https://www.googleapis.com/auth/youtube.force-ssl"]
MARCA = {
    "ese": {
        "descricao": "E se o Sol desaparecesse? E se a Terra parasse de girar? Cenários impossíveis explicados com "
                     "ciência, animação e muita curiosidade. Novo vídeo todos os dias ao meio-dia.",
        "palavras": '"e se" ciência curiosidades "what if" espaço universo explicação animação',
    },
    "guerra": {
        "descricao": "As batalhas e guerras que mudaram o mundo, contadas com mapas animados. Estratégia, traições e "
                     "reviravoltas da história, explicadas do início ao fim. Novo vídeo todos os dias ao meio-dia.",
        "palavras": "história guerra batalha mapas animação documentário estratégia countryballs",
    },
}


def cliente() -> tuple[str, str]:
    dados = json.loads(os.environ["YOUTUBE_TOKEN_JSON"])
    return dados["client_id"], dados["client_secret"]


def link(canal: str) -> None:
    cid, _ = cliente()
    q = {"client_id": cid, "redirect_uri": REDIRECT, "response_type": "code", "scope": " ".join(ESCOPOS),
         "access_type": "offline", "prompt": "select_account consent", "state": canal}
    print("LINK_AUTORIZACAO=" + "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode(q))


def trocar(canal: str, endereco: str) -> None:
    cid, segredo = cliente()
    params = urllib.parse.parse_qs(urllib.parse.urlparse(endereco.strip()).query)
    codigo = (params.get("code") or [""])[0]
    if not codigo:
        raise SystemExit("O endereço não tem ?code=… (copia o endereço inteiro da página que não abriu).")
    r = requests.post("https://oauth2.googleapis.com/token", timeout=30, data={
        "code": codigo, "client_id": cid, "client_secret": segredo, "redirect_uri": REDIRECT,
        "grant_type": "authorization_code"})
    if r.status_code != 200:
        raise SystemExit(f"O Google recusou o código ({r.status_code}): {r.json().get('error_description', r.text[:200])}"
                         " — o código só vale uns minutos e uma vez; gera um link novo.")
    tok = r.json()
    if not tok.get("refresh_token"):
        raise SystemExit("O Google não devolveu refresh_token; gera um link novo e autoriza outra vez.")
    h = {"Authorization": f"Bearer {tok['access_token']}"}
    canais = requests.get("https://www.googleapis.com/youtube/v3/channels", headers=h, timeout=30,
                          params={"part": "snippet,brandingSettings", "mine": "true"}).json().get("items", [])
    if not canais:
        raise SystemExit("Esta conta não tem canal do YouTube: cria o canal e autoriza outra vez escolhendo-o.")
    ch = canais[0]
    print(f"CANAL_LIGADO={ch['snippet']['title']} ({ch['id']})")
    # identidade visual: banner + descrição + palavras-chave (a foto de perfil só se muda no YouTube)
    try:
        marca = MARCA.get(canal, {})
        banner = RAIZ / "assets" / "canais" / canal / "banner.png"
        branding = ch.get("brandingSettings") or {}
        branding.setdefault("channel", {})
        if marca:
            branding["channel"]["description"] = marca["descricao"]
            branding["channel"]["keywords"] = marca["palavras"]
            branding["channel"]["defaultLanguage"] = "pt"
        if banner.exists():
            up = requests.post("https://www.googleapis.com/upload/youtube/v3/channelBanners/insert",
                               headers={**h, "Content-Type": "image/png"}, data=banner.read_bytes(), timeout=120)
            if up.ok:
                branding.setdefault("image", {})["bannerExternalUrl"] = up.json()["url"]
        upd = requests.put("https://www.googleapis.com/youtube/v3/channels", params={"part": "brandingSettings"},
                           headers=h, json={"id": ch["id"], "brandingSettings": branding}, timeout=60)
        print("Banner e descrição: " + ("OK" if upd.ok else f"falhou ({upd.status_code}) {upd.text[:150]}"))
    except Exception as exc:  # noqa: BLE001 - a identidade visual não pode impedir a ligação
        print(f"Banner e descrição: falhou ({exc})")
    cred = {"token": tok["access_token"], "refresh_token": tok["refresh_token"],
            "token_uri": "https://oauth2.googleapis.com/token", "client_id": cid, "client_secret": segredo,
            "scopes": ESCOPOS, "universe_domain": "googleapis.com", "account": ""}
    destino = RAIZ / "credenciais-nuvem" / f"youtube_token_{canal}.enc"
    destino.parent.mkdir(exist_ok=True)
    subprocess.run(["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-salt", "-out", str(destino),
                    "-pass", "env:CHAVE_TOKENS"], input=json.dumps(cred).encode(), check=True,
                   env={**os.environ, "CHAVE_TOKENS": segredo + ":tokens-canais"})
    print(f"Token cifrado em {destino.relative_to(RAIZ)}")


if __name__ == "__main__":
    modo, canal = sys.argv[1], sys.argv[2]
    if modo == "link":
        link(canal)
    else:
        trocar(canal, sys.argv[3])
