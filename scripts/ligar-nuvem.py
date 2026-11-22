"""Passa o agente de Shorts para a nuvem (GitHub Actions): corre sozinho às 10:00 e 19:00, com o PC desligado.

Faz tudo de uma vez (precisa do GitHub CLI com login feito: gh auth login --scopes workflow):
  1. cria o site SEU_USUARIO.github.io com a página inicial e a política de privacidade (pedidas pelo Google OAuth);
  2. cria o repositório privado "olho-do-misterio" e liga o horário no .github/workflows/agente-shorts.yml;
  3. envia o projeto (git push) e guarda as chaves do .env e o token do YouTube nos segredos do repositório;
  4. desliga o agendamento deste PC (senão publica a dobrar).

Uso (na pasta do projeto):
  .venv\\Scripts\\python.exe -X utf8 scripts\\ligar-nuvem.py              tudo
  .venv\\Scripts\\python.exe -X utf8 scripts\\ligar-nuvem.py --so-token   só atualiza o segredo YOUTUBE_TOKEN_JSON
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
WORKFLOW = RAIZ / ".github" / "workflows" / "agente-shorts.yml"
TOKEN_YT = RAIZ / "credenciais" / "youtube_token.json"
CANAL = "Olho do Mistério"
SEGREDOS = ["GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "PIXABAY_API_KEY",
            "PEXELS_API_KEY", "HIGGSFIELD_API_KEY_ID", "HIGGSFIELD_API_KEY_SECRET", "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_API_TOKEN", "ELEVENLABS_API_KEY", "CONTATO_UA"]
VARIAVEIS = ["AGENTE_NICHO", "VISUAL_MODO", "HIGGSFIELD_ANIMAR", "EDGE_VOICE", "IDIOMA", "YOUTUBE_PRIVACIDADE",
             "YOUTUBE_PLAYLIST_ID"]


def ok(m: str) -> None:
    print(f"  [ok] {m}", flush=True)


def aviso(m: str) -> None:
    print(f"  [!]  {m}", flush=True)


def parar(m: str) -> None:
    print(f"\n{m}", flush=True)
    sys.exit(1)


def titulo(m: str) -> None:
    print(f"\n== {m}", flush=True)


def achar_gh() -> str:
    for c in (shutil.which("gh"), r"C:\Program Files\GitHub CLI\gh.exe"):
        if c and Path(c).exists():
            return c
    parar("Falta o GitHub CLI: instala-o (winget install GitHub.cli) e corre: gh auth login --scopes workflow")
    return ""


GH = achar_gh()


def gh(*args: str, entrada: str | None = None, verificar: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run([GH, *args], input=entrada, capture_output=True, text=True, encoding="utf-8", cwd=RAIZ)
    if verificar and r.returncode != 0:
        parar(f"gh {' '.join(args[:3])} falhou: {(r.stderr or r.stdout).strip()[:400]}")
    return r


def git(*args: str, verificar: bool = True) -> subprocess.CompletedProcess:
    # usa o login do gh para o push, sem mexer na configuração global do git
    ajudante = "!\"" + GH.replace("\\", "/") + "\" auth git-credential"
    cmd = ["git", "-c", "credential.https://github.com.helper=", "-c",
           f"credential.https://github.com.helper={ajudante}", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=RAIZ)
    if verificar and r.returncode != 0:
        parar(f"git {' '.join(args[:2])} falhou: {(r.stderr or r.stdout).strip()[:400]}")
    return r


def existe(caminho_api: str) -> bool:
    return gh("api", caminho_api, verificar=False).returncode == 0


def ler_env() -> dict[str, str]:
    valores: dict[str, str] = {}
    for nome in ("config.env", ".env"):  # .env ganha
        arq = RAIZ / nome
        if not arq.exists():
            continue
        for linha in arq.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(r"^\s*([A-Z0-9_]+)\s*=\s*(.*)$", linha)
            if m:
                v = m.group(2).strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                    v = v[1:-1]
                elif " #" in v:
                    v = v.split(" #", 1)[0].strip()
                valores[m.group(1)] = v
    return valores


# ---------------------------------------------------------------- site com a política de privacidade
def pagina(titulo_pag: str, corpo: str) -> str:
    return f"""<!doctype html>
<html lang="pt">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{titulo_pag}</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 720px; margin: 0 auto;
         padding: 32px 16px 64px; line-height: 1.6; color: #1d1d1f; background: #fff; }}
  h1 {{ font-size: 1.8rem; margin-bottom: .2rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 2rem; }}
  a {{ color: #5b3fd1; }}
  .meta {{ color: #666; font-size: .9rem; }}
  footer {{ margin-top: 3rem; font-size: .9rem; color: #666; }}
  @media (prefers-color-scheme: dark) {{ body {{ color: #eee; background: #111; }} a {{ color: #a995ff; }} }}
</style>
</head>
<body>
{corpo}
</body>
</html>
"""


def html_inicio(login: str) -> str:
    return pagina(CANAL, f"""<h1>{CANAL}</h1>
<p class="meta">Canal de vídeos curtos sobre mistérios, enigmas e histórias por explicar.</p>
<p>Esta página apresenta a aplicação <strong>{CANAL}</strong>, uma ferramenta de uso pessoal que prepara
vídeos curtos (Shorts) e os publica no canal do YouTube do próprio autor, através da API do YouTube.</p>
<p>A aplicação não é um serviço público: só é usada pelo dono do canal e não pede dados a outras pessoas.</p>
<ul>
  <li><a href="privacidade.html">Política de privacidade</a></li>
  <li><a href="termos.html">Termos de utilização</a></li>
</ul>
<footer>Contacto: <a href="https://github.com/{login}">github.com/{login}</a></footer>""")


def html_privacidade(login: str) -> str:
    hoje = date.today().strftime("%d/%m/%Y")
    return pagina(f"Política de privacidade · {CANAL}", f"""<h1>Política de privacidade</h1>
<p class="meta">{CANAL} · última atualização: {hoje}</p>

<h2>1. O que é esta aplicação</h2>
<p>{CANAL} é uma ferramenta de uso pessoal que cria vídeos curtos e os publica no canal do YouTube do seu
autor. Usa os Serviços de API do YouTube (YouTube API Services). Ao usá-la, aceita também os
<a href="https://www.youtube.com/t/terms">Termos de Serviço do YouTube</a> e a
<a href="https://policies.google.com/privacy">Política de Privacidade da Google</a>.</p>

<h2>2. Que dados usa</h2>
<p>Com a autorização do dono do canal (login Google/OAuth), a aplicação acede apenas a:</p>
<ul>
  <li>enviar vídeos, títulos, descrições, legendas e capas para o canal autorizado;</li>
  <li>ler informação básica desse canal (por exemplo, as playlists e os vídeos já publicados) para organizar os envios.</li>
</ul>
<p>A aplicação não recolhe dados de espectadores nem de outros utilizadores, não usa cookies nem
ferramentas de análise e não mostra publicidade.</p>

<h2>3. Como os dados são guardados</h2>
<p>O token de acesso fica guardado de forma privada (no computador do autor e nos segredos encriptados de um
repositório privado do GitHub), apenas para permitir as publicações automáticas. Não é partilhado com
terceiros nem vendido.</p>

<h2>4. Partilha com terceiros</h2>
<p>Os vídeos e os seus textos são enviados à Google/YouTube para serem publicados. Os textos dos vídeos são
gerados com serviços de inteligência artificial, que não recebem dados pessoais nem dados da conta do YouTube.</p>

<h2>5. Como retirar o acesso</h2>
<p>O acesso pode ser revogado a qualquer momento na página de
<a href="https://myaccount.google.com/permissions">permissões da Conta Google</a>
(<a href="https://security.google.com/settings/security/permissions">security.google.com/settings/security/permissions</a>).
Depois disso, a aplicação deixa de conseguir publicar e o token guardado é apagado.</p>

<h2>6. Alterações e contacto</h2>
<p>Esta política pode ser atualizada; a data no topo indica a versão em vigor. Dúvidas:
<a href="https://github.com/{login}">github.com/{login}</a>.</p>

<footer><a href="index.html">Início</a> · <a href="termos.html">Termos de utilização</a></footer>""")


def html_termos(login: str) -> str:
    return pagina(f"Termos de utilização · {CANAL}", f"""<h1>Termos de utilização</h1>
<p class="meta">{CANAL}</p>
<p>{CANAL} é uma ferramenta de uso pessoal do dono do canal, para criar e publicar os seus próprios vídeos no
YouTube. Ao usá-la aceita os <a href="https://www.youtube.com/t/terms">Termos de Serviço do YouTube</a>.
É fornecida tal como está, sem garantias. Dúvidas: <a href="https://github.com/{login}">github.com/{login}</a>.</p>
<footer><a href="index.html">Início</a> · <a href="privacidade.html">Política de privacidade</a></footer>""")


def gravar_ficheiro(repo: str, caminho: str, conteudo: str, so_criar: bool = False) -> None:
    atual = gh("api", f"repos/{repo}/contents/{caminho}", verificar=False)
    sha = json.loads(atual.stdout).get("sha") if atual.returncode == 0 else None
    if sha and so_criar:
        ok(f"{caminho} já existia (mantido)")
        return
    corpo = {"message": f"{caminho}: {CANAL}", "content": base64.b64encode(conteudo.encode("utf-8")).decode()}
    if sha:
        corpo["sha"] = sha
    gh("api", "-X", "PUT", f"repos/{repo}/contents/{caminho}", "--input", "-", entrada=json.dumps(corpo))
    ok(f"{caminho} publicado")


def criar_site(login: str) -> str:
    repo = f"{login}/{login}.github.io"
    if existe(f"repos/{repo}"):
        ok(f"repositório {repo} já existe")
    else:
        gh("repo", "create", repo, "--public", "--description", f"Site do {CANAL} (página inicial e privacidade)")
        ok(f"repositório {repo} criado")
    gravar_ficheiro(repo, "index.html", html_inicio(login), so_criar=True)
    gravar_ficheiro(repo, "privacidade.html", html_privacidade(login))
    gravar_ficheiro(repo, "termos.html", html_termos(login), so_criar=True)
    if not existe(f"repos/{repo}/pages"):
        ramo = json.loads(gh("api", f"repos/{repo}").stdout).get("default_branch") or "main"
        gh("api", "-X", "POST", f"repos/{repo}/pages", "-f", f"source[branch]={ramo}", "-f", "source[path]=/",
           verificar=False)
    url = f"https://{login}.github.io/privacidade.html"
    print(f"  ...  à espera que o GitHub Pages publique {url}", flush=True)
    for _ in range(40):  # até ~4 min
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                if r.status == 200 and b"Pol\xc3\xadtica de privacidade" in r.read():
                    ok("site no ar")
                    break
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(6)
    else:
        aviso("o site ainda não respondeu; o GitHub Pages pode demorar mais uns minutos")
    return f"https://{login}.github.io"


# ---------------------------------------------------------------- repositório privado e horário
def ligar_horario() -> bool:
    texto = WORKFLOW.read_text(encoding="utf-8")
    novo = re.sub(r"(?m)^(\s*)#\s?(schedule:)\s*$", r"\1\2", texto)
    novo = re.sub(r"(?m)^(\s*)#\s?(\s*- cron:)", r"\1\2", novo)
    novo = novo.replace(
        '  # O agente corre no PC principal (scripts/ativar-agente). Para o passar para a nuvem, desliga-o no PC\n'
        '  # (ativar-agente --desativar) e tira o "#" das duas linhas abaixo; ligar os dois publica a dobrar.\n',
        '  # O agente corre aqui na nuvem (ligado por scripts/ligar-nuvem.py). Não o agendes também no PC\n'
        '  # (scripts/ativar-agente), senão publica a dobrar.\n')
    if novo == texto:
        return False
    WORKFLOW.write_text(novo, encoding="utf-8", newline="\n")
    return True


def enviar_projeto(login: str, nome: str) -> str:
    repo = f"{login}/{nome}"
    if existe(f"repos/{repo}"):
        info = json.loads(gh("api", f"repos/{repo}").stdout)
        if not info.get("private"):
            parar(f"O repositório {repo} já existe e é PÚBLICO: torna-o privado no GitHub antes de continuar.")
        ok(f"repositório privado {repo} já existe")
    else:
        gh("repo", "create", repo, "--private", "--description", f"Agente de Shorts do canal {CANAL}")
        ok(f"repositório privado {repo} criado")

    if ligar_horario():
        ok("horário ligado no workflow (10:00 e 19:00 UTC)")
    else:
        ok("horário já estava ligado no workflow")
    git("add", ".github/workflows/agente-shorts.yml", "scripts/ligar-nuvem.py")
    if git("diff", "--cached", "--quiet", verificar=False).returncode != 0:
        quem = [] if git("config", "user.name", verificar=False).stdout.strip() else \
            ["-c", f"user.name={login}", "-c", f"user.email={login}@users.noreply.github.com"]
        git(*quem, "commit", "-m", "Agente na nuvem: horário diário no GitHub Actions e script ligar-nuvem")
        ok("alterações guardadas num commit")

    url = f"https://github.com/{repo}.git"
    remotos = git("remote").stdout.split()
    atual = git("remote", "get-url", "origin", verificar=False).stdout.strip() if "origin" in remotos else ""
    if atual.rstrip("/").removesuffix(".git").lower() != url.removesuffix(".git").lower():
        if "origin" in remotos:
            if "antigo" in remotos:
                git("remote", "remove", "antigo")
            git("remote", "rename", "origin", "antigo")
            aviso(f"o remoto antigo ({atual}) passou a chamar-se 'antigo'")
        git("remote", "add", "origin", url)
    ramo = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or "main"
    git("push", "-u", "origin", f"{ramo}:main")
    ok(f"projeto enviado para {repo}")
    return repo


# ---------------------------------------------------------------- segredos
def token_do_canal(canal: str) -> tuple[Path, str]:
    """Ficheiro do token do YouTube e nome do segredo no GitHub de cada canal (canais/<canal>.env)."""
    if not canal or canal == "misterio":
        return TOKEN_YT, "YOUTUBE_TOKEN_JSON"
    perfil = RAIZ / "canais" / f"{canal}.env"
    if not perfil.exists():
        parar(f"canal '{canal}' não existe (perfis em canais/)")
    caminho = f"credenciais/youtube_token_{canal}.json"
    for linha in perfil.read_text(encoding="utf-8").splitlines():
        if linha.strip().startswith("YOUTUBE_TOKEN="):
            caminho = linha.split("=", 1)[1].strip()
    return RAIZ / caminho, f"YOUTUBE_TOKEN_JSON_{canal.upper()}"


def guardar_segredos(repo: str, so_token: bool, canal: str = "") -> None:
    enviados = 0
    if not so_token:
        env = ler_env()
        for nome in SEGREDOS:  # os valores nunca são impressos
            if env.get(nome):
                gh("secret", "set", nome, "--repo", repo, entrada=env[nome])
                ok(f"segredo {nome}")
                enviados += 1
        for nome in VARIAVEIS:
            if env.get(nome):
                gh("variable", "set", nome, "--repo", repo, "--body", env[nome])
                ok(f"variável {nome}")
        if not env.get("GEMINI_API_KEY"):
            aviso("falta GEMINI_API_KEY no .env: o agente precisa dela na nuvem")
    token, segredo = token_do_canal(canal)
    if token.exists():
        dados = json.loads(token.read_text(encoding="utf-8"))
        if not dados.get("refresh_token"):
            parar(f"{token.relative_to(RAIZ)} não tem refresh_token: refaz o login (main.py youtube-login).")
        gh("secret", "set", segredo, "--repo", repo, entrada=token.read_text(encoding="utf-8"))
        ok(f"segredo {segredo}")
        enviados += 1
    else:
        extra = f"--canal {canal} " if canal else ""
        aviso(f"sem {token.relative_to(RAIZ)}: corre 'main.py {extra}youtube-login' e depois este script com "
              f"{extra}--so-token")
    print(f"  {enviados} segredo(s) guardados em {repo}", flush=True)


def desligar_pc() -> None:
    if sys.platform != "win32":
        return
    ps = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    try:
        r = subprocess.run([str(ps) if ps.exists() else "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                            "-File", str(RAIZ / "scripts" / "ativar-agente.ps1"), "-Desativar"],
                           capture_output=True, text=True, cwd=RAIZ)
    except OSError as exc:
        aviso(f"não consegui desligar o agendamento do PC ({exc}): corre scripts\\ativar-agente.ps1 -Desativar")
        return
    if r.returncode == 0:
        ok("agendamento do PC desligado (a nuvem trata disso agora)")
    else:
        aviso(f"não consegui desligar o agendamento do PC: {(r.stderr or r.stdout).strip()[:200]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="olho-do-misterio", help="nome do repositório privado (padrão: olho-do-misterio)")
    p.add_argument("--so-token", action="store_true", help="só atualiza o segredo do token do YouTube")
    p.add_argument("--canal", default="", help="canal de canais/<nome>.env (ex.: explica); padrão: Olho do Mistério")
    args = p.parse_args()

    r = gh("api", "user", "-q", ".login", verificar=False)
    login = r.stdout.strip()
    if r.returncode != 0 or not login:
        parar("O GitHub CLI não tem login. Corre: gh auth login --scopes workflow")
    ok(f"GitHub: {login}")

    if args.so_token:
        titulo("Token do YouTube" + (f" (canal {args.canal})" if args.canal else ""))
        guardar_segredos(f"{login}/{args.repo}", so_token=True, canal=args.canal)
        return

    titulo("1. Site com a política de privacidade")
    site = criar_site(login)
    titulo("2. Repositório privado e envio do projeto")
    repo = enviar_projeto(login, args.repo)
    titulo("3. Segredos")
    guardar_segredos(repo, so_token=False)
    titulo("4. PC")
    desligar_pc()

    print(f"""
Pronto. O agente corre sozinho no GitHub Actions às 10:00 e 19:00 (UTC = hora de Portugal no inverno).
  Repositório:            https://github.com/{repo}
  Execuções:              https://github.com/{repo}/actions
  Página inicial:         {site}/
  Política de privacidade: {site}/privacidade.html
  Domínio autorizado:     {login}.github.io
Para o Google OAuth (console.cloud.google.com/auth/branding) usa estes três endereços.""")


if __name__ == "__main__":
    main()
