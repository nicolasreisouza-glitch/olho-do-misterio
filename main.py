#!/usr/bin/env python3
"""Shorts Factory — fábrica de Shorts virais em 9:16.

Sem argumentos abre o menu interativo. Exemplos de uso direto:

  python main.py demo                                   # clipes de teste offline
  python main.py ranking --clipes-dir input/demo --titulo "TOP 5 *CLIPES* | mais *HIPNÓTICOS*"
  python main.py ranking --tema "defesas impossíveis de goleiro"   # busca + baixa via yt-dlp
  python main.py animado --tema "Ponto Nemo"
  python main.py ideias --modelo ranking --nicho futebol
  python main.py verificar
  python main.py agente                                  # agente autônomo: pensa, cria e publica 1 Short
  python main.py agente --agendar 10:00,19:00            # roda sozinho todo dia nesses horários
  python main.py youtube-login                           # conecta o canal (uma vez)
  python main.py nuvem                                   # envia chaves e token para o GitHub (rodar na nuvem)
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("A Shorts Factory precisa do Python 3.10 ou mais novo.")

from modules.config import load_config  # noqa: E402
from modules.logger import ShortsError, banner, get_logger, setup_logging  # noqa: E402

log = get_logger("main")


# ================================================================= comandos
def cmd_ranking(args, cfg) -> Path:
    from modules.pipeline import gerar_ranking
    urls = list(args.urls or [])
    if args.urls_arquivo:
        urls += [l.strip() for l in Path(args.urls_arquivo).read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.startswith("#")]
    legendas = [l.strip() for l in args.legendas.split("|")] if args.legendas else None
    return gerar_ranking(cfg, tema=args.tema, titulo=args.titulo, top=args.top, urls=urls or None,
                         clipes_dir=args.clipes_dir, busca=args.busca, ordem=args.ordem, legendas=legendas,
                         max_seg=args.max_seg, fundo=args.fundo, musica=args.musica, efeitos=not args.sem_efeitos,
                         nicho=args.nicho or "", seed=args.seed)


def cmd_animado(args, cfg) -> Path:
    from modules.pipeline import gerar_animado
    return gerar_animado(cfg, tema=args.tema, duracao=args.duracao, roteiro_arquivo=args.roteiro,
                         nicho=args.nicho or "", musica=args.musica, sem_musica=args.sem_musica)


def cmd_ideias(args, cfg) -> None:
    from modules.llm import LLM
    from modules.research import Pesquisador
    llm = LLM(cfg)
    pesq = Pesquisador(llm)
    banner(f"Ideias virais · {args.modelo} · IA: {llm.descricao}")
    if args.modelo == "ranking":
        for i, ideia in enumerate(pesq.ideias_ranking(args.nicho or "", args.quantidade, args.top), 1):
            print(f"{i:>2}. {ideia.titulo}\n    busca: {ideia.busca}" + (f"\n    {ideia.por_que}" if ideia.por_que else ""))
    else:
        for i, tema in enumerate(pesq.ideias_animado(args.nicho or "", args.quantidade), 1):
            print(f"{i:>2}. {tema}")


def cmd_demo(args, cfg) -> None:
    from modules.downloader import Baixador
    pasta = Path(args.pasta)
    Baixador(cfg).gerar_demo(pasta, args.quantidade)
    print(f"\nClipes de teste em: {pasta}\nAgora rode:\n  python main.py ranking --clipes-dir {pasta.as_posix()} "
          f"--titulo \"TOP {args.quantidade} *CLIPES* | mais *HIPNÓTICOS*\"")


def cmd_formatar(args, cfg) -> None:
    from modules.editor import formatar_9x16
    entrada = Path(args.entrada)
    saida = Path(args.saida) if args.saida else cfg.output_dir / f"{entrada.stem}_9x16.mp4"
    formatar_9x16(cfg, entrada, saida, args.fundo)
    log.info(f"Pronto: {saida}")


def cmd_agente(args, cfg) -> None:
    from modules.config import load_config
    from modules.explicativo import criar_agente
    from modules.scheduler import agendar, trava

    def rodada() -> None:
        agente = criar_agente(load_config())  # recarrega o .env a cada rodada (formato vem do perfil do canal)
        duracao = args.duracao or agente.cfg.agente_duracao
        for i in range(max(1, args.quantidade)):
            em = datetime.fromisoformat(args.publicar_em.replace("Z", "+00:00")) if args.publicar_em else None
            agente.executar(nicho=args.nicho, tema=args.tema if i == 0 else None, duracao=duracao,
                            publicar=not args.nao_publicar, privacidade=args.privacidade, publicar_em=em)

    if args.agendar is not None:
        horarios = [h for h in (args.agendar or cfg.agente_horarios).split(",") if h.strip()]
        agendar(cfg, horarios, rodada)
    else:
        with trava(cfg):
            rodada()


def cmd_semanal(args, cfg) -> None:
    from modules.semanal import analisar
    atual = analisar(cfg)
    print(f"\n{atual['resumo']}\n")
    for k in ("o_que_funciona", "temas_prioritarios", "experimentos"):
        print(k.replace("_", " ").upper())
        for i in atual[k]:
            print(f"  - {i}")


def cmd_longo(args, cfg) -> None:
    from modules.config import load_config
    from modules.longo import AgenteLongo
    from modules.scheduler import agendar, trava

    def rodada() -> None:
        em = datetime.fromisoformat(args.publicar_em.replace("Z", "+00:00")) if args.publicar_em else None
        AgenteLongo(load_config(), args.perfil).executar(nicho=args.nicho, tema=args.tema, minutos=args.minutos,
                                                         publicar=not args.nao_publicar, privacidade=args.privacidade,
                                                         preparar=args.preparar, retomar=args.retomar,
                                                         imagens=args.imagens, publicar_em=em)

    if args.agendar is not None:
        agendar(cfg, [h for h in (args.agendar or "15:00").split(",") if h.strip()], rodada)
    else:
        from dataclasses import replace
        # cada canal tem a sua trava: o de guerras e o de "E se…?" podem correr ao mesmo tempo
        with trava(replace(cfg, output_dir=cfg.output_dir / f"trava_{args.perfil or 'longo'}")):
            rodada()


def cmd_youtube_login(args, cfg) -> None:
    from modules.youtube import YouTube
    if cfg.canal:
        log.info(f"Canal '{cfg.canal}': escolha no navegador a conta e o CANAL do YouTube deste perfil.")
    YouTube(cfg).login()
    log.info(f"YouTube conectado (token em {cfg.youtube_token}). O agente já pode publicar sozinho.")


SEGREDOS_NUVEM = ["GEMINI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "PIXABAY_API_KEY",
                  "PEXELS_API_KEY",
                  "HIGGSFIELD_API_KEY_ID", "HIGGSFIELD_API_KEY_SECRET", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
                  "ELEVENLABS_API_KEY", "CONTATO_UA"]
VARIAVEIS_NUVEM = ["AGENTE_NICHO", "VISUAL_MODO", "HIGGSFIELD_ANIMAR", "EDGE_VOICE", "IDIOMA", "YOUTUBE_PRIVACIDADE",
                   "YOUTUBE_PLAYLIST_ID"]


def cmd_nuvem(args, cfg) -> None:
    """Cadastra as chaves do .env e o token do YouTube como segredos do repositório (GitHub Actions)."""
    import os
    gh = shutil.which("gh")
    if not gh:
        raise ShortsError("Instale o GitHub CLI (cli.github.com) e rode 'gh auth login' — ou cadastre os segredos "
                          "manualmente pelo site (README, seção 'Rodar na nuvem').")
    repo = args.repo
    if not repo:
        r = subprocess.run([gh, "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
                           capture_output=True, text=True, cwd=cfg.root)
        repo = r.stdout.strip()
    if not repo:
        raise ShortsError("Não identifiquei o repositório. Use: python main.py nuvem --repo SEU_USUARIO/shorts-factory")
    banner(f"Enviando configuração para {repo}")

    def enviar(tipo: str, nome: str, valor: str) -> None:
        cmd = [gh, tipo, "set", nome, "--repo", repo] + (["--body", valor] if tipo == "variable" else [])
        r = subprocess.run(cmd, input=None if tipo == "variable" else valor, capture_output=True, text=True)
        if r.returncode != 0:
            raise ShortsError(f"gh {tipo} set {nome} falhou: {r.stderr.strip()[:200]}")
        log.info(f"✔ {'segredo' if tipo == 'secret' else 'variável'} {nome}")

    enviados = 0
    for nome in SEGREDOS_NUVEM:  # valores nunca são impressos
        valor = os.environ.get(nome, "").strip()
        if valor:
            enviar("secret", nome, valor)
            enviados += 1
    token = cfg.caminho(cfg.youtube_token)
    if token.exists():
        enviar("secret", "YOUTUBE_TOKEN_JSON", token.read_text(encoding="utf-8"))
        enviados += 1
    else:
        log.warning("Sem token do YouTube: rode 'python main.py youtube-login' antes para publicar pela nuvem.")
    for nome in VARIAVEIS_NUVEM:
        valor = os.environ.get(nome, "").strip()
        if valor:
            enviar("variable", nome, valor)
    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        log.warning("Nenhuma chave de IA enviada: o agente precisa de GEMINI_API_KEY no .env.")
    print(f"\n{enviados} segredo(s) enviados. Agora, no GitHub: aba Actions → 'Agente de Shorts' → 'Run workflow' "
          "para testar. Depois ele roda sozinho nos horários do arquivo .github/workflows/agente-shorts.yml.")


def cmd_verificar(args, cfg) -> bool:
    banner("Verificação do ambiente")
    ok = True

    def linha(nome: str, status: bool, detalhe: str = "", obrigatorio: bool = True) -> None:
        nonlocal ok
        icone = "✔" if status else ("✖" if obrigatorio else "–")
        print(f"  {icone} {nome:<22} {detalhe}")
        if obrigatorio and not status:
            ok = False

    linha("Python", True, sys.version.split()[0])
    for exe in ("ffmpeg", "ffprobe"):
        caminho = shutil.which(exe)
        versao = ""
        if caminho:
            versao = subprocess.run([caminho, "-version"], capture_output=True, text=True).stdout.split("\n")[0][:60]
        linha(exe, bool(caminho), versao or "não encontrado — instale o FFmpeg")
    for mod, nome, obrig in (("yt_dlp", "yt-dlp", True), ("moviepy", "moviepy", False), ("ffmpeg", "ffmpeg-python", False),
                             ("edge_tts", "edge-tts", True), ("PIL", "Pillow", True), ("numpy", "numpy", True),
                             ("requests", "requests", True), ("dotenv", "python-dotenv", False),
                             ("anthropic", "anthropic", False)):
        try:
            m = importlib.import_module(mod)
            versao = getattr(m, "__version__", "") or getattr(getattr(m, "version", None), "__version__", "")
            linha(nome, True, versao or "instalado", obrig)
        except ImportError:
            linha(nome, False, "pip install -r requirements.txt", obrig)
    runtimes = [r for r in ("deno", "node", "bun") if shutil.which(r)]
    linha("JS runtime (YouTube)", bool(runtimes), ", ".join(runtimes) or "instale Deno ou Node para downloads do YouTube",
          False)
    try:
        from modules.textfx import caminho_fonte
        linha("Fonte", True, Path(caminho_fonte()).name)
    except ShortsError as exc:
        linha("Fonte", False, str(exc))
    from modules.llm import LLM
    from modules.voice import Voz
    llm = LLM(cfg)
    linha("IA (roteiros)", llm.disponivel, llm.descricao, False)
    linha("Voz (ordem)", True, " → ".join(Voz(cfg).ordem()))
    linha("Pixabay (vídeos HD)", bool(cfg.pixabay_api_key), "ok" if cfg.pixabay_api_key else
          "sem chave: usa só Wikimedia/NASA (crie grátis em pixabay.com/api/docs)", False)
    from modules.render import workers_padrao
    linha("Render paralelo", True, f"{workers_padrao()} núcleo(s)")
    ia_img = ("Higgsfield (pago)" + (" + animação Kling" if cfg.higgsfield_animar else "") if cfg.higgsfield_key
              else "Cloudflare Workers AI" if cfg.cloudflare_api_token else "opcional (Higgsfield pago / Cloudflare grátis)")
    linha("IA de imagem", bool(cfg.higgsfield_key or cfg.cloudflare_api_token), f"{ia_img} · VISUAL_MODO={cfg.visual_modo}",
          False)
    from modules.youtube import YouTube
    yt = YouTube(cfg)
    linha("YouTube", yt.conectado, "conectado" if yt.conectado else
          ("credenciais OK; rode: python main.py youtube-login" if yt.segredo.exists() else
           f"sem {cfg.youtube_client_secrets} (veja o README)"), False)
    print("\n  " + ("Tudo certo para gerar vídeos." if ok else "Corrija os itens marcados com ✖."))
    return ok


# ==================================================================== menu
def _perguntar(texto: str, padrao: str = "") -> str:
    sufixo = f" [{padrao}]" if padrao else ""
    try:
        resposta = input(f"{texto}{sufixo}: ").strip()
    except EOFError:
        resposta = ""
    return resposta or padrao


def menu(cfg) -> None:
    from modules.llm import LLM
    from modules.pipeline import gerar_animado, gerar_ranking
    from modules.research import IDEIAS_ANIMADO_OFFLINE, Pesquisador
    while True:
        banner("SHORTS FACTORY")
        print("  1) Gerar Vídeo de Ranking   (Modelo A · clipes + Top N)")
        print("  2) Gerar Vídeo Animado      (Modelo B · animação papel 2.5D)")
        print("  3) Ver ideias virais")
        print("  4) Criar clipes de teste (demo offline)")
        print("  5) Verificar instalação")
        print("  6) 🤖 Agente autônomo (pensa, cria e publica um Short agora)")
        print("  7) 🤖 Agente agendado (roda sozinho todo dia)")
        print("  8) Conectar canal do YouTube")
        print("  0) Sair")
        escolha = _perguntar("\nEscolha", "1")
        try:
            if escolha == "1":
                print("\nDe onde vêm os clipes?\n  a) Pesquisar e baixar automaticamente (yt-dlp)\n"
                      "  b) Lista de links\n  c) Pasta com vídeos")
                fonte = _perguntar("Opção", "a").lower()
                top = int(_perguntar("Quantos clipes no ranking (Top N)", "5"))
                kwargs: dict = {"top": top}
                if fonte == "b":
                    print("Cole os links (um por linha, linha vazia para terminar). O 1º link = #1.")
                    urls = []
                    while True:
                        l = input("> ").strip()
                        if not l:
                            break
                        urls.append(l)
                    kwargs["urls"] = urls
                elif fonte == "c":
                    kwargs["clipes_dir"] = _perguntar("Pasta (arquivos em ordem alfabética = #1, #2…)", "input/demo")
                else:
                    kwargs["tema"] = _perguntar("Tema (vazio = a IA escolhe uma ideia viral)", "") or None
                titulo = _perguntar("Título (marque *destaques* e a quebra com |; vazio = automático)", "")
                kwargs["titulo"] = titulo or None
                ordem = _perguntar("Ordem de exibição (ex.: 4,2,5,3,1; vazio = automática com #1 no fim)", "")
                kwargs["ordem"] = ordem or None
                gerar_ranking(cfg, **kwargs)
            elif escolha == "2":
                if not LLM(cfg).disponivel:
                    print("\nSem chave de IA: temas embutidos disponíveis:")
                    for t in IDEIAS_ANIMADO_OFFLINE:
                        print(f"  - {t}")
                tema = _perguntar("Tema (vazio = aleatório/IA escolhe)", "")
                duracao = int(_perguntar("Duração alvo em segundos", "45"))
                gerar_animado(cfg, tema=tema or None, duracao=duracao)
            elif escolha == "3":
                modelo = _perguntar("Modelo (ranking/animado)", "ranking")
                nicho = _perguntar("Nicho (opcional)", "")
                pesq = Pesquisador(LLM(cfg))
                if modelo.startswith("r"):
                    for i, ideia in enumerate(pesq.ideias_ranking(nicho, 8), 1):
                        print(f"{i:>2}. {ideia.titulo}  (busca: {ideia.busca})")
                else:
                    for i, tema in enumerate(pesq.ideias_animado(nicho, 8), 1):
                        print(f"{i:>2}. {tema}")
            elif escolha == "4":
                from modules.downloader import Baixador
                Baixador(cfg).gerar_demo(cfg.input_dir / "demo", 5)
                print(f"Clipes criados em {cfg.input_dir / 'demo'}. Use a opção 1 → c → input/demo.")
            elif escolha == "5":
                cmd_verificar(None, cfg)
            elif escolha in ("6", "7"):
                nicho = _perguntar("Nicho do canal", cfg.agente_nicho)
                publicar = _perguntar("Publicar no YouTube? (s/n)", "s").lower().startswith("s")
                ns = argparse.Namespace(nicho=nicho, tema=None, duracao=45, nao_publicar=not publicar,
                                        privacidade=None, quantidade=1,
                                        agendar=(_perguntar("Horários (HH:MM separados por vírgula)", cfg.agente_horarios)
                                                 if escolha == "7" else None))
                cmd_agente(ns, cfg)
            elif escolha == "8":
                cmd_youtube_login(None, cfg)
            elif escolha == "0":
                return
            else:
                print("Opção inválida.")
        except ShortsError as exc:
            log.error(str(exc))
        except KeyboardInterrupt:
            print("\n(cancelado)")
        _perguntar("\nENTER para voltar ao menu")


# ===================================================================== CLI
def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shorts-factory", description="Fábrica de Shorts virais (ranking + animação). Outro canal: --canal NOME (perfis em canais/).")
    p.add_argument("-v", "--verbose", action="store_true", help="logs detalhados")
    sub = p.add_subparsers(dest="comando")

    r = sub.add_parser("ranking", help="Modelo A: Short de ranking com clipes")
    r.add_argument("--tema", help="tema do ranking (também vira a busca se não houver clipes)")
    r.add_argument("--titulo", help='título; marque *destaques* e a quebra com "|"')
    r.add_argument("--top", type=int, default=5, help="quantidade de clipes (padrão 5)")
    r.add_argument("--urls", nargs="*", help="links dos clipes em ordem de ranking (#1 primeiro)")
    r.add_argument("--urls-arquivo", help="arquivo .txt com um link por linha (#1 primeiro)")
    r.add_argument("--clipes-dir", help="pasta com vídeos locais (ordem alfabética = #1, #2…)")
    r.add_argument("--busca", help="consulta do YouTube para achar clipes (padrão: o tema)")
    r.add_argument("--ordem", help="ordem de exibição, ex.: 4,2,5,3,1 (tem que terminar em 1)")
    r.add_argument("--legendas", help='legendas por posição separadas por "|" (#1 primeiro)')
    r.add_argument("--max-seg", type=float, help="duração máxima de cada clipe (s)")
    r.add_argument("--fundo", choices=["blur", "cheio", "preto"], default="blur", help="como preencher o 9:16")
    r.add_argument("--musica", help="arquivo de trilha de fundo (opcional)")
    r.add_argument("--sem-efeitos", action="store_true", help="sem whoosh/pop nas transições")
    r.add_argument("--nicho", help="nicho para a IA sugerir a ideia")
    r.add_argument("--seed", type=int, help="semente da ordem aleatória (reprodutível)")

    a = sub.add_parser("animado", help="Modelo B: Short animado estilo papel 2.5D")
    a.add_argument("--tema", help="tema do vídeo (sem IA: use um dos temas embutidos)")
    a.add_argument("--duracao", type=int, default=45, help="duração alvo em segundos (padrão 45)")
    a.add_argument("--roteiro", help="usar seu roteiro: .txt (texto corrido) ou .json (formato da fábrica)")
    a.add_argument("--nicho", help="nicho para a IA escolher o tema")
    a.add_argument("--musica", help="trilha própria (padrão: trilha dark gerada por código)")
    a.add_argument("--sem-musica", action="store_true", help="sem trilha de fundo")

    i = sub.add_parser("ideias", help="lista ideias virais")
    i.add_argument("--modelo", choices=["ranking", "animado"], default="ranking")
    i.add_argument("--nicho")
    i.add_argument("--quantidade", type=int, default=8)
    i.add_argument("--top", type=int, default=5)

    d = sub.add_parser("demo", help="cria clipes de teste offline com o FFmpeg")
    d.add_argument("--pasta", default="input/demo")
    d.add_argument("--quantidade", type=int, default=5)

    f = sub.add_parser("formatar", help="converte um vídeo qualquer para 9:16")
    f.add_argument("entrada")
    f.add_argument("--saida")
    f.add_argument("--fundo", choices=["blur", "cheio"], default="blur")

    ag = sub.add_parser("agente", help="agente autônomo: pesquisa, cria, revisa e publica Shorts")
    ag.add_argument("--nicho", help="nicho do canal (padrão: AGENTE_NICHO do .env)")
    ag.add_argument("--tema", help="força um tema em vez de deixar o agente escolher")
    ag.add_argument("--duracao", type=int, help="duração alvo em segundos (padrão: AGENTE_DURACAO do canal, 45)")
    ag.add_argument("--quantidade", type=int, default=1, help="quantos Shorts por execução (padrão 1)")
    ag.add_argument("--nao-publicar", action="store_true", help="só gera, sem enviar ao YouTube")
    ag.add_argument("--privacidade", choices=["public", "unlisted", "private"], help="padrão: YOUTUBE_PRIVACIDADE")
    ag.add_argument("--publicar-em", metavar="ISO", help="sobe já em privado e o YouTube publica a esta hora (ex.: 2026-11-25T10:00:00Z)")
    ag.add_argument("--agendar", nargs="?", const="", metavar="HH:MM,HH:MM",
                    help="fica rodando e executa todo dia nesses horários (padrão: AGENTE_HORARIOS)")

    sub.add_parser("semanal", help="analisa o mercado de Shorts e o canal e grava as lições da semana")
    lg = sub.add_parser("longo", help="agente de VÍDEOS LONGOS (16:9, 1080p60): pesquisa, cria e publica")
    lg.add_argument("--nicho", help="nicho do canal (padrão: AGENTE_NICHO do .env)")
    lg.add_argument("--tema", help="força um tema")
    lg.add_argument("--perfil", choices=["guerra", "ese"],
                    help="canal: guerra (batalhas animadas, 18 min) ou ese ('E se…?', 10 min)")
    lg.add_argument("--minutos", type=int, help="duração alvo em minutos (padrão do perfil)")
    lg.add_argument("--nao-publicar", action="store_true", help="só gera, sem enviar ao YouTube")
    lg.add_argument("--privacidade", choices=["public", "unlisted", "private"])
    lg.add_argument("--publicar-em", metavar="ISO", help="sobe já em privado e o YouTube publica a esta hora")
    lg.add_argument("--preparar", action="store_true", help="só escreve a história e o prompts.txt")
    lg.add_argument("--retomar", help="pasta output/longo_... já com roteiro.json")
    lg.add_argument("--imagens", help="pasta com as imagens 001_..., 002_... do Google Flow")
    lg.add_argument("--agendar", nargs="?", const="", metavar="HH:MM", help="fica rodando e cria um por dia")

    sub.add_parser("youtube-login", help="conecta o canal do YouTube (abre o navegador uma vez)")
    nv = sub.add_parser("nuvem", help="envia chaves e token do YouTube para os segredos do GitHub (GitHub Actions)")
    nv.add_argument("--repo", help="usuario/repositorio (padrão: o repositório desta pasta)")
    sub.add_parser("verificar", help="confere dependências, chaves e fontes")
    sub.add_parser("menu", help="menu interativo (padrão)")
    return p


def _separar_canal(argv: list[str]) -> tuple[str, list[str]]:
    """Tira '--canal NOME' (ou --canal=NOME) de qualquer posição da linha de comando."""
    canal, resto, i = "", [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--canal" and i + 1 < len(argv):
            canal, i = argv[i + 1], i + 2
            continue
        if a.startswith("--canal="):
            canal = a.split("=", 1)[1]
        else:
            resto.append(a)
        i += 1
    return canal, resto


def main(argv: list[str] | None = None) -> int:
    import os
    from modules.config import aplicar_canal
    canal, argv = _separar_canal(list(sys.argv[1:] if argv is None else argv))
    args = construir_parser().parse_args(argv)
    setup_logging(args.verbose)
    try:
        # perfil do canal (canais/<nome>.env): --canal NOME ou a variável CANAL (usada no GitHub Actions)
        canal = aplicar_canal(canal or os.environ.get("CANAL", ""))
        if canal:
            log.info(f"Canal: {canal}")
        cfg = load_config()
        comandos = {"ranking": cmd_ranking, "animado": cmd_animado, "ideias": cmd_ideias, "demo": cmd_demo,
                    "formatar": cmd_formatar, "agente": cmd_agente, "longo": cmd_longo, "youtube-login": cmd_youtube_login,
                    "nuvem": cmd_nuvem, "semanal": cmd_semanal}
        if args.comando in comandos:
            comandos[args.comando](args, cfg)
        elif args.comando == "verificar":
            return 0 if cmd_verificar(args, cfg) else 1
        else:
            menu(cfg)
        return 0
    except ShortsError as exc:
        log.error(str(exc))
        return 1
    except KeyboardInterrupt:
        log.warning("Interrompido pelo usuário.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
