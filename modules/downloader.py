"""Busca, download e gestão de clipes (YouTube Shorts, TikTok e outros) via yt-dlp.

- `buscar()` pesquisa no YouTube e ordena pelos mais vistos (só clipes curtos);
- `baixar()` baixa um link (YouTube, Shorts, TikTok, Instagram…) com cache;
- `importar_pasta()` usa vídeos que você já tem;
- `gerar_demo()` cria clipes sintéticos com FFmpeg para testar sem internet.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("download")
EXTENSOES_VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


@dataclass
class Clipe:
    caminho: Path
    titulo: str
    url: str = ""
    views: int | None = None
    duracao: float = 0.0
    autor: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["caminho"] = str(self.caminho)
        d["arquivo"] = self.caminho.name
        return d


def _ytdlp():
    try:
        import yt_dlp
    except ImportError as exc:
        raise ShortsError("yt-dlp não está instalado. Rode: pip install -U yt-dlp") from exc
    return yt_dlp


class _LoggerYtDlp:
    """Leva as mensagens do yt-dlp para o nosso log (os erros já são reportados em português)."""

    def debug(self, msg: str) -> None:
        if not msg.startswith("[debug]"):
            log.debug(msg)

    def info(self, msg: str) -> None:
        log.debug(msg)

    def warning(self, msg: str) -> None:
        log.debug(f"yt-dlp: {msg}")

    def error(self, msg: str) -> None:
        log.debug(f"yt-dlp: {msg}")


def _erro_amigavel(msg: str) -> str:
    m = msg.lower()
    if "confirm you" in m and "bot" in m:
        return ("O YouTube pediu verificação anti-bot (comum em servidores/VPN). Rode no seu computador, "
                "ou exporte cookies do navegador e use YTDLP_COOKIES=cookies.txt (ou YTDLP_COOKIES_BROWSER=chrome).")
    if "429" in m:
        return "Muitas requisições (HTTP 429). Espere alguns minutos ou use cookies (YTDLP_COOKIES)."
    if "private" in m or "privado" in m:
        return "Vídeo privado ou removido."
    if "unsupported url" in m:
        return "Link não suportado pelo yt-dlp."
    if "requested format is not available" in m:
        return "Formato indisponível; atualize o yt-dlp (pip install -U yt-dlp)."
    return msg.strip().splitlines()[-1][:300]


class Baixador:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pasta = cfg.cache_dir / "clipes"
        self.pasta.mkdir(parents=True, exist_ok=True)

    def _opcoes(self, **extra) -> dict:
        opts: dict = {
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "retries": 3,
            "socket_timeout": 30,
            "noplaylist": True,
            "logger": _LoggerYtDlp(),
        }
        runtimes = {nome: {} for nome in ("deno", "node", "bun") if shutil.which(nome)}
        if runtimes:
            opts["js_runtimes"] = runtimes
        if self.cfg.ytdlp_cookies:
            opts["cookiefile"] = self.cfg.ytdlp_cookies
        elif self.cfg.ytdlp_cookies_browser:
            opts["cookiesfrombrowser"] = (self.cfg.ytdlp_cookies_browser,)
        opts.update(extra)
        return opts

    # ------------------------------------------------------------- busca
    def buscar(self, consulta: str, quantidade: int = 5, max_duracao: float = 75.0) -> list[dict]:
        """Pesquisa no YouTube e devolve os clipes curtos mais vistos (sem baixar)."""
        yt_dlp = _ytdlp()
        consulta = consulta.strip()
        if "#shorts" not in consulta.lower():
            consulta = (consulta[:-6].strip() if consulta.lower().endswith(" shorts") else consulta) + " #shorts"
        alvo = f"ytsearch{max(40, quantidade * 8)}:{consulta}"
        log.info(f"Buscando clipes: “{consulta}”…")
        try:
            with yt_dlp.YoutubeDL(self._opcoes(extract_flat="in_playlist")) as ydl:
                info = ydl.extract_info(alvo, download=False)
        except yt_dlp.utils.DownloadError as exc:
            raise ShortsError(f"Busca falhou: {_erro_amigavel(str(exc))}") from exc
        candidatos = []
        for e in (info or {}).get("entries") or []:
            if not e:
                continue
            url = e.get("url") or e.get("webpage_url") or (f"https://www.youtube.com/watch?v={e['id']}" if e.get("id") else "")
            if url:
                candidatos.append({
                    "url": url, "titulo": e.get("title") or "", "views": e.get("view_count"),
                    "duracao": e.get("duration") or 0, "autor": e.get("channel") or e.get("uploader") or "",
                })
        # Prefere clipes curtos; se faltarem, aceita mais longos (o editor usa só o trecho mais intenso)
        escolhidos: list[dict] = []
        for limite in (max_duracao, 240, 600):
            faixa = [c for c in candidatos if c not in escolhidos and (c["duracao"] or 0) <= limite]
            faixa.sort(key=lambda r: r["views"] or 0, reverse=True)
            escolhidos += faixa[: quantidade - len(escolhidos)]
            if len(escolhidos) >= quantidade:
                break
            if limite != 600:
                log.info(f"Só {len(escolhidos)} clipe(s) até {limite:.0f}s; ampliando a busca para vídeos mais longos.")
        if not escolhidos:
            raise ShortsError(f"Nenhum clipe encontrado para “{consulta}”.")
        escolhidos.sort(key=lambda r: r["views"] or 0, reverse=True)
        log.info(f"{len(candidatos)} resultados; usando {len(escolhidos)} (mais vistos primeiro).")
        return escolhidos

    def pesquisar_titulos(self, consulta: str, quantidade: int = 30) -> list[dict]:
        """Títulos e views dos Shorts mais relevantes de um nicho (para o agente estudar tendências)."""
        yt_dlp = _ytdlp()
        try:
            with yt_dlp.YoutubeDL(self._opcoes(extract_flat="in_playlist")) as ydl:
                info = ydl.extract_info(f"ytsearch{quantidade}:{consulta}", download=False)
        except yt_dlp.utils.DownloadError as exc:
            log.warning(f"Pesquisa de tendências falhou: {_erro_amigavel(str(exc))}")
            return []
        return [{"titulo": e.get("title") or "", "views": e.get("view_count") or 0,
                 "duracao": e.get("duration") or 0, "canal": e.get("channel") or ""}
                for e in (info or {}).get("entries") or [] if e and e.get("title")]

    # ---------------------------------------------------------- download
    def baixar(self, url: str) -> Clipe:
        yt_dlp = _ytdlp()
        opts = self._opcoes(
            format="bv*[height<=1920][ext=mp4]+ba[ext=m4a]/bv*[height<=1920]+ba/b[height<=1920]/b",
            merge_output_format="mp4",
            outtmpl=str(self.pasta / "%(extractor)s_%(id)s.%(ext)s"),
        )
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                destino = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
                if destino.exists() and destino.stat().st_size > 10_000:
                    log.info(f"Em cache: {destino.name}")
                else:
                    log.info(f"Baixando: {info.get('title', url)[:70]}")
                    info = ydl.extract_info(url, download=True)
                    baixados = info.get("requested_downloads") or []
                    if baixados and baixados[0].get("filepath"):
                        destino = Path(baixados[0]["filepath"])
        except yt_dlp.utils.DownloadError as exc:
            raise ShortsError(f"Falha ao baixar {url}: {_erro_amigavel(str(exc))}") from exc
        if not destino.exists():
            candidatos = sorted(self.pasta.glob(destino.stem + ".*"))
            if not candidatos:
                raise ShortsError(f"Download terminou, mas o arquivo não foi encontrado ({destino.name}).")
            destino = candidatos[0]
        clipe = Clipe(destino, info.get("title") or destino.stem, info.get("webpage_url") or url,
                      info.get("view_count"), float(info.get("duration") or 0), info.get("uploader") or "")
        destino.with_suffix(".meta.json").write_text(json.dumps(clipe.to_dict(), ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
        return clipe

    def baixar_varios(self, urls: list[str]) -> list[Clipe]:
        clipes, falhas = [], []
        for url in urls:
            try:
                clipes.append(self.baixar(url))
            except ShortsError as exc:
                log.error(str(exc))
                falhas.append(url)
        if falhas:
            log.warning(f"{len(falhas)} link(s) falharam e foram ignorados.")
        return clipes

    # ------------------------------------------------------------- local
    def importar_pasta(self, pasta: Path) -> list[Clipe]:
        pasta = Path(pasta)
        if not pasta.is_dir():
            raise ShortsError(f"Pasta não encontrada: {pasta}")
        arquivos = sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES_VIDEO)
        if not arquivos:
            raise ShortsError(f"Nenhum vídeo em {pasta} (aceito: {', '.join(sorted(EXTENSOES_VIDEO))}).")
        clipes = []
        for p in arquivos:
            meta = p.with_suffix(".meta.json")
            titulo, views = p.stem.replace("_", " "), None
            if meta.exists():
                try:
                    dados = json.loads(meta.read_text(encoding="utf-8"))
                    titulo, views = dados.get("titulo", titulo), dados.get("views")
                except (json.JSONDecodeError, OSError):
                    pass
            clipes.append(Clipe(p, titulo, views=views))
        log.info(f"{len(clipes)} clipe(s) importado(s) de {pasta}")
        return clipes

    # -------------------------------------------------------------- demo
    def gerar_demo(self, pasta: Path, quantidade: int = 5, duracao: float = 7.0) -> list[Path]:
        """Clipes sintéticos (fractais, autômatos, gradientes) em proporções variadas."""
        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        fontes = [
            ("fractal-infinito", "mandelbrot=s=1280x720:rate=30", "16:9"),
            ("vida-artificial", "life=s=720x1280:mold=10:rate=30:ratio=0.1:death_color=#C83232:life_color=#19E3D3", "9:16"),
            ("cores-hipnoticas", "testsrc2=s=1080x1080:rate=30,hue=H=t*1.4", "1:1"),
            ("automato-110", "cellauto=s=1280x720:rule=110:rate=30,negate,hue=H=t", "16:9"),
            ("gradiente-cosmico", "gradients=s=720x1280:speed=0.04:rate=30", "9:16"),
            ("tunel-de-luz", "testsrc=s=1280x720:rate=30,hue=H=t*2:s=2", "16:9"),
            ("mosaico-vivo", "life=s=1080x1080:mold=25:rate=30:ratio=0.3:life_color=#FFD23F", "1:1"),
        ]
        gerados = []
        for i in range(quantidade):
            nome, filtro, proporcao = fontes[i % len(fontes)]
            destino = pasta / f"{i + 1:02d}-{nome}.mp4"
            if not destino.exists():
                freq = 180 + 70 * i
                cmd = [self.cfg.ffmpeg, "-y", "-loglevel", "error",
                       "-f", "lavfi", "-i", filtro,
                       "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100,volume=0.3",
                       "-t", f"{duracao:.1f}", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                       "-c:a", "aac", "-shortest", str(destino)]
                try:
                    subprocess.run(cmd, check=True, capture_output=True, timeout=180)
                except subprocess.CalledProcessError as exc:
                    raise ShortsError(f"FFmpeg não gerou o clipe demo ({nome}): {exc.stderr.decode()[-300:]}") from exc
            destino.with_suffix(".meta.json").write_text(json.dumps({
                "titulo": f"{nome.replace('-', ' ')} ({proporcao})", "views": (quantidade - i) * 1_000_000,
            }, ensure_ascii=False), encoding="utf-8")
            gerados.append(destino)
        log.info(f"{len(gerados)} clipes demo em {pasta}")
        return gerados
