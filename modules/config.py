"""Configuração central da Shorts Factory.

Lê as variáveis de `.env` (ou `config.env`) na raiz do projeto e expõe tudo
num objeto `Config` imutável. Nenhuma chave é obrigatória: sem chaves de IA o
sistema usa o modo offline (roteiros e ideias embutidos), sem ElevenLabs usa
o Edge-TTS gratuito.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv é opcional em tempo de import
    load_dotenv = None

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
MUSIC_DIR = ASSETS_DIR / "music"
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
CACHE_DIR = ROOT / "cache"


def _load_env_files() -> None:
    if load_dotenv is None:
        return
    for name in (".env", "config.env"):
        path = ROOT / name
        if path.exists():
            load_dotenv(path, override=False)


def aplicar_canal(nome: str | None) -> str:
    """Carrega o perfil canais/<nome>.env por cima do ambiente (cada canal tem tema, formato, memória e token
    do YouTube próprios). Devolve o nome do canal ("" = padrão, o Olho do Mistério)."""
    from .logger import ShortsError
    nome = (nome or "").strip().lower()
    if not nome:
        return ""
    arq = ROOT / "canais" / f"{nome}.env"
    if not arq.exists():
        disponiveis = ", ".join(sorted(p.stem for p in (ROOT / "canais").glob("*.env"))) or "nenhum"
        raise ShortsError(f"Canal '{nome}' não existe (perfis em canais/: {disponiveis}).")
    for linha in arq.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, valor = linha.split("=", 1)
        os.environ[chave.strip()] = valor.strip().strip('"')
    os.environ["CANAL"] = nome
    return nome


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name, default)
    return value.strip() if isinstance(value, str) else default


def _get_bool(name: str, default: bool) -> bool:
    raw = _get(name, "")
    if not raw:
        return default
    return raw.lower() in {"1", "true", "sim", "yes", "on"}


def _get_float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(float(_get(name, str(default))))
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    # --- Provedores de IA (todos opcionais) ---
    llm_provider: str = "auto"  # auto | claude | openai | gemini | offline
    anthropic_api_key: str = ""
    claude_model: str = "claude-opus-5-5"
    openai_api_key: str = ""
    openai_model: str = "gpt-5-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"

    groq_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    groq_model: str = "llama-3.3-70b-versatile"

    # --- Mídia grátis (Modelo C / agente) ---
    pixabay_api_key: str = ""   # vídeos/fotos HD grátis (fonte principal de mídia real)
    pexels_api_key: str = ""    # legado/opcional: o Pexels pausou novas chaves
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    cloudflare_image_model: str = "@cf/black-forest-labs/flux-1-schnell"

    # --- Higgsfield (pago, opcional): imagens/vídeos de IA de alta qualidade ---
    higgsfield_key: str = ""  # "id:segredo"
    higgsfield_modelo_imagem: str = "higgsfield-ai/soul/standard"
    higgsfield_modelo_video: str = "kling-video/v2.5-turbo/standard/image-to-video"
    higgsfield_animar: bool = False
    visual_modo: str = "auto"  # auto (mídia real primeiro) | ia (IA em todas as cenas) | real (sem IA)

    # --- YouTube ---
    youtube_client_secrets: str = "credenciais/client_secret.json"
    youtube_token: str = "credenciais/youtube_token.json"
    youtube_privacidade: str = "public"  # public | unlisted | private
    youtube_categoria: str = "27"  # 27 = Educação, 24 = Entretenimento
    youtube_playlist_id: str = ""  # opcional: adiciona cada Short publicado a esta playlist
    youtube_legendas: bool = True  # envia a faixa de legendas (.srt) junto com o vídeo

    # --- Agente ---
    agente_nicho: str = ("histórias reais que explicam algo: origens, descobertas, invenções, "
                         "ciência, história e natureza (curioso, não bizarro)")
    agente_horarios: str = "10:00,19:00"
    agente_nota_minima: float = 8.0
    agente_memoria: str = "output/agente/memoria.json"
    canal: str = ""                 # perfil do canal (canais/<canal>.env); vazio = Olho do Mistério
    agente_formato: str = "misterio"  # misterio (fatos dark) | explicativo (mapas + ilustrações) | sobrevivencia
    agente_duracao: int = 45
    visual_estilo: str = ""         # estilo fixo das ilustrações de IA do canal (em inglês)

    # --- Voz ---
    tts_provider: str = "auto"  # auto | gemini | elevenlabs | edge | espeak | none
    gemini_tts_model: str = "gemini-2.5-flash-preview-tts"
    gemini_tts_voice: str = "Algenib"
    gemini_tts_wpm: float = 145.0  # ritmo alvo (palavras/minuto) depois do ajuste de tempo
    elevenlabs_api_key: str = ""
    elevenlabs_voice_id: str = "pNInz6obpgDQGcFmaJgB"  # "Adam" (voz grave)
    elevenlabs_model: str = "eleven_multilingual_v2"
    edge_voice: str = "pt-BR-AntonioNeural"
    edge_rate: str = "+8%"
    edge_pitch: str = "-4Hz"

    # --- Formato ---
    idioma: str = "pt-BR"
    width: int = 1080
    height: int = 1920
    fps: int = 30
    crf: int = 20
    highlight_color: str = "#19E3D3"  # teal que "para o scroll"
    titulo_maiusculo: bool = True

    # --- Downloads ---
    ytdlp_cookies: str = ""
    ytdlp_cookies_browser: str = ""
    proxy: str = ""

    # --- Pastas ---
    root: Path = ROOT
    output_dir: Path = OUTPUT_DIR
    cache_dir: Path = CACHE_DIR
    input_dir: Path = INPUT_DIR
    fonts_dir: Path = FONTS_DIR
    music_dir: Path = MUSIC_DIR

    extras: dict = field(default_factory=dict)

    @property
    def ffmpeg(self) -> str:
        return shutil.which("ffmpeg") or "ffmpeg"

    @property
    def ffprobe(self) -> str:
        return shutil.which("ffprobe") or "ffprobe"

    def caminho(self, relativo: str) -> Path:
        p = Path(relativo).expanduser()
        return p if p.is_absolute() else self.root / p

    def has_llm(self) -> bool:
        return any([self.anthropic_api_key, self.openai_api_key, self.gemini_api_key, self.groq_api_key,
                    self.openrouter_api_key]) \
            and self.llm_provider != "offline"


def load_config() -> Config:
    _load_env_files()
    proxy = _get("SHORTS_PROXY") or _get("HTTPS_PROXY") or _get("https_proxy")
    cfg = Config(
        llm_provider=_get("LLM_PROVIDER", "auto").lower() or "auto",
        anthropic_api_key=_get("ANTHROPIC_API_KEY"),
        claude_model=_get("CLAUDE_MODEL", "claude-opus-5-5") or "claude-opus-5-5",
        openai_api_key=_get("OPENAI_API_KEY"),
        openai_model=_get("OPENAI_MODEL", "gpt-5-mini") or "gpt-5-mini",
        gemini_api_key=_get("GEMINI_API_KEY"),
        gemini_model=_get("GEMINI_MODEL", "gemini-flash-latest") or "gemini-flash-latest",
        groq_api_key=_get("GROQ_API_KEY"),
        openrouter_api_key=_get("OPENROUTER_API_KEY"),
        openrouter_model=_get("OPENROUTER_MODEL", "openrouter/free") or "openrouter/free",
        groq_model=_get("GROQ_MODEL", "llama-3.3-70b-versatile") or "llama-3.3-70b-versatile",
        pixabay_api_key=_get("PIXABAY_API_KEY"),
        pexels_api_key=_get("PEXELS_API_KEY"),
        cloudflare_account_id=_get("CLOUDFLARE_ACCOUNT_ID"),
        cloudflare_api_token=_get("CLOUDFLARE_API_TOKEN"),
        cloudflare_image_model=_get("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
        or "@cf/black-forest-labs/flux-1-schnell",
        higgsfield_key=_get("HF_KEY") or (f"{_get('HIGGSFIELD_API_KEY_ID')}:{_get('HIGGSFIELD_API_KEY_SECRET')}"
                                          if _get("HIGGSFIELD_API_KEY_ID") and _get("HIGGSFIELD_API_KEY_SECRET") else ""),
        higgsfield_modelo_imagem=_get("HIGGSFIELD_MODELO_IMAGEM", "higgsfield-ai/soul/standard")
        or "higgsfield-ai/soul/standard",
        higgsfield_modelo_video=_get("HIGGSFIELD_MODELO_VIDEO", "kling-video/v2.5-turbo/standard/image-to-video")
        or "kling-video/v2.5-turbo/standard/image-to-video",
        higgsfield_animar=_get_bool("HIGGSFIELD_ANIMAR", False),
        visual_modo=(_get("VISUAL_MODO", "auto") or "auto").lower(),
        youtube_client_secrets=_get("YOUTUBE_CLIENT_SECRETS", "credenciais/client_secret.json")
        or "credenciais/client_secret.json",
        youtube_token=_get("YOUTUBE_TOKEN", "credenciais/youtube_token.json") or "credenciais/youtube_token.json",
        youtube_privacidade=(_get("YOUTUBE_PRIVACIDADE", "public") or "public").lower(),
        youtube_categoria=_get("YOUTUBE_CATEGORIA", "27") or "27",
        youtube_playlist_id=_get("YOUTUBE_PLAYLIST_ID"),
        youtube_legendas=_get_bool("YOUTUBE_LEGENDAS", True),
        agente_nicho=_get("AGENTE_NICHO", Config.agente_nicho) or Config.agente_nicho,
        agente_horarios=_get("AGENTE_HORARIOS", "10:00,19:00") or "10:00,19:00",
        agente_nota_minima=_get_float("AGENTE_NOTA_MINIMA", 8.0),
        agente_memoria=_get("AGENTE_MEMORIA", "output/agente/memoria.json") or "output/agente/memoria.json",
        canal=_get("CANAL").lower(),
        agente_formato=(_get("AGENTE_FORMATO", "misterio") or "misterio").lower(),
        agente_duracao=_get_int("AGENTE_DURACAO", 45),
        visual_estilo=_get("VISUAL_ESTILO"),
        tts_provider=_get("TTS_PROVIDER", "auto").lower() or "auto",
        gemini_tts_model=_get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts") or "gemini-2.5-flash-preview-tts",
        gemini_tts_voice=_get("GEMINI_TTS_VOICE", "Algenib") or "Algenib",
        gemini_tts_wpm=float(_get("GEMINI_TTS_WPM", "145") or 145),
        elevenlabs_api_key=_get("ELEVENLABS_API_KEY"),
        elevenlabs_voice_id=_get("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB") or "pNInz6obpgDQGcFmaJgB",
        elevenlabs_model=_get("ELEVENLABS_MODEL", "eleven_multilingual_v2") or "eleven_multilingual_v2",
        edge_voice=_get("EDGE_VOICE", "pt-BR-AntonioNeural") or "pt-BR-AntonioNeural",
        edge_rate=_get("EDGE_RATE", "+8%") or "+8%",
        edge_pitch=_get("EDGE_PITCH", "-4Hz") or "-4Hz",
        idioma=_get("IDIOMA", "pt-BR") or "pt-BR",
        width=_get_int("VIDEO_WIDTH", 1080),
        height=_get_int("VIDEO_HEIGHT", 1920),
        fps=_get_int("VIDEO_FPS", 30),
        crf=_get_int("VIDEO_CRF", 20),
        highlight_color=_get("HIGHLIGHT_COLOR", "#19E3D3") or "#19E3D3",
        titulo_maiusculo=_get_bool("TITULO_MAIUSCULO", True),
        ytdlp_cookies=_get("YTDLP_COOKIES"),
        ytdlp_cookies_browser=_get("YTDLP_COOKIES_BROWSER"),
        proxy=proxy,
    )
    for d in (cfg.output_dir, cfg.cache_dir, cfg.input_dir, cfg.music_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
