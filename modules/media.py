"""Mídia grátis e de alta qualidade para os Shorts cinematográficos.

Fontes (todas gratuitas):
- Pixabay: vídeos reais em HD/4K (inclusive verticais) e fotos, sem marca d'água (chave grátis em pixabay.com/api/docs);
- Pexels (opcional/legado): vídeos e fotos verticais, se você já tiver uma chave;
- Wikimedia Commons: fotos reais; só aceita domínio público, CC0 ou CC BY (com crédito automático);
- NASA Image Library: espaço e ciência, sem chave;
- Cloudflare Workers AI (opcional): imagens por IA (FLUX) dentro da cota diária grátis.

Cada candidato guarda o crédito do autor, que vai para a descrição do vídeo.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import requests
from PIL import Image

from .config import Config
from .logger import get_logger

log = get_logger("mídia")
# A Wikimedia pede um User-Agent com contato; defina CONTATO_UA no .env (ex.: seu e-mail) para menos bloqueios.
UA = f"ShortsFactory/1.0 ({os.environ.get('CONTATO_UA') or 'open-source educational video generator'})"
# títulos que quase sempre são documentos, colagens, mapas ou gráficos (ficam feios num Short)
_TITULO_RUIM = re.compile(r"\b(page|pages|volume|vol\.|montage|collage|grid|map|maps|diagram|chart|graph|plot|logo|seal|"
                          r"flag|coat of arms|document|scan|letter|newspaper|infographic|poster|cover|stamp|banknote|"
                          r"screenshot|table|certificate|signature|manuscript|plan|schematic|drawing|book|text)\b", re.I)
_LICENCA_OK = re.compile(r"^(public domain|pd|cc0|cc[- ]by[- ]?\d|cc by \d|no restrictions|attribution)", re.I)


@dataclass
class Candidato:
    fonte: str            # pexels-video | pexels-foto | wikimedia | nasa | ia
    tipo: str             # video | imagem
    id: str
    preview: str          # URL (ou caminho local) de uma prévia pequena, usada na avaliação visual
    url: str              # URL do arquivo em boa resolução
    largura: int = 0
    altura: int = 0
    duracao: float = 0.0
    credito: str = ""
    pagina: str = ""
    local: Path | None = None
    extras: dict = field(default_factory=dict)

    @property
    def chave(self) -> str:
        return f"{self.fonte}:{self.id}"


def _limpar_html(texto: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", texto or ""))).strip()


class FontesMidia:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.horizontal = cfg.width > cfg.height  # vídeo longo 16:9
        self.pasta = cfg.cache_dir / "midia"
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.sessao = requests.Session()
        self.sessao.headers["User-Agent"] = UA
        # buscas em paralelo (várias cenas x várias fontes): pool maior evita "Connection pool is full"
        adaptador = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=32)
        self.sessao.mount("https://", adaptador)
        self.sessao.mount("http://", adaptador)

    # ------------------------------------------------------------ disponível
    @property
    def tem_pixabay(self) -> bool:
        return bool(self.cfg.pixabay_api_key)

    @property
    def tem_pexels(self) -> bool:
        return bool(self.cfg.pexels_api_key)

    @property
    def tem_higgsfield(self) -> bool:
        return bool(self.cfg.higgsfield_key)

    @property
    def tem_cloudflare(self) -> bool:
        return bool(self.cfg.cloudflare_account_id and self.cfg.cloudflare_api_token)

    @property
    def tem_pollinations(self) -> bool:
        """Reserva grátis e sem chave: lenta (1 imagem a cada ~45 s sem POLLINATIONS_KEY). Nos vídeos longos sempre;
        nos Shorts só quando o perfil do canal pede (POLLINATIONS_SHORTS=true, ex.: formato sobrevivência)."""
        vertical_ok = os.getenv("POLLINATIONS_SHORTS", "false").lower() == "true"
        return (self.horizontal or vertical_ok) and os.getenv("POLLINATIONS", "true").lower() != "false"

    @property
    def tem_ia(self) -> bool:
        return self.tem_higgsfield or self.tem_cloudflare or self.tem_pollinations

    def descricao(self) -> str:
        fontes = (["Pixabay"] if self.tem_pixabay else []) + (["Pexels"] if self.tem_pexels else []) + ["Wikimedia", "NASA"]
        if self.tem_higgsfield:
            fontes.append("IA Higgsfield" + (" + animação Kling" if self.cfg.higgsfield_animar else ""))
        elif self.tem_cloudflare:
            fontes.append("IA Cloudflare")
        return " + ".join(fontes)

    # --------------------------------------------------------------- busca
    _ESPACO = re.compile(r"\b(space|planet|star|galaxy|nebula|nasa|moon|mars|jupiter|saturn|rocket|astronaut|"
                         r"orbit|satellite|universe|cosmos|asteroid|comet|sun|solar|black hole|supernova|iss)\b", re.I)

    def candidatos(self, busca_video: str, busca_imagem: str, assunto: str = "", limite: int = 8) -> list[Candidato]:
        tarefas: list[tuple] = []
        # várias buscas curtas separadas por "|" ("airplane turbulence | lightning storm") encontram muito mais do que
        # uma frase longa ("plane falling storm" devolve o mar); com uma só busca o comportamento é o de sempre
        consultas = [q.strip() for q in (busca_video or "").split("|") if q.strip()][:3]
        principal = consultas[0] if consultas else ""
        varias = len(consultas) > 1
        if varias:
            limite = max(limite, 3 * len(consultas) + 5)
        por_busca = 3 if varias else 4
        if self.tem_pixabay and principal:
            tarefas += [(self.pixabay_videos, q, por_busca) for q in consultas]
            fotos = (self.pixabay_fotos, busca_imagem or principal, 2)
        elif self.tem_pexels and principal:
            tarefas += [(self.pexels_videos, q, por_busca) for q in consultas]
            fotos = (self.pexels_fotos, busca_imagem or principal, 2)
        else:
            fotos = None
        if fotos and not varias:
            tarefas.append(fotos)
        # fotos reais: primeiro o assunto da cena, depois o assunto do vídeo (fotos do próprio caso), depois a cena filmável
        # palavras do próprio assunto não são filtradas (se o tema É um manuscrito, páginas do manuscrito servem)
        liberar = {w.lower() for w in re.findall(r"[A-Za-z]+", f"{assunto} {busca_imagem}")}
        liberar |= {w + "s" for w in liberar} | {w.rstrip("s") for w in liberar}
        for i, (q, n) in enumerate(((busca_imagem, 3), (assunto, 2), (principal, 2))):
            if q:
                tarefas.append((lambda c, k: self.wikimedia(c, k, liberar), q, n))
            if i == 0 and varias and fotos:  # com várias buscas, as fotos reais do caso vêm antes das do banco
                tarefas.append(fotos)
        texto = " ".join([busca_video, busca_imagem, assunto])
        if self._ESPACO.search(texto):  # NASA só faz sentido em temas de espaço/ciência espacial
            tarefas.append((self.nasa, busca_imagem or busca_video, 2))
        # todas as fontes ao mesmo tempo (a ordem de prioridade é mantida no resultado)
        with ThreadPoolExecutor(max_workers=6) as ex:
            res = [c for lote in ex.map(lambda t: self._seguro(*t), tarefas) for c in lote]
        vistos, unicos = set(), []
        for c in res:
            if c.chave not in vistos:
                vistos.add(c.chave)
                unicos.append(c)
        return unicos[:limite]

    def _seguro(self, func, consulta: str, n: int) -> list[Candidato]:
        try:
            return func(consulta, n)
        except Exception as exc:  # noqa: BLE001 - uma fonte fora do ar não pode parar o agente
            log.debug(f"{func.__name__}('{consulta}') falhou: {exc}")
            return []

    # --------------------------------------------------------------- Pixabay
    def _pixabay(self, rota: str, params: dict) -> dict:
        """GET na API do Pixabay com cache de 24 h (exigido pelos termos da API e mais rápido)."""
        params = {"key": self.cfg.pixabay_api_key, "safesearch": "true", **params}
        chave = hashlib.sha1(json.dumps({"r": rota, **{k: v for k, v in params.items() if k != "key"}},
                                        sort_keys=True).encode()).hexdigest()[:20]
        cache = self.pasta / "api_cache" / f"pixabay_{chave}.json"
        if cache.exists() and time.time() - cache.stat().st_mtime < 24 * 3600:
            return json.loads(cache.read_text(encoding="utf-8"))
        r = self._get(f"https://pixabay.com/api/{rota}", params=params)
        dados = r.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dados), encoding="utf-8")
        return dados

    def pixabay_videos(self, consulta: str, n: int = 4) -> list[Candidato]:
        dados = self._pixabay("videos/", {"q": consulta[:100], "video_type": "film", "per_page": max(10, n * 3)})
        candidatos = []
        for h in dados.get("hits", []):
            arquivos = [v for v in (h.get("videos") or {}).values() if v.get("url") and v.get("width")]
            if not arquivos:
                continue
            vertical = arquivos[0]["height"] > arquivos[0]["width"]
            if self.horizontal:  # vídeo longo: horizontal 1080p/1440p primeiro, vertical nunca
                if vertical:
                    continue
                arquivos.sort(key=lambda v: abs(v["height"] - 1080))
            elif vertical:  # o mais perto de 1080x1920 (4K vertical pesa demais)
                arquivos.sort(key=lambda v: abs(v["height"] - 1920))
            else:  # horizontal vai ser cortado para 9:16: precisa de altura para não borrar
                arquivos = [v for v in arquivos if v["height"] >= 1080] or arquivos
                arquivos.sort(key=lambda v: (v["height"] < 1440, abs(v["height"] - 2160)))
            f = arquivos[0]
            previa = f.get("thumbnail") or next((v.get("thumbnail") for v in arquivos if v.get("thumbnail")), "")
            c = Candidato("pixabay-video", "video", str(h["id"]), previa, f["url"], f["width"], f["height"],
                          float(h.get("duration") or 0), f"Vídeo: {h.get('user', 'autor')} (Pixabay)",
                          h.get("pageURL", ""))
            # vertical e em alta resolução primeiro; horizontal 1080p (que borra no corte) por último
            c.extras["prioridade"] = (0 if (vertical or self.horizontal) else 1 if f["height"] >= 1440 else 2)
            candidatos.append(c)
        candidatos.sort(key=lambda c: c.extras["prioridade"])
        return candidatos[:n]

    def pixabay_fotos(self, consulta: str, n: int = 2) -> list[Candidato]:
        dados = self._pixabay("", {"q": consulta[:100], "image_type": "photo",
                                   "orientation": "horizontal" if self.horizontal else "vertical",
                                   "per_page": max(5, n * 2)})
        out = []
        for h in dados.get("hits", [])[:n]:
            out.append(Candidato("pixabay-foto", "imagem", str(h["id"]), h.get("webformatURL", ""),
                                 h.get("largeImageURL", ""), h.get("imageWidth", 0), h.get("imageHeight", 0),
                                 credito=f"Foto: {h.get('user', 'autor')} (Pixabay)", pagina=h.get("pageURL", "")))
        return out

    def pexels_videos(self, consulta: str, n: int = 4) -> list[Candidato]:
        r = self.sessao.get("https://api.pexels.com/videos/search", timeout=30,
                            headers={"Authorization": self.cfg.pexels_api_key},
                            params={"query": consulta, "orientation": "landscape" if self.horizontal else "portrait", "per_page": n * 2, "size": "medium"})
        r.raise_for_status()
        out = []
        for v in r.json().get("videos", []):
            arquivos = [f for f in v.get("video_files", []) if f.get("file_type") == "video/mp4" and f.get("link")]
            if not arquivos:
                continue
            # vertical, o mais perto de 1920 de altura sem passar de 2160 (4K pesa demais)
            arquivos.sort(key=lambda f: (f.get("height", 0) < f.get("width", 0),
                                         abs(min(f.get("height") or 0, 2160) - 1920)))
            f = arquivos[0]
            out.append(Candidato("pexels-video", "video", str(v["id"]), v.get("image", ""), f["link"],
                                 f.get("width", 0), f.get("height", 0), float(v.get("duration") or 0),
                                 f"Vídeo: {v.get('user', {}).get('name', 'autor')} (Pexels)", v.get("url", "")))
            if len(out) >= n:
                break
        return out

    def pexels_fotos(self, consulta: str, n: int = 2) -> list[Candidato]:
        r = self.sessao.get("https://api.pexels.com/v1/search", timeout=30,
                            headers={"Authorization": self.cfg.pexels_api_key},
                            params={"query": consulta, "orientation": "landscape" if self.horizontal else "portrait", "per_page": n})
        r.raise_for_status()
        return [Candidato("pexels-foto", "imagem", str(p["id"]), p["src"]["medium"],
                          p["src"]["original"] + "?auto=compress&cs=tinysrgb&h=2400", p.get("width", 0),
                          p.get("height", 0), credito=f"Foto: {p.get('photographer', 'autor')} (Pexels)",
                          pagina=p.get("url", ""))
                for p in r.json().get("photos", [])[:n]]

    def _get(self, url: str, **kwargs) -> requests.Response:
        """GET que respeita 429/Retry-After (até 2 novas tentativas curtas)."""
        for tentativa in range(3):
            r = self.sessao.get(url, timeout=30, **kwargs)
            if r.status_code != 429 or tentativa == 2:
                r.raise_for_status()
                return r
            espera = min(12.0, float(r.headers.get("Retry-After") or 3 * (tentativa + 1)))
            log.debug(f"429 em {url.split('/')[2]}; aguardando {espera:.0f}s")
            time.sleep(espera)
        return r

    def wikimedia(self, consulta: str, n: int = 3, liberar: set[str] | None = None) -> list[Candidato]:
        # tamanhos padrão de miniatura (1920/500): a Wikimedia limita tamanhos fora do padrão
        r = self._get("https://commons.wikimedia.org/w/api.php", params={
            "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
            "gsrsearch": f"filetype:bitmap {consulta}", "gsrlimit": n * 4, "prop": "imageinfo",
            "iiprop": "url|size|extmetadata|mime", "iiurlwidth": 1920,
        })
        paginas = sorted((r.json().get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        out = []
        for p in paginas:
            ii = (p.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata") or {}
            licenca = _limpar_html((meta.get("LicenseShortName") or {}).get("value", ""))
            if not licenca or not _LICENCA_OK.match(licenca) or re.search(r"\b(SA|NC|ND)\b", licenca):
                continue
            if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp") or min(ii.get("width", 0), ii.get("height", 0)) < 700:
                continue
            ruim = _TITULO_RUIM.search(p.get("title", "").replace("_", " "))
            if ruim and ruim.group(0).lower() not in (liberar or set()):
                continue
            # a tela é vertical: a altura da imagem baixada precisa aguentar 1920 px sem ficar borrada
            if (ii.get("thumbheight") or ii.get("height", 0)) < (700 if self.horizontal else 1000):
                continue
            autor = _limpar_html((meta.get("Artist") or {}).get("value", "")) or "autor desconhecido"
            grande = ii.get("thumburl") or ii.get("url")
            previa = re.sub(r"/\d+px-", "/500px-", grande) if "/thumb/" in grande else grande
            titulo = p.get("title", "").replace("File:", "")
            out.append(Candidato("wikimedia", "imagem", str(p.get("pageid")), previa, grande, ii.get("width", 0),
                                 ii.get("height", 0), credito=f"{titulo}: {autor[:80]}, {licenca} (Wikimedia Commons)",
                                 pagina=ii.get("descriptionurl", "")))
            if len(out) >= n:
                break
        return out

    def nasa(self, consulta: str, n: int = 2) -> list[Candidato]:
        r = self._get("https://images-api.nasa.gov/search",
                      params={"q": consulta, "media_type": "image", "page_size": n * 3})
        out = []
        for item in r.json().get("collection", {}).get("items", []):
            dados = (item.get("data") or [{}])[0]
            nid = dados.get("nasa_id")
            links = item.get("links") or []
            if not nid or not links:
                continue
            previa = links[0].get("href", "")
            out.append(Candidato("nasa", "imagem", nid, previa, "",
                                 credito=f"Imagem: NASA ({dados.get('center') or 'NASA'})",
                                 pagina=f"https://images.nasa.gov/details/{nid}"))
            if len(out) >= n:
                break
        return out

    # ------------------------------------------------------------ Higgsfield
    def _higgsfield(self, modelo: str, corpo: dict, limite_s: int) -> dict:
        """Envia um pedido à API da Higgsfield e espera o resultado (fila assíncrona + consulta de status)."""
        cab = {"Authorization": f"Key {self.cfg.higgsfield_key}", "Content-Type": "application/json",
               "Idempotency-Key": str(uuid.uuid4())}
        r = self.sessao.post(f"https://api.higgsfield.ai/{modelo.strip('/')}", headers=cab, json=corpo, timeout=60)
        if r.status_code in (401, 403):
            raise RuntimeError("chave da Higgsfield inválida (HIGGSFIELD_API_KEY_ID/SECRET)")
        if r.status_code == 402:
            raise RuntimeError("saldo da Higgsfield insuficiente (recarregue em console.higgsfield.ai)")
        if r.status_code >= 400:
            raise RuntimeError(f"Higgsfield HTTP {r.status_code}: {r.text[:200]}")
        dados = r.json()
        url_status = dados.get("status_url") or f"https://api.higgsfield.ai/requests/{dados['request_id']}/status"
        inicio, espera = time.time(), 3.0
        while time.time() - inicio < limite_s:
            time.sleep(espera)
            espera = min(espera * 1.4, 10)
            st = self.sessao.get(url_status, headers={"Authorization": cab["Authorization"]}, timeout=30)
            if st.status_code >= 400:
                continue
            dados = st.json()
            estado = dados.get("status")
            if estado == "completed":
                return dados
            if estado in ("failed", "nsfw", "canceled"):
                raise RuntimeError(f"Higgsfield: pedido {estado} ({dados.get('error') or 'sem detalhe'})")
        raise RuntimeError(f"Higgsfield: sem resultado em {limite_s}s")

    def _gerar_higgsfield(self, prompt: str, chave: str) -> Candidato | None:
        dados = self._higgsfield(self.cfg.higgsfield_modelo_imagem,
                                 {"prompt": prompt, "aspect_ratio": "16:9" if self.horizontal else "9:16", "resolution": "2K", "num_images": 1}, 240)
        imagens = dados.get("images") or []
        if not imagens:
            return None
        return Candidato("ia", "imagem", chave, imagens[0]["url"], imagens[0]["url"],
                         credito="Imagem gerada por IA (Higgsfield)")

    def animar(self, imagem: Candidato, prompt: str) -> Candidato | None:
        """Transforma uma imagem de IA (URL pública da Higgsfield) num clipe de 5 s com movimento (Kling)."""
        if not (self.tem_higgsfield and imagem.fonte == "ia" and imagem.url.startswith("http")):
            return None
        try:
            dados = self._higgsfield(self.cfg.higgsfield_modelo_video,
                                     {"prompt": prompt, "image_url": imagem.url, "duration": 5}, 900)
        except Exception as exc:  # noqa: BLE001 - sem animação, a imagem continua valendo
            log.warning(f"Animação por IA falhou: {exc}")
            return None
        video = (dados.get("video") or {}).get("url")
        if not video:
            return None
        return Candidato("ia", "video", imagem.id + "_v", imagem.preview, video, duracao=5.0,
                         credito="Vídeo gerado por IA (Higgsfield/Kling)")

    # ------------------------------------------------------------------ IA
    def gerar_ia(self, prompt: str) -> Candidato | None:
        if not self.tem_ia:
            return None
        if self.tem_higgsfield:
            chave = "hf_" + hashlib.sha1(prompt.encode()).hexdigest()[:16]
            try:
                return self._gerar_higgsfield(prompt, chave)
            except Exception as exc:  # noqa: BLE001 - cai para o Cloudflare, se houver
                log.warning(f"IA de imagem (Higgsfield) falhou: {exc}")
                if not self.tem_cloudflare:
                    return None
        if not self.tem_cloudflare:
            return self._gerar_pollinations(prompt)
        chave = hashlib.sha1(prompt.encode()).hexdigest()[:16]
        destino = self.pasta / f"ia_{chave}.jpg"
        if not destino.exists():
            url = (f"https://api.cloudflare.com/client/v4/accounts/{self.cfg.cloudflare_account_id}/ai/run/"
                   f"{self.cfg.cloudflare_image_model}")
            cab = {"Authorization": f"Bearer {self.cfg.cloudflare_api_token}"}
            corpo = {"prompt": prompt, "steps": 8, **({"width": 1344, "height": 768} if self.horizontal
                                                          else {"width": 768, "height": 1344})}
            r = self.sessao.post(url, headers=cab, json=corpo, timeout=120)
            if r.status_code == 400:  # modelo sem width/height (ex.: flux-1-schnell)
                corpo = {"prompt": prompt, "steps": 8}
                r = self.sessao.post(url, headers=cab, json=corpo, timeout=120)
            if r.status_code != 200:
                log.warning(f"IA de imagem (Cloudflare) falhou: HTTP {r.status_code} {r.text[:160]}")
                return None
            if r.headers.get("content-type", "").startswith("image/"):
                destino.write_bytes(r.content)
            else:
                b64 = ((r.json() or {}).get("result") or {}).get("image")
                if not b64:
                    log.warning("IA de imagem (Cloudflare) respondeu sem imagem.")
                    return None
                destino.write_bytes(base64.b64decode(b64))
        return Candidato("ia", "imagem", chave, str(destino), str(destino), credito="Imagem gerada por IA",
                         local=destino)

    _trava_poll = threading.Lock()
    _ultimo_poll = 0.0

    def _gerar_pollinations(self, prompt: str) -> Candidato | None:
        chave = "po_" + hashlib.sha1(prompt.encode()).hexdigest()[:16]
        destino = self.pasta / f"ia_{chave}.jpg"
        if not destino.exists():
            token = os.getenv("POLLINATIONS_KEY", "").strip()
            espera = 3.0 if token else 46.0
            url = "https://image.pollinations.ai/prompt/" + requests.utils.quote(prompt[:900], safe="")
            largura, altura = (1344, 768) if self.horizontal else (768, 1344)
            params = {"width": largura, "height": altura, "nologo": "true", "seed": int(chave[3:11], 16) % 100000}
            cab = {"Authorization": f"Bearer {token}"} if token else {}
            with FontesMidia._trava_poll:  # limite grátis: 1 imagem por vez e por IP
                for tentativa in range(4):
                    pausa = FontesMidia._ultimo_poll + espera - time.time()
                    if pausa > 0:
                        time.sleep(pausa)
                    FontesMidia._ultimo_poll = time.time()
                    try:
                        r = self.sessao.get(url, params=params, headers=cab, timeout=180)
                    except requests.RequestException as exc:
                        log.warning(f"IA de imagem (Pollinations) falhou: {exc}")
                        continue
                    if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                        with Image.open(io.BytesIO(r.content)) as im:  # corta a marca d'água do canto de baixo
                            im = im.convert("RGB")
                            im.crop((0, 0, im.width, int(im.height * 0.93))).save(destino, quality=95)
                        break
                    log.info(f"   Pollinations ocupado (HTTP {r.status_code}); nova tentativa")
            if not destino.exists():
                return None
        return Candidato("ia", "imagem", chave, str(destino), str(destino), credito="Imagem gerada por IA",
                         local=destino)

    # ------------------------------------------------------------ download
    def _url_nasa(self, nid: str) -> str:
        """O tamanho 'large' nem sempre existe: consulta o manifesto do arquivo."""
        itens = self._get(f"https://images-api.nasa.gov/asset/{nid}").json()["collection"]["items"]
        hrefs = [i["href"] for i in itens if i["href"].lower().endswith((".jpg", ".jpeg", ".png"))]
        for sufixo in ("~large", "~orig", "~medium"):
            for h in hrefs:
                if sufixo in h:
                    return h.replace("http://", "https://")
        raise RuntimeError("sem arquivo de imagem no acervo da NASA")

    def baixar(self, c: Candidato) -> Path:
        if c.local and Path(c.local).exists():
            return Path(c.local)
        if c.fonte == "nasa" and not c.url:
            c.url = self._url_nasa(c.id)
        ext = ".mp4" if c.tipo == "video" else ".jpg"
        destino = self.pasta / f"{c.fonte}_{re.sub(r'[^0-9A-Za-z_-]', '_', c.id)[:60]}{ext}"
        if destino.exists() and destino.stat().st_size > 5_000:
            c.local = destino
            return destino
        limite = 250_000_000 if c.tipo == "video" else 40_000_000
        with self.sessao.get(c.url, stream=True, timeout=90) as r:
            r.raise_for_status()
            total = 0
            tmp = destino.with_suffix(destino.suffix + ".part")
            with open(tmp, "wb") as fh:
                for bloco in r.iter_content(1 << 16):
                    total += len(bloco)
                    if total > limite:
                        raise RuntimeError("arquivo grande demais")
                    fh.write(bloco)
            tmp.replace(destino)
        c.local = destino
        return destino

    def baixar_previa(self, c: Candidato) -> bytes | None:
        if c.local and Path(c.local).exists() and c.tipo == "imagem":
            return Path(c.local).read_bytes()
        if not c.preview:
            return None
        try:
            r = self.sessao.get(c.preview, timeout=30)
            r.raise_for_status()
            return r.content
        except requests.RequestException as exc:
            log.debug(f"prévia indisponível ({c.chave}): {exc}")
            return None
