"""Publicação automática no YouTube (YouTube Data API v3, OAuth).

Configuração única (grátis):
1. Google Cloud Console → crie um projeto → ative a "YouTube Data API v3";
2. Tela de consentimento OAuth (tipo "Externo") → status "Em produção";
3. Credenciais → "ID do cliente OAuth" do tipo "App para computador" → baixe o JSON
   para `credenciais/client_secret.json`;
4. Rode `python main.py youtube-login` uma vez (abre o navegador). Depois disso o
   agente publica sozinho, renovando o acesso automaticamente.

Atenção: projetos de API ainda não auditados pelo YouTube publicam os vídeos como
PRIVADOS. Para publicar como públicos, peça a auditoria gratuita (README).
"""
from __future__ import annotations

import base64
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .logger import ShortsError, get_logger

log = get_logger("youtube")
ESCOPOS = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.force-ssl",  # legendas e playlists (ideia do yutu)
]
ESCOPO_GERENCIAR = "https://www.googleapis.com/auth/youtube.force-ssl"


def _libs():
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise ShortsError("Bibliotecas do Google ausentes. Rode: pip install -r requirements.txt") from exc
    return Request, Credentials, InstalledAppFlow, build, HttpError, MediaFileUpload


class YouTube:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.segredo = cfg.caminho(cfg.youtube_client_secrets)
        self.token = cfg.caminho(cfg.youtube_token)
        self._servico = None

    @staticmethod
    def _token_env() -> dict | None:
        """Token do YouTube direto da variável YOUTUBE_TOKEN_JSON, em JSON ou base64 (como o yutu faz)."""
        bruto = os.environ.get("YOUTUBE_TOKEN_JSON", "").strip()
        if not bruto:
            return None
        for tentativa in (bruto, None):
            try:
                texto = tentativa if tentativa is not None else base64.b64decode(bruto).decode("utf-8")
                dados = json.loads(texto)
                if isinstance(dados, dict) and dados.get("refresh_token"):
                    return dados
            except (ValueError, UnicodeDecodeError):
                continue
        return None

    @property
    def configurado(self) -> bool:
        return self.token.exists() or self.segredo.exists() or self._token_env() is not None

    @property
    def conectado(self) -> bool:
        return self.token.exists() or self._token_env() is not None

    def _credenciais(self, interativo: bool):
        Request, Credentials, InstalledAppFlow, *_ = _libs()
        creds = None
        # sem forçar escopos: um token antigo (sem legendas/playlists) continua funcionando para publicar
        if self.token.exists():
            creds = Credentials.from_authorized_user_info(json.loads(self.token.read_text(encoding="utf-8")))
        elif self._token_env():
            creds = Credentials.from_authorized_user_info(self._token_env())
        if creds and creds.valid:
            return creds
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                self._salvar(creds)
                return creds
            except Exception as exc:  # noqa: BLE001 - token revogado/expirado
                log.warning(f"Não consegui renovar o acesso ao YouTube ({exc}).")
        if not interativo:
            raise ShortsError("YouTube não conectado (ou acesso expirado). Rode uma vez: python main.py youtube-login")
        if not self.segredo.exists():
            raise ShortsError(f"Arquivo de credenciais OAuth não encontrado: {self.segredo}\n"
                              "Veja no README a seção 'Publicação automática no YouTube'.")
        fluxo = InstalledAppFlow.from_client_secrets_file(str(self.segredo), ESCOPOS)
        # select_account: deixa escolher a conta/canal (senão o navegador usa a conta aberta e pode ligar o canal errado)
        creds = fluxo.run_local_server(port=0, open_browser=True, prompt="select_account consent",
                                       authorization_prompt_message="Abrindo o navegador para autorizar o YouTube…",
                                       success_message="Pronto! Pode fechar esta aba e voltar ao terminal.")
        self._salvar(creds)
        return creds

    def _salvar(self, creds) -> None:
        self.token.parent.mkdir(parents=True, exist_ok=True)
        self.token.write_text(creds.to_json(), encoding="utf-8")
        try:
            self.token.chmod(0o600)
        except OSError:
            pass

    def servico(self, interativo: bool = False):
        if self._servico is None:
            build = _libs()[3]
            self._servico = build("youtube", "v3", credentials=self._credenciais(interativo), cache_discovery=False)
        return self._servico

    def login(self) -> str:
        yt = self.servico(interativo=True)
        canal = yt.channels().list(part="snippet", mine=True).execute().get("items", [])
        nome = canal[0]["snippet"]["title"] if canal else "(sem canal)"
        log.info(f"Conectado ao canal: {nome}")
        return nome

    # ----------------------------------------------------------------- envio
    def _pode_gerenciar(self) -> bool:
        creds = self._credenciais(False)
        return ESCOPO_GERENCIAR in (getattr(creds, "scopes", None) or getattr(creds, "granted_scopes", None) or [])

    def enviar(self, video: Path, titulo: str, descricao: str, tags: list[str], privacidade: str | None = None,
               publicar_em: datetime | None = None, capa: Path | None = None, sintetico: bool = False,
               legendas: Path | None = None) -> dict:
        *_, HttpError, MediaFileUpload = _libs()
        yt = self.servico()
        privacidade = (privacidade or self.cfg.youtube_privacidade or "public").lower()
        status: dict = {"privacyStatus": privacidade, "selfDeclaredMadeForKids": False}
        if publicar_em:
            status["privacyStatus"] = "private"
            status["publishAt"] = publicar_em.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        if sintetico:
            status["containsSyntheticMedia"] = True
        corpo = {
            "snippet": {
                "title": titulo[:100],
                "description": descricao[:4900],
                "tags": [t.lstrip("#")[:30] for t in tags][:15],
                "categoryId": self.cfg.youtube_categoria,
                "defaultLanguage": self.cfg.idioma.split("-")[0],
                "defaultAudioLanguage": self.cfg.idioma.split("-")[0],
            },
            "status": status,
        }
        midia = MediaFileUpload(str(video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
        try:
            pedido = yt.videos().insert(part="snippet,status", body=corpo, media_body=midia, notifySubscribers=True)
            resposta = self._enviar_com_retry(pedido, HttpError)
        except HttpError as exc:
            if sintetico and "containsSyntheticMedia" in str(exc):
                corpo["status"].pop("containsSyntheticMedia", None)
                pedido = yt.videos().insert(part="snippet,status", body=corpo, media_body=midia,
                                            notifySubscribers=True)
                resposta = self._enviar_com_retry(pedido, HttpError)
            else:
                raise ShortsError(self._erro(exc)) from exc
        vid = resposta["id"]
        log.info(f"Publicado: https://youtube.com/shorts/{vid} ({status['privacyStatus']})")
        if capa and capa.exists():
            try:
                yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(capa), mimetype="image/jpeg")).execute()
            except HttpError as exc:  # canais não verificados não podem trocar a capa
                log.info(f"Capa personalizada não aplicada ({self._erro(exc)}).")
        self._extras(yt, vid, legendas, HttpError, MediaFileUpload)
        return {"id": vid, "url": f"https://youtube.com/shorts/{vid}", "privacidade": status["privacyStatus"]}

    def _extras(self, yt, vid: str, legendas: Path | None, HttpError, MediaFileUpload) -> None:
        """Legendas (.srt) e playlist depois do envio; nunca derrubam a publicação."""
        quer_legenda = self.cfg.youtube_legendas and legendas and legendas.exists()
        if not (quer_legenda or self.cfg.youtube_playlist_id):
            return
        if not self._pode_gerenciar():
            log.info("Legendas/playlist puladas: o login do YouTube é antigo. Rode 'python main.py youtube-login' "
                     "de novo para liberar esses recursos.")
            return
        if quer_legenda:
            try:
                yt.captions().insert(part="snippet", body={"snippet": {
                    "videoId": vid, "language": self.cfg.idioma.split("-")[0], "name": "Português", "isDraft": False}},
                    media_body=MediaFileUpload(str(legendas), mimetype="application/octet-stream")).execute()
                log.info("Legendas enviadas ao YouTube.")
            except HttpError as exc:
                log.info(f"Legendas não enviadas ({self._erro(exc)}).")
        if self.cfg.youtube_playlist_id:
            try:
                yt.playlistItems().insert(part="snippet", body={"snippet": {
                    "playlistId": self.cfg.youtube_playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": vid}}}).execute()
                log.info("Short adicionado à playlist.")
            except HttpError as exc:
                log.info(f"Não consegui adicionar à playlist ({self._erro(exc)}).")

    @staticmethod
    def _enviar_com_retry(pedido, HttpError) -> dict:
        resposta, tentativa = None, 0
        while resposta is None:
            try:
                status, resposta = pedido.next_chunk()
                if status:
                    log.info(f"  enviando… {int(status.progress() * 100)}%")
            except HttpError as exc:
                if exc.resp.status in (500, 502, 503, 504) and tentativa < 5:
                    tentativa += 1
                    espera = 2 ** tentativa + random.random()
                    log.warning(f"Erro {exc.resp.status} no envio; nova tentativa em {espera:.0f}s")
                    time.sleep(espera)
                    continue
                raise
            except (ConnectionError, TimeoutError, OSError) as exc:
                if tentativa >= 5:
                    raise ShortsError(f"Conexão perdida durante o envio: {exc}") from exc
                tentativa += 1
                time.sleep(2 ** tentativa)
        return resposta

    @staticmethod
    def _erro(exc) -> str:
        texto = str(exc)
        if "quotaExceeded" in texto or "dailyLimitExceeded" in texto:
            return "cota diária da API do YouTube esgotada (cerca de 6 envios por dia); tente amanhã"
        if "uploadLimitExceeded" in texto:
            return "limite de envios do canal atingido"
        if "forbidden" in texto.lower() or "403" in texto:
            return "sem permissão (verifique o canal e as credenciais)"
        return texto[:300]

    # ------------------------------------------------------------ estatísticas
    def estatisticas(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        yt = self.servico()
        res: dict[str, dict] = {}
        for i in range(0, len(ids), 50):
            itens = yt.videos().list(part="statistics", id=",".join(ids[i:i + 50])).execute().get("items", [])
            for it in itens:
                st = it.get("statistics", {})
                res[it["id"]] = {"views": int(st.get("viewCount", 0)), "likes": int(st.get("likeCount", 0)),
                                 "comentarios": int(st.get("commentCount", 0)),
                                 "atualizado": datetime.now().isoformat(timespec="minutes")}
        return res
