"""Camada única para os modelos de linguagem (Gemini, Claude, OpenAI, Groq).

`LLM.json(...)` devolve um objeto Python ou `None` quando nenhum provedor está
configurado ou todos falharam; quem chama decide o plano B. Com `imagens=[...]`
os provedores com visão (Gemini, Claude, OpenAI) também "olham" as imagens —
é assim que o agente avalia a mídia e os quadros do vídeo pronto.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from .config import Config
from .logger import get_logger

log = get_logger("llm")

# Modelos Claude que aceitam o parâmetro server-side `fallbacks`.
_CLAUDE_FALLBACK_MODELS = {
    "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
    "claude-fable-5-1", "claude-fable-5-2",
}
_COM_VISAO = {"gemini", "claude", "openai"}


class LLMError(RuntimeError):
    pass


def extrair_json(texto: str) -> Any:
    """Extrai o primeiro JSON válido de uma resposta (tolera ```json e texto extra)."""
    if not texto:
        raise ValueError("resposta vazia")
    limpo = re.sub(r"^```(?:json)?\s*|\s*```$", "", texto.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(limpo)
    except json.JSONDecodeError:
        pass
    for abre, fecha in (("{", "}"), ("[", "]")):
        ini = limpo.find(abre)
        fim = limpo.rfind(fecha)
        if ini != -1 and fim > ini:
            trecho = limpo[ini:fim + 1]
            for candidato in (trecho, re.sub(r",\s*([}\]])", r"\1", trecho)):
                try:
                    return json.loads(candidato)
                except json.JSONDecodeError:
                    continue
    raise ValueError("nenhum JSON válido encontrado na resposta")


def _jpeg_b64(imagem: Path | Image.Image, lado_max: int = 768) -> str:
    img = Image.open(imagem) if isinstance(imagem, (str, Path)) else imagem
    img = img.convert("RGB")
    img.thumbnail((lado_max, lado_max))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


class LLM:
    _gemini_ativa = 0  # índice da chave do Gemini que respondeu por último
    _esgotados: dict = {}  # (modelo, chave) → até quando a cota diária está gasta
    _lentos: dict = {}  # modelo → até quando está a pendurar (sem resposta): salta para o modelo seguinte

    def __init__(self, cfg: Config, rodadas: int = 1, espera_rodada: float = 60.0):
        self.cfg = cfg
        self._ordem = self._provedores()
        # "paciência": quantas vezes repetir a lista inteira de provedores quando todos falham
        # (útil no agente autônomo, quando o plano grátis do Gemini está sobrecarregado)
        self.rodadas = max(1, rodadas)
        self.espera_rodada = espera_rodada
        # escolha de imagens com os modelos fortes (formatos curtos, poucas chamadas); por omissão os leves
        self.visao_forte = False

    def _provedores(self) -> list[str]:
        cfg = self.cfg
        chaves = {
            "gemini": bool(cfg.gemini_api_key),
            "claude": bool(cfg.anthropic_api_key),
            "openai": bool(cfg.openai_api_key),
            "groq": bool(cfg.groq_api_key),
            "openrouter": bool(cfg.openrouter_api_key),
        }
        if cfg.llm_provider == "offline":
            return []
        if cfg.llm_provider in chaves:
            if not chaves[cfg.llm_provider]:
                log.warning(f"LLM_PROVIDER={cfg.llm_provider}, mas a chave correspondente está vazia. Usando modo offline.")
                return []
            # o escolhido vem primeiro; os outros com chave ficam de reserva
            return [cfg.llm_provider] + [p for p in ("claude", "gemini", "openai", "groq", "openrouter")
                                         if chaves[p] and p != cfg.llm_provider]
        return [p for p in ("claude", "gemini", "openai", "groq", "openrouter") if chaves[p]]

    @property
    def disponivel(self) -> bool:
        return bool(self._ordem)

    @property
    def tem_visao(self) -> bool:
        return any(p in _COM_VISAO for p in self._ordem)

    @property
    def descricao(self) -> str:
        return " → ".join(self._ordem) if self._ordem else "offline (sem chave de IA)"

    # ------------------------------------------------------------------ API
    def texto(self, prompt: str, system: str | None = None, json_mode: bool = False,
              imagens: list | None = None) -> str | None:
        b64 = [_jpeg_b64(i) for i in imagens] if imagens else None
        for rodada in range(self.rodadas):
            if rodada:
                log.info(f"Todas as IAs ocupadas; nova rodada em {self.espera_rodada:.0f}s ({rodada + 1}/{self.rodadas})…")
                time.sleep(self.espera_rodada)
            for provedor in self._ordem:
                if b64 and provedor not in _COM_VISAO:
                    continue
                try:
                    inicio = time.time()
                    resposta = getattr(self, f"_{provedor}")(prompt, system, json_mode, b64)
                    log.debug(f"{provedor} respondeu em {time.time() - inicio:.1f}s")
                    if resposta and resposta.strip():
                        return resposta
                    log.warning(f"{provedor} devolveu resposta vazia; tentando o próximo provedor.")
                except Exception as exc:  # noqa: BLE001 - queremos cair para o próximo provedor
                    log.warning(f"{provedor} falhou: {str(exc)[:160]}")
        return None

    def json(self, prompt: str, system: str | None = None, tentativas: int = 2,
             imagens: list | None = None) -> Any | None:
        if not self._ordem:
            return None
        for i in range(tentativas):
            bruto = self.texto(prompt, system, json_mode=True, imagens=imagens)
            if bruto is None:
                return None
            try:
                return extrair_json(bruto)
            except ValueError as exc:
                log.warning(f"Resposta da IA não era JSON válido ({exc}); tentativa {i + 1}/{tentativas}.")
                prompt = prompt + "\n\nIMPORTANTE: responda SOMENTE com JSON válido, sem texto fora do JSON."
        return None

    # ------------------------------------------------------------ provedores
    def _claude(self, prompt: str, system: str | None, json_mode: bool, imagens: list[str] | None) -> str:
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError("pacote 'anthropic' não instalado (pip install anthropic)") from exc

        client = anthropic.Anthropic(api_key=self.cfg.anthropic_api_key, timeout=180.0, max_retries=3)
        conteudo: list[dict] = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
                                for b in (imagens or [])]
        conteudo.append({"type": "text", "text": prompt})
        kwargs: dict[str, Any] = {
            "model": self.cfg.claude_model,
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": conteudo}],
            "output_config": {"effort": "medium"},
        }
        if system:
            kwargs["system"] = system
        try:
            if self.cfg.claude_model in _CLAUDE_FALLBACK_MODELS:
                resp = client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                resp = client.messages.create(**kwargs)
        except anthropic.AuthenticationError as exc:
            raise LLMError("chave ANTHROPIC_API_KEY inválida") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("limite de uso da API do Claude atingido (429)") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"erro HTTP {exc.status_code} da API do Claude: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"sem conexão com a API do Claude: {exc}") from exc

        if resp.stop_reason == "refusal":
            raise LLMError("o Claude recusou este pedido")
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def _compat_openai(self, url: str, chave: str, modelo: str, nome: str, prompt: str, system: str | None,
                       json_mode: bool, imagens: list[str] | None) -> str:
        mensagens: list[dict] = []
        if system:
            mensagens.append({"role": "system", "content": system})
        if imagens:
            conteudo = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in imagens]
            conteudo.append({"type": "text", "text": prompt})
            mensagens.append({"role": "user", "content": conteudo})
        else:
            mensagens.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {"model": modelo, "messages": mensagens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        dados = self._post_com_retry(url, headers={"Authorization": f"Bearer {chave}"}, payload=payload, nome=nome)
        return dados["choices"][0]["message"]["content"]

    def _openai(self, prompt, system, json_mode, imagens) -> str:
        return self._compat_openai("https://api.openai.com/v1/chat/completions", self.cfg.openai_api_key,
                                   self.cfg.openai_model, "OpenAI", prompt, system, json_mode, imagens)

    def _openrouter(self, prompt, system, json_mode, imagens) -> str:
        return self._compat_openai("https://openrouter.ai/api/v1/chat/completions", self.cfg.openrouter_api_key,
                                   self.cfg.openrouter_model, "OpenRouter", prompt, system, json_mode, None)

    def _groq(self, prompt, system, json_mode, imagens) -> str:
        return self._compat_openai("https://api.groq.com/openai/v1/chat/completions", self.cfg.groq_api_key,
                                   self.cfg.groq_model, "Groq", prompt, system, json_mode, None)

    def _gemini(self, prompt: str, system: str | None, json_mode: bool, imagens: list[str] | None) -> str:
        modelos: list[str] = []
        # cada modelo tem cota grátis própria (o flash-latest só dá 20 pedidos/dia por projeto): se um estiver
        # sobrecarregado/esgotado, tenta o próximo. Escrever (guião, crítica, ideias) usa primeiro os modelos FORTES;
        # olhar para imagens (escolha de mídia, revisão) usa primeiro os "lite", que têm mais cota — assim a cota dos
        # fortes chega para os guiões do dia inteiro
        # (3.7/3.8-flash e os "pro" não têm cota grátis: só entram via GEMINI_MODEL, com faturação ativa)
        fortes = ("gemini-3.6-flash", "gemini-3.5-flash", "gemini-3-flash-preview", "gemini-flash-latest")
        leves = ("gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite")
        escolhido = self.cfg.gemini_model if self.cfg.gemini_model != "gemini-flash-latest" else ""
        for m in (escolhido, *(leves + fortes if imagens and not self.visao_forte else fortes + leves)):
            if m and m not in modelos:
                modelos.append(m)
        partes: list[dict] = [{"inline_data": {"mime_type": "image/jpeg", "data": b}} for b in (imagens or [])]
        partes.append({"text": prompt})
        payload: dict[str, Any] = {"contents": [{"role": "user", "parts": partes}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if json_mode:
            payload["generationConfig"] = {"responseMimeType": "application/json"}
        ultimo_erro: Exception | None = None
        # várias chaves (de projetos Google diferentes, cada um com a sua cota grátis): GEMINI_API_KEY=k1,k2,k3
        # ou GEMINI_API_KEY_2, _3…; a chave que respondeu por último é a primeira a ser tentada
        chaves = [k.strip() for k in self.cfg.gemini_api_key.split(",") if k.strip()]
        chaves += [os.environ[f"GEMINI_API_KEY_{i}"].strip() for i in range(2, 10)
                   if os.environ.get(f"GEMINI_API_KEY_{i}", "").strip()]
        chaves = list(dict.fromkeys(chaves))
        inicio = LLM._gemini_ativa % max(1, len(chaves))
        chaves = chaves[inicio:] + chaves[:inicio]
        tentativas_pares = [(m, k) for m in modelos for k in chaves]
        agora = time.time()
        for modelo, chave in tentativas_pares:
            if LLM._esgotados.get((modelo, chave), 0) > agora:  # cota do dia gasta: nem tenta (poupa minutos)
                continue
            if LLM._lentos.get(modelo, 0) > time.time():  # modelo sobrecarregado: as outras chaves também penduram
                continue
            try:
                dados = self._post_com_retry(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent",
                    headers={"x-goog-api-key": chave},
                    payload=payload,
                    nome=f"Gemini ({modelo}{'' if len(chaves) == 1 else ', chave ' + str(chaves.index(chave) + 1)})",
                    tentativas=2,
                    timeout=120,  # os modelos fortes "pensam" antes de escrever um guião inteiro
                )
                LLM._gemini_ativa = (inicio + chaves.index(chave)) % len(chaves)
                cand = (dados.get("candidates") or [{}])[0]
                partes_resp = (cand.get("content") or {}).get("parts") or []
                texto = "".join(p.get("text", "") for p in partes_resp)
                if not texto:
                    raise LLMError(f"resposta vazia (finishReason={cand.get('finishReason')})")
                return texto
            except (LLMError, KeyError, IndexError) as exc:
                ultimo_erro = exc
                if "cota diária" in str(exc):
                    LLM._esgotados[(modelo, chave)] = time.time() + 3600
                elif "HTTP 404" in str(exc):  # modelo retirado/inexistente para esta conta: não insistir hoje
                    LLM._lentos[modelo] = time.time() + 86400
                elif "sem resposta (tempo esgotado)" in str(exc) or re.search(r"HTTP 50[034]", str(exc)):
                    LLM._lentos[modelo] = time.time() + (900 if "tempo esgotado" in str(exc) else 300)
                    log.info(f"Gemini {modelo} não responde; uso outro modelo nos próximos 15 min.")
                log.debug(f"Gemini {modelo} falhou: {exc}")
        raise LLMError(str(ultimo_erro or "todas as cotas do Gemini esgotadas por agora"))

    def _post_com_retry(self, url: str, headers: dict, payload: dict, nome: str, tentativas: int = 3,
                        timeout: int = 120) -> dict:
        espera = 3.0
        for i in range(tentativas):
            try:
                r = requests.post(url, headers={"Content-Type": "application/json", **headers},
                                  json=payload, timeout=timeout)
            except requests.Timeout as exc:  # pendurado: insistir só gasta minutos
                raise LLMError(f"{nome}: sem resposta (tempo esgotado)") from exc
            except requests.RequestException as exc:
                if i == tentativas - 1:
                    raise LLMError(f"sem conexão com {nome}: {exc}") from exc
                time.sleep(espera)
                espera *= 2
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 and re.search(r"PerDay|per day|quota", r.text, re.I) and \
                    not re.search(r"PerMinute|per minute", r.text, re.I):
                raise LLMError(f"{nome}: cota diária esgotada (HTTP 429)")
            if r.status_code in (429, 500, 502, 503, 504) and i < tentativas - 1:
                log.info(f"{nome} ocupado (HTTP {r.status_code}); nova tentativa em {espera:.0f}s…")
                time.sleep(espera)
                espera *= 2
                continue
            detalhe = r.text[:300].replace("\n", " ")
            if r.status_code in (401, 403):
                raise LLMError(f"{nome}: chave inválida ou sem permissão (HTTP {r.status_code})")
            raise LLMError(f"{nome}: HTTP {r.status_code} {detalhe}")
        raise LLMError(f"{nome}: sem resposta após {tentativas} tentativas")
