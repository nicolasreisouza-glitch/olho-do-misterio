# CLAUDE.md

<!-- handoff:learnings:begin -->
## Session Learnings (auto-updated by handoff)

### Implicit Rules
- Stack: Python 3.12, PIL/numpy frame rendering, ffmpeg (rubberband), faster-whisper, Gemini API (text gemini-flash/lite, TTS gemini-2.5-flash-preview-tts voice Algenib), Pixabay API, YouTube Data API (100 uploads/day bucket)
- User language: European Portuguese; communicate in PT, terse
- Local working copy /home/user/shorts-factory mirrors modules; production repo /home/user/olho-do-misterio (push to main, commit trailer Co-Authored-By Claude + Claude-Session)
- Memory commits 'memória do agente longo (perfil) ✓ slot=YYYY-MM-DDTHH:MMZ' drive guard dedupe
- Env/secrets: GEMINI_API_KEY (comma list or _2.._9), PIXABAY_API_KEY, YOUTUBE_TOKEN_JSON (base OAuth client), LONGO_FPS/LONGO_CRF/LONGO_BITRATE/LONGO_MIN_MINUTOS, TTS_PROVIDER, GEMINI_TTS_VOICE/WPM
- Never commit .env/credenciais/; keys user pasted should be rotated

### Key Decisions
- Decision: new modules/tatico.py (terrain, NATO unit blocks moving de→para, curved arrows, clash dust, obstacles, faction legend, emblem flags) — Reason: battle videos lacked the actual maneuver; top channels use tactical maps
- Decision: roteiro.lados A/B {nome,bandeira,paises}; RenderizadorDesenho.cod maps A/B and modern ISO inside a faction's paises to faction flag — Reason: LLM wrote PT/ES for 1385 giving anachronistic flags
- Decision: _continuidade_tatica keeps unmentioned units at last position, resets per chapter; obstacle-named units auto-converted to obstaculos — Reason: LLM produced near-empty maps and fake 'COVAS/FOSSOS' troop units
- Decision: unit repulsion + clamp y 0.2–0.71H; tatico title/legend drawn after camera in quadro override — Reason: overlaps and zoom cropping
- Decision: era via r.antigo + r.era (antiga→elmo, medieval→elmo_medieval); guerra converts bonecos/multidao to bolas; stock only landscapes, max len/8, never on tatico/mapa — Reason: anachronisms and irrelevant stock (Neptune statue)
- Decision: guerra thumbnail A = fullest tatico frame + 'X MIL VS Y MIL' pills in faction colors + battle-name ribbon + countryballs; B = giant battle name + superlative ribbon + flags VS — Reason: patterns from top battle videos (BazBattles, Brasão de Armas)
- Decision: 6 title candidates scored by AgenteLongo._nota_titulo (numbers contrast, '?', superlative, year, 40–72 chars) — Reason: CTR request
- Decision: Gemini TTS blocks 2400 chars (~6 req/video), tempo clamp 0.9–1.35 toward 145 wpm, wait retryDelay on per-minute 429, Edge only on PerDay — Reason: tiny free quota and fast Algenib speech made video <13 min
- Decision: MIN_MINUTOS=13 with roteiro expansion loop + narration duration check raising ShortsError — Reason: user requires ≥13 min
- Decision: canal misterio = Shorts de SOBREVIVÊNCIA pt-PT (modules/sobrevivencia.py): dossiê de pesquisa (Wikipédia REST + LLM) antes do guião, gancho letal, 2 planos por cena (cortes ~2,5 s), grade fria por LUT, filtro anti-postal (só selva/floresta/chuva/tempestade/caverna), _ptpt corrige PT-BR (Saara, despenca, gerúndio) — Reason: Shorts/vídeos "de merda" (imagens irrelevantes, história morna, áudio fraco)
- Decision: Gemini gratuito: gemini-flash-latest só dá 20 pedidos/dia; ordem fortes (3.6/3.5/3-flash-preview) para escrever e leves para visão; 3.7/3.8-flash e pro exigem faturação; TTS tenta todas as chaves antes de cair no Edge — Reason: cota diária esgotava e o guião saía fraco
- Decision: música dos Shorts com camada média (150–1400 Hz) e ostinato porque 97% da energia estava <150 Hz e o telemóvel não reproduz; vídeos longos usam ritmo=0.5 — Reason: "áudio de merda"
- Decision: sem suicídio/automutilação/gore/crueldade animal em guiões; AGENTE_NOTA_MINIMA=8.5 e RODADAS_QA=2 no canal misterio — Reason: monetização e qualidade
- Decision: long-channel YouTube tokens AES-encrypted in credenciais-nuvem/ (pass = client_secret of YOUTUBE_TOKEN_JSON + ':tokens-canais') via ligar-canal.yml — Reason: proxy forbids writing GitHub secrets

<!-- handoff:learnings:end -->
