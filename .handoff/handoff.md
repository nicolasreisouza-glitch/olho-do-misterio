---
date: 2026-12-01T14:21:53.501Z
project: olho-do-misterio
session: 7648a207
schema_version: 1
next_steps_count: 5
has_blockers: false
keywords: mapa da guerra, tatico, agente-longos, thumbnails, gemini tts, titles ctr, youtube long videos, shorts
headline: Goal: fully automated YouTube content factory (repo nicolasreisouza-glitch/olho-do-misterio, public, GitHub Actions, no 
---

# Session Handoff Snapshot
> **Generated:** 12/1/2026, 2:21:53 PM

## 🎯 High-Level Objective
* **Goal:** Goal: fully automated YouTube content factory (repo nicolasreisouza-glitch/olho-do-misterio, public, GitHub Actions, no PC needed). Shorts channels misterio+explica via agente-shorts.yml (publish-ahead slots). Long-video channel "Mapa da Guerra" (perfil guerra) daily via agente-longos.yml, publishAt 12:00 Europe/Lisbon. Intent: user wants hands-off daily publishing with pro quality, high CTR, ≥13 min long videos.

## 📌 Current State & Next Steps
* **Status:** Done: all code pushed to main (last commit 3594908). Schedule: only guerra matrix on cron 05:23/08:23 UTC. Remaining: verify first v2 scheduled run 2026-12-02 (tatico maps density, title choice, thumbnail, Algenib voice; TTS quota fresh daily ~10-15 req/project). Gemini TTS free quota is the main fragility → recommend billing. Shorts untouched (Edge voice).
* **Next Action:** Check 2026-12-02 scheduled agente-longos run (guerra): logs for TTS Algenib, tatico count, chosen title, thumbnail; download artifact and review frames

### Remaining Queue
- [ ] If tatico maps still sparse/odd, tune prompt in desenho.descricao_catalogo and _continuidade_tatica
- [ ] Recommend user enable Gemini API billing (removes TTS daily quota, enables more videos/day)
- [ ] Optional: user may delete/keep the ese Sol video scheduled 2026-12-01
- [ ] Shorts pipeline unchanged — only touch if user asks

## 🛠️ Modified Files Delta
* modules/tatico.py: new — terrain, units, arrows, clash, obstacles, legend, EMBLEMAS flags
* modules/desenho.py: tatico scene, lados/cod/chapeu, era helmets, overlap repulsion, overlay title/legend, numero blur bg, colored bars, captions box, vignette, chapter titles
* modules/longo.py: lados in plan, continuity/obstacles, guerra stock rules, CTR titles (_nota_titulo), guerra thumbnails, min 13 min, retomar reuse (narracao_tempos.json, stock.json), Gemini TTS default for longs, 1080p60 12M
* modules/voice.py: Gemini TTS provider (blocks, silence trim, rubberband tempo, whisper alignment, 429 handling)
* modules/render.py: RENDER_BITRATE/RENDER_PRESET
* modules/llm.py: multi-key Gemini + skip models with daily quota exhausted
* modules/agent.py: _narracao_salva finds audio next to json
* .github/workflows/agente-longos.yml: guerra-only schedule, guard slots, encrypted tokens, refazer/apagar_video inputs
* .github/workflows/ligar-canal.yml + scripts/ligar_canal_nuvem.py: link channel OAuth without PC, banner/description
* canais/ese.env, canais/guerra.env, assets/canais/*: channel profiles and branding

## 🚫 Failed Approaches (DO NOT RETRY)
* Approach: ElevenLabs for narration → Result: free tier 9k chars/month, one 14-min video needs ~13k → Lesson: use Gemini TTS or paid plan
* Approach: control user's Windows PC from cloud (Desktop Commander, Remote Control folders, Claude in Chrome) → Result: DC runs in cloud VM, folders not served to cloud, Chrome extension only for local sessions → Lesson: user ran 'claude --teleport session_01Bcg5E2bTj8hoSmHAQDnjJ1' in C:\Users\Fabio\olho-do-misterio for browser/account tasks
* Approach: gh api to change repo visibility/list secrets → Result: 403 from proxy → Lesson: settings/secrets need the user or local session
* Approach: 2 long videos/day on Gemini TTS free tier → Result: daily 429 mid-video, fallback to Edge voice → Lesson: keep 1/day or enable Gemini billing
* Approach: thumbnail frame chosen by heuristic score only → Result: picked low-quality irrelevant clip → Lesson: add HD Pixabay photos of focal subject + vision pick (ese), tatico frame for guerra

## 🔑 Crucial Context & Implicit Rules
* Stack: Python 3.12, PIL/numpy frame rendering, ffmpeg (rubberband), faster-whisper, Gemini API (text gemini-flash/lite, TTS gemini-2.5-flash-preview-tts voice Algenib), Pixabay API, YouTube Data API (100 uploads/day bucket)
* User language: European Portuguese; communicate in PT, terse
* Local working copy /home/user/shorts-factory mirrors modules; production repo /home/user/olho-do-misterio (push to main, commit trailer Co-Authored-By Claude + Claude-Session)
* Memory commits 'memória do agente longo (perfil) ✓ slot=YYYY-MM-DDTHH:MMZ' drive guard dedupe
* Env/secrets: GEMINI_API_KEY (comma list or _2.._9), PIXABAY_API_KEY, YOUTUBE_TOKEN_JSON (base OAuth client), LONGO_FPS/LONGO_CRF/LONGO_BITRATE/LONGO_MIN_MINUTOS, TTS_PROVIDER, GEMINI_TTS_VOICE/WPM
* Never commit .env/credenciais/; keys user pasted should be rotated

## Key Decisions
- Decision: new modules/tatico.py (terrain, NATO unit blocks moving de→para, curved arrows, clash dust, obstacles, faction legend, emblem flags) — Reason: battle videos lacked the actual maneuver; top channels use tactical maps
- Decision: roteiro.lados A/B {nome,bandeira,paises}; RenderizadorDesenho.cod maps A/B and modern ISO inside a faction's paises to faction flag — Reason: LLM wrote PT/ES for 1385 giving anachronistic flags
- Decision: _continuidade_tatica keeps unmentioned units at last position, resets per chapter; obstacle-named units auto-converted to obstaculos — Reason: LLM produced near-empty maps and fake 'COVAS/FOSSOS' troop units
- Decision: unit repulsion + clamp y 0.2–0.71H; tatico title/legend drawn after camera in quadro override — Reason: overlaps and zoom cropping
- Decision: era via r.antigo + r.era (antiga→elmo, medieval→elmo_medieval); guerra converts bonecos/multidao to bolas; stock only landscapes, max len/8, never on tatico/mapa — Reason: anachronisms and irrelevant stock (Neptune statue)
- Decision: guerra thumbnail A = fullest tatico frame + 'X MIL VS Y MIL' pills in faction colors + battle-name ribbon + countryballs; B = giant battle name + superlative ribbon + flags VS — Reason: patterns from top battle videos (BazBattles, Brasão de Armas)
- Decision: 6 title candidates scored by AgenteLongo._nota_titulo (numbers contrast, '?', superlative, year, 40–72 chars) — Reason: CTR request
- Decision: Gemini TTS blocks 2400 chars (~6 req/video), tempo clamp 0.9–1.35 toward 145 wpm, wait retryDelay on per-minute 429, Edge only on PerDay — Reason: tiny free quota and fast Algenib speech made video <13 min
- Decision: MIN_MINUTOS=13 with roteiro expansion loop + narration duration check raising ShortsError — Reason: user requires ≥13 min
- Decision: long-channel YouTube tokens AES-encrypted in credenciais-nuvem/ (pass = client_secret of YOUTUBE_TOKEN_JSON + ':tokens-canais') via ligar-canal.yml — Reason: proxy forbids writing GitHub secrets

## 🙋 User Contribution (human-authored)
Created YouTube channels, made repo public and linked tokens using local Claude (teleported session); approved v3 polish; requested catchy titles/thumbs and war-video improvements; asked about Wan2GP (no GPU available in cloud).

## 🙋 User Decisions (made by the human)
- **Cancel channel 'E Se Acontecesse?' and focus on Shorts + Mapa da Guerra**
  - Reason: war videos still weak; wants focus
- **Long videos at least 13 minutes**
  - Reason: explicit requirement
- **1 long video per channel per day (not 3)**
  - Reason: accepted recommendation after asking about 3/day
- **Make repo public**
  - Reason: Actions minutes limit on private repo
  - Rejected: private with 1 channel; paid plan
- **Redo first long videos with Algenib voice**
  - Reason: Edge voice worse

## Summary
Session: long-video pipeline upgraded (Gemini TTS Algenib, 1080p60 12Mbps, Pixabay stock, dissolves, captions, A/B thumbnails); long channels created/linked by user via local Claude teleport; ligar-canal workflow + encrypted tokens; repo made public; min 13 min enforced; first 2 long videos published 2026-12-01 12:00 (redone with Algenib). User then cancelled "E Se Acontecesse?" (removed from schedule) and asked to fix weak war videos + catchy titles/thumbs → built Mapa da Guerra v2 (tactical animated maps, era flags, continuity, obstacles, CTR titles/thumbs). Test video Aljubarrota rendered in CI (pre-fix, Edge voice, not published).

---
*A short hint surfaces on session start; full context loads only if your next prompt matches a keyword above, or via manual `/handoff-resume`. The same record is available as a sibling `.json` file for external tools.*