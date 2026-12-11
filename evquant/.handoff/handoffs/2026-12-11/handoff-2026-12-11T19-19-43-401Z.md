---
date: 2026-12-11T19:19:43.401Z
project: evquant
session: f8e80f0b
schema_version: 1
next_steps_count: 5
has_blockers: false
keywords: evquant, entrega 2b, mesa-feed/3, quarter kelly, steam rlm, match context, mesa artifact
headline: Goal: evquant Marco 2 Entrega 2B — match context (fatigue, absences), causal Steam/RLM, quarter-line Kelly over Dixon-Co
---

# Session Handoff Snapshot
> **Generated:** 12/11/2026, 7:19:43 PM

## 🎯 High-Level Objective
* **Goal:** Goal: evquant Marco 2 Entrega 2B — match context (fatigue, absences), causal Steam/RLM, quarter-line Kelly over Dixon-Coles distribution, mesa-feed/3, Mesa app UI. Core intent: +EV/CLV betting system with strict anti-leakage (effective_ts <= t_decision < kickoff), functional core / imperative shell, JS↔Python parity, zero stubs, no invented APIs.

## 📌 Current State & Next Steps
* **Status:** Done: all 2B items (context.py, market_moves.py, quarter_kelly.py, mesa-feed/3 Python+JS, app UI, tests, README, artifact). Remaining: nothing for 2B; await user confirmation / next milestone (user previously gates each entrega on confirmation).
* **Next Action:** Await user confirmation or next milestone prompt before new work

### Remaining Queue
- [ ] After any change rerun: ruff check src tests app/*.py; ruff format --check; mypy; mypy --strict app/make_fixtures.py app/make_demo_feed.py; pytest; PYTHONPATH=src python3 app/make_fixtures.py <fx.json> && node app/quant.test.mjs <fx.json>
- [ ] Visual audit: scratchpad audit2/audit.mjs with python3 -m http.server 8765 from app/; server flow audit/audit.mjs with API on port 8765; stop servers by PID
- [ ] Artifact republish: list_files first, base_version 1797016716-638a
- [ ] Open TODO [VERIFY]: API-Football null shots/key passes semantics, null player.id in lineups, free-plan quota

## 🛠️ Modified Files Delta
* evquant/app/index.html: QF entries for 5 new flags; feed v3 rows (context line, Steam/RLM chips, Kelly mode), detail ctxBlock + movesBlock, quick filters #feed-q, synthetic banner, Exemplo real/Demo sintética buttons, Analisar sizeNewBetDist + #kmode + #mvline, synthetic reg block, Rever for started, weekly review #rv-due/#nrev/CLV per week #wk, 360px outs grid, NBSP units, claude:search meta
* evquant/app/make_demo_feed.py: AH steam 0.03→0.05 with comment
* evquant/app/examples/mesa-feed-demo-sintetico.{json,csv}: regenerated
* evquant/README.md: 2B section, --context/--venues, demo command, example renames, parity notes, TODO VERIFY list
* evquant/tests/*: 2B tests (context, market_moves, quarter_kelly, schemas v3, api_football, canonical_ids, feed) committed in a202398

## 🚫 Failed Approaches (DO NOT RETRY)
* Approach: audit page.goto to same URL with different hash → Result: SPA state (feed filter) persisted into next step → Lesson: click filters explicitly per step
* Approach: register bet from real example at feed odds → Result: no opportunity EV>=2%, register disabled → Lesson: audit raises user odd ×1.08 before registering
* Approach: importlib spec_from_file_location for app/make_demo_feed.py without sys.modules → Result: dataclass slots error → Lesson: register module in sys.modules before exec_module
* Approach: pytest.raises(ValueError) broad → Result: ruff PT011 → Lesson: always add match regex or specific error class

## 🔑 Crucial Context & Implicit Rules
* evquant: Python 3.11+ syntax (runs 3.13), pydantic v2 frozen extra=forbid, numpy/scipy, ruff line 100, mypy strict on src+tests, pytest pythonpath=src importlib filterwarnings=error, Node 22 for quant.js parity
* Layer order core_contracts→ingestion_cache→normalization_alignment→modeling_calibration→risk_bankroll→presentation_alerts; only ingestion_cache/clock.py reads clock
* Unconfirmed external details marked '# TODO [VERIFY]: <what, impact, source>'
* Risk premises: alpha 0.25; caps 2%/3%/10%; rho 0.50/0.05/0.20; min EV 2%
* User communicates in European Portuguese, terse; app text PT-PT with tabular-nums
* Commit trailers Co-Authored-By Claude Opus 5.5 + Claude-Session URL; push only to claude/dreamy-noether-ixjtqv; no PR unless asked; no model ids in repo

## Key Decisions
- Decision: Steam/RLM signals informational only, never change p_used — Reason: no calibration vs CLV yet; avoid unvalidated edge
- Decision: RLM is a proxy (sharp up vs soft median down) — Reason: no confirmed free source of public bet percentages
- Decision: context coefficients are documented priors, missing data neutral + flagged — Reason: no invention; calibrate later via OOS log-loss (walk_forward_oos adjust)
- Decision: Kelly mode 'distribution' iff match.model && quarter line && no kelly_binary_approx; distribution tilted so W/(W+L)=p_used — Reason: E[log] optimum on split lines; parity with Python quarter_kelly
- Decision: demo AH steam raised 3→5 p.p. in app/make_demo_feed.py, demo files regenerated — Reason: demo had no quarter-line value, Kelly distribution always 0%
- Decision: started matches openable via 'Rever' (registration blocked); synthetic feeds block registration — Reason: examples all past kickoff; demo must never be registered
- Decision: weekly review done-marker in localStorage key mesa-valor:review:v1, due = most recent Sunday 18:00 local not marked and bets exist — Reason: simple, per-browser; no Claude db schema change
- Decision: <=600px calc outcome grid two rows per outcome — Reason: AH labels truncated at 360px
- Decision: pct/pp/rel use NBSP before % and p.p. — Reason: numbers split from units on wrap
- Decision: handoff written to evquant/ not repo root — Reason: repo-root CLAUDE.md learnings block belongs to video project and would be overwritten

## Summary
Entrega 2B complete and pushed (fb5e9ae core, a202398 tests+JS v3+examples, c2cd51a app+README+demo tweak) on branch claude/dreamy-noether-ixjtqv. Mesa artifact b460b184-05c7-44ad-ac43-446c39a73c6a republished → version 1797016716-638a (read owner, no shared_live). Checks: pytest 1272 pass (filterwarnings=error), mypy strict 83 files + app scripts, ruff check/format clean, parity 45592 checks incl 920 quarter-Kelly cases, visual audit 360/768/1280 light+dark 0 problems, server-flow audit POST /v1/executions 201. Final PT-PT report given to user.

---
*A short hint surfaces on session start; full context loads only if your next prompt matches a keyword above, or via manual `/handoff-resume`. The same record is available as a sibling `.json` file for external tools.*