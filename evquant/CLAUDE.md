# CLAUDE.md

<!-- handoff:learnings:begin -->
## Session Learnings (auto-updated by handoff)

### Implicit Rules
- evquant: Python 3.11+ syntax (runs 3.13), pydantic v2 frozen extra=forbid, numpy/scipy, ruff line 100, mypy strict on src+tests, pytest pythonpath=src importlib filterwarnings=error, Node 22 for quant.js parity
- Unconfirmed external details marked '# TODO [VERIFY]: <what, impact, source>'
- Risk premises: alpha 0.25; caps 2%/3%/10%; rho 0.50/0.05/0.20; min EV 2%
- User communicates in European Portuguese, terse; app text PT-PT with tabular-nums
- Commit trailers Co-Authored-By Claude Opus 5.5 + Claude-Session URL; push only to claude/dreamy-noether-ixjtqv; no PR unless asked; no model ids in repo
- Only ingestion_cache/clock.py reads the clock
- Layer order now core_contracts→ingestion_cache→normalization_alignment→modeling_calibration→risk_bankroll→presentation_alerts→orchestration (tests/test_architecture.py LAYERS)
- Env vars: THE_ODDS_API_KEY (required for live odds), API_FOOTBALL_KEY (optional, free plan lacks current season); process env overrides evquant/.env
- CLI run from evquant/: PYTHONPATH=src python3 -m evquant.orchestration run|status|feed|aliases-missing; config default config/orchestrator.yaml else example
- The Odds API has no Portuguese-licensed books; bet365 only bet365_au (paid); defaults pinnacle + 9 EU/UK books = 1 credit per h2h snapshot
- Single-process lock data/evquant.sqlite.lock required for probe rebase (may lower used)

### Key Decisions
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
- Decision: free /v4/sports probe each cycle rebases quota ledger to source counter — Reason: period misalignment and uncharged empty responses; safe only with single-process lock
- Decision: odds snapshots by bands (longa 36h/12h, media 12h/6h, curta 3h/2h, fecho 75m/1h) with monthly pacing 15% burst + elapsed fraction of (500-60); curta/fecho may use reserve — Reason: stay within 500 credits while keeping closing lines for CLV
- Decision: default markets h2h only — Reason: docs say spreads/totals mainly US sports; each market multiplies cost
- Decision: API-Football disabled in example; refusal → 24h backoff + note — Reason: free plan only seasons Year-4..Year-2 (2022-2024)
- Decision: unknown The Odds API team names get exact provisional ids toa.<slug> (market-only), aliases-missing suggests by slug suffix or same alias elsewhere, writes separate file to review — Reason: no fuzzy matching, no silent mapping
- Decision: live feed replays all /odds observations <= t incl duplicates; canonical kickoff per event from latest observation; FD only kickoff <= t, TOA only kickoff > t — Reason: as-of history + avoid conflicting kickoffs in normalize_fixture_batch/asof_select
- Decision: feed regenerated when new data, missing/unreadable, or older than refresh_every 30 min; atomic writes — Reason: API re-reads file per request

<!-- handoff:learnings:end -->
- Decision: Entrega 3 multiples alpha 0.10, cap 1% per multiple, each multiple counts whole toward 3% per match and 10% per round (positions {events,rounds,stake_pct}; singles see them via projectPositions) — Reason: user-approved prudent sizing for correlated-risk products
- Decision: recommend only among user's books (config/settings books, main_book); else min-odds card with «A minha odd»; quarter lines excluded from multiples; live markets 1X2 only — Reason: user decisions E3
- Decision: confidence badge Baixa (stale/provider_stale, clock_skew, devig fallback, signal on another outcome) / Média (no context, incomplete context, fallback model, market-only blend) / Alta — Reason: user-approved rules
- Decision: API keys only in .env via `set-key` (getpass); app shows configurada/em falta from GET /v1/status (mesa-status/1) — Reason: never expose keys in browser
- Decision: demo and historical example viewed at their generated_at clock in Oportunidades; registration always uses real clock and is blocked — Reason: demo feed is fixed in Jan 2026
