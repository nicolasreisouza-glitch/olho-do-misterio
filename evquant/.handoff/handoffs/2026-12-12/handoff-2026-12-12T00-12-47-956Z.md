---
date: 2026-12-12T00:12:47.956Z
project: evquant
session: ca255705
schema_version: 1
next_steps_count: 4
has_blockers: false
keywords: orchestrator, the odds api, free plan, quota, collection plan, live feed, aliases missing, api-football
headline: evquant free-tier orchestrator: SQLite cache + scheduled collection (The Odds API free 500 credits/month, Football-Data 
---

# Session Handoff Snapshot
> **Generated:** 12/12/2026, 12:12:47 AM

## 🎯 High-Level Objective
* **Goal:** evquant free-tier orchestrator: SQLite cache + scheduled collection (The Odds API free 500 credits/month, Football-Data CSV, optional API-Football) + live mesa-feed/3 for the Mesa API. Core intent: zero cost, never blow quotas, strict anti-leakage (effective_ts <= t_decision < kickoff), no invented APIs/limits, zero stubs.

## 📌 Current State & Next Steps
* **Status:** Done and pushed (de447a5 on claude/dreamy-noether-ixjtqv): orchestration layer (settings/.env, collector, live_feed, aliases, lock, CLI), pure collection_plan, free requests + probe quota rebase, configs, README section, 1372 tests green. Real smoke run without key: 12 real Football-Data CSVs fetched/parsed, 0 skipped rows after adding 2026/27 promoted teams; model fit on 6 leagues ~4 s. Not yet exercised against the real The Odds API (user has no key yet).
* **Next Action:** Await user: create free The Odds API account, put THE_ODDS_API_KEY in evquant/.env, run 'python -m evquant.orchestration status' then 'run'

### Remaining Queue
- [ ] After first real /odds snapshot: run aliases-missing --write config/aliases.yaml, review, point aliases: to it; verify TODO VERIFY items (soccer outcome names Draw, quota reset day via x-requests-* headers)
- [ ] After any change rerun: ruff check/format src tests app/*.py; mypy src tests; mypy --strict app scripts; pytest; make_fixtures + node app/quant.test.mjs
- [ ] Optional: Mesa artifact republish only if app changes (list_files first, base_version 1797016716-638a)

## 🛠️ Modified Files Delta
* evquant/src/evquant/orchestration/*: new top layer (settings, sources, collector, live_feed, aliases, lock, cli, __main__)
* evquant/src/evquant/ingestion_cache/collection_plan.py: new pure planner (odds bands + monthly pacing, TTL jobs)
* evquant/src/evquant/ingestion_cache/adapters/the_odds_api.py: build_sports_request/build_events_request, cost 0 for free endpoints
* evquant/src/evquant/ingestion_cache/adapters/api_football.py: build_status_request, confirmed free plan facts
* evquant/src/evquant/ingestion_cache/quota.py: rebased_used + rebase_from_probe
* evquant/src/evquant/ingestion_cache/fetcher.py: cost-0 responses rebase ledger
* evquant/src/evquant/ingestion_cache/sqlite_store.py: observations, request_keys, last_attempt
* evquant/src/evquant/ingestion_cache/clock.py: sleep_seconds
* evquant/src/evquant/presentation_alerts/feed.py: read_venues public
* evquant/config/orchestrator.example.yaml, .env.example, .gitignore (.env), ingestion.example.yaml (500/month, api_football), aliases.example.yaml (UCL/UEL, 2026/27 promoted teams, version 2026-12-12)
* evquant/tests/orchestration/*, tests/ingestion_cache/test_collection_plan.py + additions
* evquant/README.md: Orquestrador section

## 🚫 Failed Approaches (DO NOT RETRY)
* Approach: filter Football-Data rows by source_event_id → Result: FD fixtures have source_event_id None, all matched → Lesson: filter FD by kickoff <= t
* Approach: API-Football refusal note computed while planning jobs → Result: note only appeared next cycle → Lesson: compute notes after fetching (apif_notes)
* Approach: expecting a feed refresh at 25 min with refresh_every 30 min → Result: test wrong → Lesson: loop cycles 10:10/10:25/10:40, only last refreshes

## 🔑 Crucial Context & Implicit Rules
* Layer order now core_contracts→ingestion_cache→normalization_alignment→modeling_calibration→risk_bankroll→presentation_alerts→orchestration (tests/test_architecture.py LAYERS)
* Env vars: THE_ODDS_API_KEY (required for live odds), API_FOOTBALL_KEY (optional, free plan lacks current season); process env overrides evquant/.env
* CLI run from evquant/: PYTHONPATH=src python3 -m evquant.orchestration run|status|feed|aliases-missing; config default config/orchestrator.yaml else example
* The Odds API has no Portuguese-licensed books; bet365 only bet365_au (paid); defaults pinnacle + 9 EU/UK books = 1 credit per h2h snapshot
* Single-process lock data/evquant.sqlite.lock required for probe rebase (may lower used)

## Key Decisions
- Decision: free /v4/sports probe each cycle rebases quota ledger to source counter — Reason: period misalignment and uncharged empty responses; safe only with single-process lock
- Decision: odds snapshots by bands (longa 36h/12h, media 12h/6h, curta 3h/2h, fecho 75m/1h) with monthly pacing 15% burst + elapsed fraction of (500-60); curta/fecho may use reserve — Reason: stay within 500 credits while keeping closing lines for CLV
- Decision: default markets h2h only — Reason: docs say spreads/totals mainly US sports; each market multiplies cost
- Decision: API-Football disabled in example; refusal → 24h backoff + note — Reason: free plan only seasons Year-4..Year-2 (2022-2024)
- Decision: unknown The Odds API team names get exact provisional ids toa.<slug> (market-only), aliases-missing suggests by slug suffix or same alias elsewhere, writes separate file to review — Reason: no fuzzy matching, no silent mapping
- Decision: live feed replays all /odds observations <= t incl duplicates; canonical kickoff per event from latest observation; FD only kickoff <= t, TOA only kickoff > t — Reason: as-of history + avoid conflicting kickoffs in normalize_fixture_batch/asof_select
- Decision: feed regenerated when new data, missing/unreadable, or older than refresh_every 30 min; atomic writes — Reason: API re-reads file per request

## 🙋 User Decisions (made by the human)
- **Start 100% on free plans, create only the accounts strictly needed, no API keys yet**
  - Reason: zero cost

## Summary
Orchestrator for free tiers implemented and pushed (de447a5). Checks: pytest 1372 pass, mypy strict src+tests and app scripts, ruff clean, JS parity 45592 checks. Real Football-Data smoke run OK (12 CSVs, 0 skipped after adding promoted teams). Bookmakers confirmed from official list 2026-12-11: no PT-licensed books in The Odds API. Env vars for user: THE_ODDS_API_KEY required, API_FOOTBALL_KEY optional/not useful on free plan.

---
*A short hint surfaces on session start; full context loads only if your next prompt matches a keyword above, or via manual `/handoff-resume`. The same record is available as a sibling `.json` file for external tools.*