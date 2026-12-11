# CLAUDE.md

<!-- handoff:learnings:begin -->
## Session Learnings (auto-updated by handoff)

### Implicit Rules
- evquant: Python 3.11+ syntax (runs 3.13), pydantic v2 frozen extra=forbid, numpy/scipy, ruff line 100, mypy strict on src+tests, pytest pythonpath=src importlib filterwarnings=error, Node 22 for quant.js parity
- Layer order core_contracts→ingestion_cache→normalization_alignment→modeling_calibration→risk_bankroll→presentation_alerts; only ingestion_cache/clock.py reads clock
- Unconfirmed external details marked '# TODO [VERIFY]: <what, impact, source>'
- Risk premises: alpha 0.25; caps 2%/3%/10%; rho 0.50/0.05/0.20; min EV 2%
- User communicates in European Portuguese, terse; app text PT-PT with tabular-nums
- Commit trailers Co-Authored-By Claude Opus 5.5 + Claude-Session URL; push only to claude/dreamy-noether-ixjtqv; no PR unless asked; no model ids in repo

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

<!-- handoff:learnings:end -->
