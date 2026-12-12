// Valida app/quant.js contra fixtures do núcleo Python: node app/quant.test.mjs <fixtures.json>
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import assert from 'node:assert/strict';

const Q = createRequire(import.meta.url)('./quant.js');
const fx = JSON.parse(readFileSync(process.argv[2], 'utf8'));
let n = 0;
const close = (a, b, tol, msg) => { assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`); n++; };

for (const c of fx.devig) {
  if (c.error) {
    assert.throws(() => Q.devig(c.odds, c.method), (e) => e.code === 'devig_degenerate', JSON.stringify(c.odds));
    n++;
    continue;
  }
  const r = Q.devig(c.odds, c.method);
  assert.equal(r.methodUsed, c.used, `método ${JSON.stringify(c.odds)} ${c.method}`);
  assert.deepEqual([...r.flags], c.flags, `flags ${JSON.stringify(c.odds)} ${c.method}`);
  r.probabilities.forEach((p, i) => close(p, c.p[i], 1e-10, `p ${JSON.stringify(c.odds)} ${c.method}`));
  if (c.param === null) assert.equal(r.parameter, null);
  else close(r.parameter, c.param, 1e-9 * Math.max(1, Math.abs(c.param)), `param ${c.method}`);
  close(r.probabilities.reduce((s, x) => s + x, 0), 1, 1e-12, 'soma');
}

// Paridade bit a bit com risk_bankroll/sequential.py (apostas abertas e configurações aleatórias).
const same = (a, b, msg) => { assert.ok(Object.is(a, b), `${msg}: ${a} vs ${b}`); n++; };
for (const c of fx.sequential) {
  const d = Q.sizeNewBet(c.cand, c.open, c.cfg);
  const where = JSON.stringify(c.cand);
  for (const k of ['ev', 'kellyFull', 'kellyFrac', 'corr', 'stakePct', 'usedEvent', 'usedRound']) same(d[k], c.out[k], `${k} ${where}`);
  assert.deepEqual(d.adjustments, c.out.adjustments, `ajustes (ordem) ${where}`);
  same(Q.finalStake(d, c.min_ev), c.final, `stake final ${where}`);
  same(Q.minValueOdds(c.cand.p, c.min_ev), c.min_odds, `odd mínima ${where}`);
}
for (const c of fx.kelly) { // sem apostas abertas: igual ao size_stakes, também bit a bit
  const d = Q.sizeNewBet({ p: c.p, odds: c.o, event_id: 'E', round: 'R', direction: '' }, [], Q.DEFAULT_CONFIG);
  same(d.ev, c.ev, 'ev'); same(d.kellyFull, c.kf, 'kelly'); same(d.stakePct, c.stake, 'stake');
  assert.deepEqual(d.adjustments, c.adj, `ajustes p=${c.p} o=${c.o}`);
}
for (const c of fx.settle) same(Q.settle(c.stake, c.odds, c.res), c.pnl, `liquidação ${c.res}`);
for (const c of fx.clv) {
  const r = Q.clv(c.o, c.closing, c.sel, c.method);
  same(r.clvOdds, c.clvOdds, 'CLV em odd');
  close(r.clvNoVig, c.clvNoVig, 1e-9, `CLV no-vig ${c.method}`);
  close(r.pClose, c.pClose, 1e-10, `p de fecho ${c.method}`);
}
for (const c of fx.counts) assert.deepEqual(Q.calibrationCounts(c.results), { binary: c.binary, void: c.void, half: c.half });
assert.deepEqual([...Q.QUALITY_FLAGS], fx.flags, 'lista de QualityFlag');
assert.deepEqual([...Q.FEED_CSV_COLUMNS], fx.csv_columns, 'colunas do CSV mesa-feed/1');
for (const v of [-0.01, 1, 1.5, NaN, Infinity, '0.02']) assert.throws(() => Q.validateMinEv(v), /EV mínimo/);
assert.equal(Q.binaryOutcome('win'), 1); assert.equal(Q.binaryOutcome('loss'), 0);
for (const r of ['void', 'half_win', 'half_loss']) assert.equal(Q.binaryOutcome(r), null);

// Datas: mesmas formas aceites que o UtcDatetime (JSON) e o formato persistido (CSV).
const micros = (text, strict) => { try { return Q.parseUtcMicros(text, 't', strict); } catch (e) { if (e instanceof Q.FeedError) return null; throw e; } };
for (const c of fx.iso) assert.equal(micros(c.text, false), c.us, `ISO ${JSON.stringify(c.text)}`);
for (const c of fx.strict) assert.equal(micros(c.text, true), c.us, `estrito ${JSON.stringify(c.text)}`);
n += fx.iso.length + fx.strict.length;

// mesa-feed/1: veredicto do FeedMarket/FeedMatch do Python para cada mutação.
const verdict = (fn) => { try { return { ok: true, v: fn() }; } catch (e) { if (e instanceof Q.FeedError) return { ok: false, why: e.message }; throw e; } };
for (const c of fx.feed_markets) {
  const r = verdict(() => Q.validateFeedMarket(c.obj));
  assert.equal(r.ok, c.py.ok, `mercado «${c.name}»: JS ${r.ok ? 'aceita' : 'recusa (' + r.why + ')'}, Python ${c.py.ok ? 'aceita' : 'recusa (' + c.py.why + ')'}`);
  if (r.ok) {
    assert.ok(Object.is(r.v.line, c.py.line), `linha normalizada «${c.name}»`);
    assert.deepEqual(r.v.flags, c.py.flags, `flags «${c.name}»`);
    assert.deepEqual(r.v.sharp.flags, c.py.sharp_flags, `flags sharp «${c.name}»`);
    assert.deepEqual(r.v.targets.map((t) => t.book), c.py.books, `casas «${c.name}»`);
    assert.deepEqual(r.v.p_used, c.py.p_used, `p_used «${c.name}»`);
  }
  n++;
}
for (const c of fx.feed_matches) {
  const r = verdict(() => Q.validateFeedMatch(c.obj));
  assert.equal(r.ok, c.py.ok, `jogo «${c.name}»: JS ${r.ok ? 'aceita' : 'recusa (' + r.why + ')'}, Python ${c.py.ok ? 'aceita' : 'recusa'}`);
  if (r.ok) assert.deepEqual([r.v.home, r.v.away, r.v.markets.length], [c.py.home, c.py.away, c.py.markets], `jogo «${c.name}»`);
  n++;
}
const NOW = Date.UTC(2026, 0, 7, 19, 5);
for (const c of fx.feed_files) {
  const r = Q.parseFeedJson(c.text, NOW);
  assert.equal(r.fatal !== null, c.py.fatal, `ficheiro JSON «${c.name}»: JS ${r.fatal ?? 'aceita'}`);
  if (!c.py.fatal) { assert.equal(r.counts.matches, c.py.matches, `jogos «${c.name}»`); assert.deepEqual(r.rejected, []); }
  else if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
  n++;
}
for (const c of fx.feed_csv) {
  const r = Q.parseFeedCsv(c.text, NOW);
  assert.equal(r.fatal !== null, c.py.fatal, `CSV «${c.name}»: JS ${r.fatal ?? 'aceita'} / recusas ${JSON.stringify(r.rejected)}`);
  if (c.py.fatal) {
    if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
  } else {
    assert.deepEqual(r.rejected.map((x) => x.where), c.py.rejected, `localizadores «${c.name}»: ${JSON.stringify(r.rejected)}`);
    const got = r.matches.map((m) => [m.match_id, m.home, m.markets.map((k) => [k.market, k.line, k.targets.map((t) => t.book)])]);
    assert.deepEqual(got, c.py.matches, `conteúdo «${c.name}»`);
  }
  n++;
}

// Modelo de golos: matriz de Dixon-Coles e mercados derivados (mesmas somas sequenciais).
assert.deepEqual([...Q.FEED_CSV_COLUMNS_V2], fx.csv_columns_v2, 'colunas do CSV mesa-feed/2');
for (const c of fx.dc) {
  const where = `λ=${c.lam} μ=${c.mu} ρ=${c.rho} G=${c.goals}`;
  if (c.error) { assert.throws(() => Q.scoreMatrix(c.lam, c.mu, c.rho, c.goals), (e) => e.code === 'model_invalid', where); n++; continue; }
  const sm = Q.scoreMatrix(c.lam, c.mu, c.rho, c.goals);
  sm.probabilities.flat().forEach((p, i) => close(p, c.matrix[i], 1e-15, `matriz ${where}`));
  close(sm.tailMass, c.tail, 1e-15, `cauda ${where}`);
  for (const [kind, line, probs] of c.markets) {
    Q.marketProbabilities(sm, kind, line).probabilities.forEach((p, i) => close(p, probs[i], 1e-14, `${kind} ${line} ${where}`));
  }
}
for (const c of fx.pool) {
  const got = Q.logPool(c.a, c.b, c.w);
  if (c.w === 0 || c.w === 1) { assert.deepEqual(got, c.p, `pool exato w=${c.w}`); n++; }
  else got.forEach((p, i) => close(p, c.p[i], 1e-15, `pool w=${c.w}`));
}
for (const c of fx.quarter) { assert.equal(Q.isQuarterLine(c.line), c.quarter, `quarto ${c.line}`); n++; }
assert.throws(() => Q.logPool([0.5, 0.5], [0.5, 0.5], 1.5), /peso/);
assert.throws(() => Q.logPool([0.5, 0.5], [0.2, 0.3, 0.5], 0.5), /tamanhos/);

// mesa-feed/2: veredicto do Python para mercados, jogos (com a reprodutibilidade do modelo),
// ficheiros JSON e CSV. Diferença deliberada: no JSON o JS recusa só o jogo com o modelo
// incoerente (como o CSV), onde o read_feed_json recusa o ficheiro inteiro ("item").
for (const c of fx.feed_markets_v2) {
  const r = verdict(() => Q.validateFeedMarket(c.obj));
  assert.equal(r.ok, c.py.ok, `mercado v2 «${c.name}»: JS ${r.ok ? 'aceita' : 'recusa (' + r.why + ')'}, Python ${c.py.ok ? 'aceita' : 'recusa (' + c.py.why + ')'}`);
  if (r.ok) { assert.deepEqual(r.v.flags, c.py.flags, `flags «${c.name}»`); assert.deepEqual(r.v.p_used, c.py.p_used, `p_used «${c.name}»`); }
  n++;
}
for (const c of fx.feed_matches_v2) {
  const r = verdict(() => Q.validateFeedMatch(c.obj));
  assert.equal(r.ok, c.py.ok, `jogo v2 «${c.name}»: JS ${r.ok ? 'aceita' : 'recusa (' + r.why + ')'}, Python ${c.py.ok ? 'aceita' : 'recusa (' + c.py.why + ')'}`);
  n++;
}
for (const c of fx.feed_files_v2) {
  const r = Q.parseFeedJson(c.text, NOW);
  if (c.item) {
    assert.ok(c.py.fatal, `«${c.name}» é fatal no Python`);
    assert.equal(r.fatal, null, `«${c.name}»: JS recusa só o jogo (${r.fatal})`);
    assert.equal(r.rejected.length, 1, `«${c.name}»: um jogo recusado ${JSON.stringify(r.rejected)}`);
    assert.equal(r.counts.matches, 5, `«${c.name}»: os outros jogos ficam`);
  } else {
    assert.equal(r.fatal !== null, c.py.fatal, `ficheiro v2 «${c.name}»: JS ${r.fatal ?? 'aceita'}`);
    if (!c.py.fatal) { assert.equal(r.counts.matches, c.py.matches, `jogos «${c.name}»`); assert.deepEqual(r.rejected, []); }
    else if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
    else assert.doesNotMatch(r.fatal, /^causalidade/, `formato «${c.name}»`);
  }
  n++;
}
for (const c of fx.feed_csv_v2) {
  const r = Q.parseFeedCsv(c.text, NOW);
  assert.equal(r.fatal !== null, c.py.fatal, `CSV v2 «${c.name}»: JS ${r.fatal ?? 'aceita'} / recusas ${JSON.stringify(r.rejected)}`);
  if (c.py.fatal) {
    if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
    else assert.doesNotMatch(r.fatal, /^causalidade/, `formato «${c.name}»`);
  } else {
    assert.deepEqual(r.rejected.map((x) => x.where), c.py.rejected, `localizadores «${c.name}»: ${JSON.stringify(r.rejected)}`);
    const got = r.matches.map((m) => [m.match_id, m.home, m.markets.map((k) => [k.market, k.line, k.targets.map((t) => t.book)])]);
    assert.deepEqual(got, c.py.matches, `conteúdo «${c.name}»`);
  }
  n++;
}

// mesa-feed/3: contexto, movimentos e synthetic. A causalidade (fatal no leitor do Python) tem de
// ser também fatal no JS; o resto recusa só o mercado/jogo.
assert.deepEqual([...Q.FEED_CSV_COLUMNS_V3], fx.csv_columns_v3, 'colunas do CSV mesa-feed/3');
const verdict3 = (fn) => { try { return { ok: true, v: fn() }; } catch (e) { if (e instanceof Q.FeedError) return { ok: false, fatal: e.fatal, why: e.message }; throw e; } };
for (const [cases, fn, what] of [[fx.feed_markets_v3, Q.validateFeedMarket, 'mercado v3'], [fx.feed_matches_v3, Q.validateFeedMatch, 'jogo v3']]) {
  for (const c of cases) {
    const r = verdict3(() => fn(c.obj));
    assert.equal(r.ok, c.py.ok, `${what} «${c.name}»: JS ${r.ok ? 'aceita' : 'recusa (' + r.why + ')'}, Python ${c.py.ok ? 'aceita' : 'recusa (' + c.py.why + ')'}`);
    if (!r.ok) assert.equal(r.fatal, Boolean(c.py.causality), `${what} «${c.name}»: causalidade fatal (${r.why})`);
    n++;
  }
}
for (const c of fx.feed_files_v3) {
  const r = Q.parseFeedJson(c.text, NOW);
  if (c.item) {
    assert.ok(c.py.fatal, `«${c.name}» é fatal no Python`);
    assert.equal(r.fatal, null, `«${c.name}»: JS recusa só o jogo (${r.fatal})`);
    assert.equal(r.rejected.length, 1, `«${c.name}»: um jogo recusado`);
  } else {
    assert.equal(r.fatal !== null, c.py.fatal, `ficheiro v3 «${c.name}»: JS ${r.fatal ?? 'aceita'} / ${JSON.stringify(r.rejected)}`);
    if (!c.py.fatal) {
      assert.equal(r.counts.matches, c.py.matches, `jogos «${c.name}»`); assert.deepEqual(r.rejected, []);
      assert.equal(r.meta.synthetic, c.py.synthetic, `synthetic «${c.name}»`);
    } else if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
    else assert.doesNotMatch(r.fatal, /^causalidade/, `formato «${c.name}»`);
  }
  n++;
}
for (const c of fx.feed_csv_v3) {
  const r = Q.parseFeedCsv(c.text, NOW);
  assert.equal(r.fatal !== null, c.py.fatal, `CSV v3 «${c.name}»: JS ${r.fatal ?? 'aceita'} / recusas ${JSON.stringify(r.rejected)}`);
  if (c.py.fatal) {
    if (c.py.kind === 'CausalityViolationError') assert.match(r.fatal, /^causalidade/, `causalidade «${c.name}»`);
    else assert.doesNotMatch(r.fatal, /^causalidade/, `formato «${c.name}»`);
  } else {
    assert.equal(r.meta.synthetic, c.py.synthetic, `synthetic «${c.name}»`);
    assert.deepEqual(r.rejected.map((x) => x.where), c.py.rejected, `localizadores «${c.name}»: ${JSON.stringify(r.rejected)}`);
    const got = r.matches.map((m) => [m.match_id, m.context !== null, m.markets.map((k) => [k.market, k.line, k.moves !== null])]);
    assert.deepEqual(got, c.py.matches, `conteúdo «${c.name}»`);
  }
  n++;
}

// Kelly E[log] sobre a distribuição de liquidação (risk_bankroll/quarter_kelly.py): bit a bit
// com distribuições explícitas; a partir de (λ, μ, ρ) com tolerância (grelhas iguais a ~1e-15).
const DIST_KEYS = ['win', 'halfWin', 'void', 'halfLoss', 'loss'];
for (const c of fx.kelly_dist) {
  same(Q.logGrowthSlope(c.dist, c.odds, 0), c.slope0, `G'(0) ${JSON.stringify(c.dist)}`);
  if (c.error) { assert.throws(() => Q.kellyDistribution(c.dist, c.odds), (e) => e.code === 'invalid_distribution', c.error); n++; continue; }
  same(Q.kellyDistribution(c.dist, c.odds), c.kelly, `f* ${JSON.stringify(c.dist)} o=${c.odds}`);
}
for (const c of fx.kelly_dist_sized) {
  const tilted = Q.tiltDistribution(c.dist, c.cand.p);
  for (const k of DIST_KEYS) same(tilted[k], c.tilted[k], `inclinação ${k}`);
  const d = Q.sizeNewBetDist(c.cand, c.dist, c.open, c.cfg);
  const where = JSON.stringify(c.cand);
  for (const k of ['ev', 'kellyFull', 'kellyFrac', 'corr', 'stakePct', 'usedEvent', 'usedRound']) same(d[k], c.out[k], `${k} (distribuição) ${where}`);
  assert.deepEqual(d.adjustments, c.out.adjustments, `ajustes (distribuição) ${where}`);
}
for (const c of fx.kelly_dist_model) {
  const where = `${c.market} ${c.line} #${c.idx} λ=${c.lam} μ=${c.mu}`;
  const model = { lambda_home: c.lam, lambda_away: c.mu, rho: c.rho, max_goals: c.goals };
  const dist = Q.selectionDistribution(model, { market: c.market, line: c.line }, c.idx);
  for (const k of DIST_KEYS) close(dist[k], c.dist[k], 1e-14, `distribuição ${k} ${where}`);
  const cand = { p: c.p, odds: c.odds, event_id: 'E', round: 'R', direction: '' };
  const d = Q.sizeNewBetDist(cand, dist, [], Q.DEFAULT_CONFIG);
  close(d.kellyFull, c.kellyFull, 1e-12, `f* ${where}`);
  close(d.stakePct, c.stakePct, 1e-12, `stake ${where}`);
  same(Q.sizeNewBet(cand, [], Q.DEFAULT_CONFIG).kellyFull, c.binary, `binário ${where}`);
}
// Sem meios resultados, o ótimo de E[log] é o Kelly binário com p sem push (só arredondamento).
for (const [p, o] of [[0.55, 2.0], [0.4, 3.1], [0.7, 1.6]]) {
  const kd = Q.kellyDistribution({ win: p * 0.9, halfWin: 0, void: 0.1, halfLoss: 0, loss: (1 - p) * 0.9 }, o);
  close(kd, Q.fullKelly(p, o), 1e-12, `binário com push p=${p} o=${o}`);
}
assert.throws(() => Q.tiltDistribution({ win: 0, halfWin: 0, void: 0.5, halfLoss: 0, loss: 0.5 }, 0.5), (e) => e.code === 'invalid_distribution');
assert.throws(() => Q.kellyDistribution({ win: 0.5, halfWin: 0.2, void: 0.2, halfLoss: 0, loss: 0.2 }, 2), (e) => e.code === 'invalid_distribution', 'soma ≠ 1');
// Modo do Kelly nas oportunidades: distribuição só nos quartos de jogos com modelo (v3).
const demo = Q.parseFeedJson(fx.feed_files_v3[0].text, NOW);
const ops = Q.feedOpportunities(demo, 0.02);
for (const o of ops) {
  const quarter = Q.isQuarterLine(o.market.line);
  assert.equal(o.kellyMode, quarter ? 'distribution' : 'binary', `modo ${o.market.market} ${o.market.line}`);
  assert.equal(o.distribution !== null, quarter);
  n++;
}
assert.ok(ops.some((o) => o.signalsFor.some((sg) => sg.kind === 'steam')) && ops.some((o) => o.signalsFor.some((sg) => sg.kind === 'rlm')), 'sinais steam e rlm na demo');
assert.ok(demo.meta.synthetic, 'demo sintética');

// Migração v1 → v2 do registo (só JS: o registo vive no browser).
const v1 = { v: 1, sel: 1, p_model: 0.3, p_source: 'sharp', p_fair: [0.5, 0.29, 0.21], flags: ['clock_skew', 'inventada'], created_at: '2026-01-02T10:00:00.000Z' };
assert.deepEqual(Q.migrateBet(v1), {
  v: 2, kickoff_utc: null, t_decision_utc: v1.created_at, t_execution_utc: v1.created_at, closing_ts_utc: null,
  p_model: null, p_market_fair: 0.29, p_used: 0.3, p_source: 'market_fair',
  quality_flags: ['clock_skew', 'model_missing'], migrated_from: 1,
});
const manual = Q.migrateBet({ ...v1, p_source: 'manual', flags: [] });
assert.equal(manual.p_model, 0.3); assert.equal(manual.p_source, 'model'); assert.deepEqual(manual.quality_flags, []);
assert.equal(Q.migrateBet({ ...v1, v: 2 }), null, 'v2 não migra');
assert.equal(Q.migrateBet({ v: 1, sel: 0 }).p_used, null, 'sem p_model não inventa');
n += 5;

// Entrega 3: múltiplas (risk_bankroll/multiples.py), bit a bit.
for (const c of fx.multiples) {
  const where = JSON.stringify(c.legs.map((l) => [l.match_id, l.book, l.teams]));
  assert.equal(Q.multipleProblem(c.legs), c.problem, `problema ${where}`);
  assert.deepEqual(Q.projectPositions(c.positions, 'E0', 'R1'), c.projected, `projeção ${where}`);
  same(Q.settleMultiple(c.settle.stake, c.legs.map((l) => l.odds), c.settle.results), c.settle.pnl, `liquidação ${where}`);
  n += 2;
  if (c.problem !== null) { assert.throws(() => Q.multipleOf(c.legs), (e) => e.code === 'invalid_multiple'); continue; }
  if (c.error) { assert.throws(() => Q.multipleOf(c.legs), (e) => e.code === 'invalid_multiple'); n++; continue; }
  const m = Q.multipleOf(c.legs);
  const d = Q.sizeMultiple(m, c.positions, c.cfg, c.mcfg);
  for (const [k, v] of [['p', m.p], ['odds', m.odds], ['ev', m.ev], ['kellyFull', m.kellyFull], ['kellyFrac', d.kellyFrac], ['corr', d.corr], ['stakePct', d.stakePct]]) same(v, c.out[k], `${k} ${where}`);
  assert.deepEqual(d.adjustments, c.out.adjustments, `ajustes ${where}`);
}

// Entrega 3: «Oportunidades do Dia» e múltiplas automáticas (presentation_alerts/opportunities.py).
// Bit a bit, exceto E[log] (log1p/fsum) e, nas linhas de quarto com modelo, a stake (grelha ~1e-15).
const eventKey = (m) => ({ event_id: m.match_id, round: m.match_id.split(':')[1] });
const OPP_EXACT = ['p_used', 'odds', 'p_implied', 'edge', 'min_odds', 'ref_odds', 'ref_ev'];
let books = 0, minOdds = 0;
for (const c of fx.opportunities) {
  const feed = Q.parseFeedJson(c.text, NOW);
  assert.equal(feed.fatal, null, feed.fatal);
  const recs = Q.recommend(feed, c.prefs, c.positions, eventKey);
  assert.equal(recs.length, c.recs.length, `n.º de cartões ${JSON.stringify(c.prefs.books)}`);
  recs.forEach((r, i) => {
    const e = c.recs[i];
    const where = `${e.match_id} ${e.market} ${e.line} #${e.outcome_index}`;
    for (const k of ['match_id', 'market', 'line', 'outcome_index', 'outcome', 'selection', 'market_label', 'mode', 'book', 'kelly_mode', 'confidence', 'ref_book', 'event_id', 'round']) assert.equal(r[k], e[k], `${k} ${where}`);
    assert.deepEqual(r.reasons, e.reasons, `motivos ${where}`);
    assert.deepEqual(r.adjustments, e.adjustments, `ajustes ${where}`);
    for (const k of OPP_EXACT) same(r[k], e[k], `${k} ${where}`);
    const tol = r.kelly_mode === 'distribution' ? 1e-12 : 0;
    if (tol) { close(r.stake_pct, e.stake_pct, tol, `stake ${where}`); if (e.ev === null) assert.equal(r.ev, null); else same(r.ev, e.ev, `ev ${where}`); }
    else { same(r.stake_pct, e.stake_pct, `stake ${where}`); same(r.ev, e.ev, `ev ${where}`); }
    close(r.growth, e.growth, 1e-15, `E[log] ${where}`);
    if (r.mode === 'book') books++; else minOdds++;
  });
  const mults = Q.autoMultiples(feed, c.prefs, c.positions, eventKey);
  assert.equal(mults.length, c.multiples.length, 'n.º de múltiplas');
  mults.forEach((s, i) => {
    const e = c.multiples[i], m = s.decision.multiple;
    const where = `${e.book} ${e.legs.join('+')}`;
    assert.equal(m.book, e.book); assert.deepEqual(m.legs.map((l) => l.match_id), e.legs, `pernas ${where}`);
    assert.deepEqual(s.selections, e.selections, `seleções ${where}`);
    for (const [k, v] of [['p', m.p], ['odds', m.odds], ['ev', m.ev], ['kellyFull', m.kellyFull], ['kellyFrac', s.decision.kellyFrac], ['corr', s.decision.corr], ['stakePct', s.decision.stakePct]]) same(v, e[k], `${k} ${where}`);
    assert.deepEqual(s.decision.adjustments, e.adjustments, `ajustes ${where}`);
    close(s.growth, e.growth, 1e-15, `E[log] ${where}`);
  });
}
assert.ok(books > 500 && minOdds > 50, `cobertura: ${books} com casa, ${minOdds} odd mínima`);
assert.equal(Q.selectionLabel({ home: 'Porto', away: 'Braga' }, { market: 'AH', line: -0.25 }, 0), 'Porto −0,25 (AH)');
assert.equal(Q.selectionLabel({ home: 'Porto', away: 'Braga' }, { market: 'AH', line: -0.25 }, 1), 'Braga +0,25 (AH)');
assert.equal(Q.selectionLabel({ home: 'Benfica', away: 'Braga' }, { market: '1X2', line: null }, 0), 'Benfica vence');
assert.equal(Q.selectionLabel({ home: 'Benfica', away: 'Braga' }, { market: 'OU', line: 2.5 }, 0), 'Mais de 2,5 golos');
assert.throws(() => Q.sizeMultiple(Q.multipleOf([
  { match_id: 'a', event_id: 'a', round: 'R', teams: ['A', 'B'], book: 'x', line: null, p: 0.6, odds: 2 },
  { match_id: 'b', event_id: 'b', round: 'R', teams: ['C', 'D'], book: 'x', line: null, p: 0.6, odds: 2 },
]), [], Q.DEFAULT_CONFIG, { alpha: 0.1, max_stake_pct: 0.05 }), /teto da múltipla/);
n += 5;

// Dimensionamento sequencial com apostas abertas (casos à mão).
const cfg = Q.DEFAULT_CONFIG;
const open = [{ event_id: 'E1', round: 'R', direction: 'OVER', stake_pct: 0.02 }];
let d = Q.sizeNewBet({ p: 0.6, odds: 3.0, event_id: 'E1', round: 'R', direction: '' }, open, cfg);
close(d.corr, 1 / 1.5, 1e-15, 'corr evento');
close(d.stakePct, 0.01, 1e-15, 'espaço restante no evento');
assert.deepEqual(d.adjustments, ['correlation_reduced', 'capped_bet', 'capped_event']);
d = Q.sizeNewBet({ p: 0.52, odds: 2.0, event_id: 'E2', round: 'R', direction: 'OVER' }, open, cfg);
close(d.corr, 1 / 1.2, 1e-15, 'corr direção');
close(d.stakePct, 0.25 * 0.04 / 1.2, 1e-15, 'stake direção');
d = Q.sizeNewBet({ p: 0.4, odds: 2.0, event_id: 'E3', round: 'R', direction: '' }, open, cfg);
assert.equal(d.stakePct, 0); assert.deepEqual(d.adjustments, ['no_edge']);
const full = Array.from({ length: 5 }, (_, i) => ({ event_id: `X${i}`, round: 'R', direction: '', stake_pct: 0.02 }));
d = Q.sizeNewBet({ p: 0.6, odds: 3.0, event_id: 'E9', round: 'R', direction: '' }, full, cfg);
assert.equal(d.stakePct, 0); assert.ok(d.adjustments.includes('capped_round'));

// Liquidação e CLV.
close(Q.settle(10, 2.5, 'win'), 15, 0, 'win'); close(Q.settle(10, 2.5, 'half_win'), 7.5, 0, 'half_win');
close(Q.settle(10, 2.5, 'half_loss'), -5, 0, 'half_loss'); close(Q.settle(10, 2.5, 'void'), 0, 0, 'void');
const c = Q.clv(2.2, [2.0, 1.85], 0);
close(c.clvOdds, 0.1, 1e-12, 'clv odd'); close(c.clvNoVig, 2.2 * c.pClose - 1, 1e-15, 'clv no-vig');

// Métricas.
close(Q.brier([0.5, 0.8], [1, 0]), (0.25 + 0.64) / 2, 1e-15, 'brier');
close(Q.logLoss([0.5], [1]), Math.log(2), 1e-15, 'logloss');
close(Q.ece([0.1, 0.1, 0.9, 0.9], [0, 0, 1, 1]), 0.1, 1e-12, 'ece');
const bb = Q.blockBootstrapMean([[0.01, 0.03], [-0.02], [0.05, 0.0, 0.01]]);
close(bb.mean, 0.08 / 6, 1e-15, 'média bootstrap'); assert.ok(bb.lo <= bb.mean && bb.mean <= bb.hi);
assert.deepEqual(Q.blockBootstrapMean([[0.01, 0.03], [-0.02], [0.05, 0.0, 0.01]]), bb, 'bootstrap determinístico');

// Validação fail-closed.
for (const bad of [[], [2], [1, 2], [0.5, 3], [NaN, 2], [Infinity, 2], ['2', '3']]) assert.throws(() => Q.devig(bad), /odds/);
assert.throws(() => Q.fullKelly(1, 2), /probabilidade/); assert.throws(() => Q.fullKelly(0.5, 1), /odds/);
assert.throws(() => Q.validateConfig({ ...cfg, max_stake_pct: 2 }), /teto/);
assert.throws(() => Q.validateConfig({ ...cfg, alpha: 0 }), /α/);
console.log(`OK: ${n} verificações + casos fail-closed`);
