/* evquant — núcleo quantitativo para o browser.
 * Porta de evquant/src/evquant/modeling_calibration/devig.py e risk_bankroll/kelly.py.
 * Funções puras: sem relógio, sem rede, sem estado global. Validado contra o Python
 * por app/quant.test.mjs (fixtures geradas pelo núcleo Python).
 * Diferença deliberada: o solver é bisseção (f é estritamente monótona com raiz única no
 * intervalo, logo converge sempre); a verificação de convergência/resíduo e o fallback
 * multiplicativo são os mesmos do Python. */
(function (root) {
  'use strict';

  const SUM_TOLERANCE = 1e-9;
  const FLAG = Object.freeze({
    NON_POSITIVE_MARGIN: 'non_positive_margin',
    SOLVER_FAILED: 'devig_solver_failed',
    FALLBACK: 'devig_fallback_multiplicative',
  });

  class QuantError extends Error {
    constructor(code, message) { super(message); this.name = 'QuantError'; this.code = code; }
  }

  const sum = (a) => { let s = 0; for (const x of a) s += x; return s; };

  function validateOdds(odds, minSize = 2) {
    if (!Array.isArray(odds)) throw new QuantError('invalid_odds', 'odds: esperado um vetor');
    const o = odds.map((x) => (typeof x === 'number' ? x : Number.NaN));
    if (o.length < minSize) throw new QuantError('invalid_odds', `odds: esperado >= ${minSize} valores`);
    for (const x of o) {
      if (!Number.isFinite(x)) throw new QuantError('invalid_odds', 'odds contêm valor não numérico, NaN ou Inf');
      if (x <= 1) throw new QuantError('invalid_odds', 'odds decimais têm de ser > 1.0');
    }
    return o;
  }

  function validateProb(p) {
    if (typeof p !== 'number' || !Number.isFinite(p) || p <= 0 || p >= 1) {
      throw new QuantError('invalid_probability', 'probabilidade fora de (0, 1)');
    }
    return p;
  }

  /* Raiz de f estritamente decrescente com f(lo) > 0 > f(hi). Devolve null se o
   * intervalo não for válido (o chamador aplica o fallback). */
  function bisect(f, lo, hi) {
    let flo = f(lo);
    const fhi = f(hi);
    if (!(flo > 0 && fhi < 0)) return null;
    let it = 0;
    for (; it < 400; it++) {
      const mid = lo + (hi - lo) / 2;
      if (mid <= lo || mid >= hi) break;
      const fm = f(mid);
      if (fm === 0) { lo = mid; hi = mid; break; }
      if (fm > 0) { lo = mid; flo = fm; } else { hi = mid; }
    }
    const root = lo + (hi - lo) / 2;
    return Number.isFinite(root) ? { root, iterations: it } : null;
  }

  function finalize(raw, checkResidual = true) {
    const total = sum(raw);
    if (!Number.isFinite(total) || total <= 0) return null;
    if (checkResidual && Math.abs(total - 1) > SUM_TOLERANCE) return null;
    const p = raw.map((x) => x / total);
    for (const x of p) if (!(Number.isFinite(x) && x > 0 && x < 1)) return null;
    return p;
  }

  function result(p, requested, used, parameter, booksum, iterations, flags) {
    return Object.freeze({
      probabilities: Object.freeze(p),
      requestedMethod: requested,
      methodUsed: used,
      parameter,
      booksum,
      overround: booksum - 1,
      iterations,
      flags: Object.freeze([...new Set(flags)].sort()),
      usedFallback: used !== requested,
    });
  }

  function multiplicative(o, requested, flags) {
    const pi = o.map((x) => 1 / x);
    const booksum = sum(pi);
    const p = finalize(pi, false);
    if (!p) throw new QuantError('devig_degenerate', 'de-vigging degenerado (alguma p fora de (0, 1))');
    const out = [...flags];
    if (booksum <= 1) out.push(FLAG.NON_POSITIVE_MARGIN);
    if (requested !== 'multiplicative') out.push(FLAG.FALLBACK);
    return result(p, requested, 'multiplicative', null, booksum, 0, out);
  }

  const shinRaw = (z, a) => a.map((ai) => (2 * ai) / (z + Math.sqrt(z * z + 4 * (1 - z) * ai)));

  function shin(o) {
    const pi = o.map((x) => 1 / x);
    const booksum = sum(pi);
    if (booksum <= 1) return multiplicative(o, 'shin', []);
    const a = pi.map((x) => (x * x) / booksum);
    const excess = (z) => sum(shinRaw(z, a)) - 1;
    if (excess(0) <= 0) return multiplicative(o, 'shin', [FLAG.NON_POSITIVE_MARGIN]);
    const r = bisect(excess, 0, 1);
    if (!r || !(r.root >= 0 && r.root < 1)) return multiplicative(o, 'shin', [FLAG.SOLVER_FAILED]);
    const p = finalize(shinRaw(r.root, a));
    if (!p) return multiplicative(o, 'shin', [FLAG.SOLVER_FAILED]);
    return result(p, 'shin', 'shin', r.root, booksum, r.iterations, []);
  }

  function power(o) {
    const logPi = o.map((x) => -Math.log1p(x - 1));
    const booksum = sum(o.map((x) => 1 / x));
    const base = booksum <= 1 ? [FLAG.NON_POSITIVE_MARGIN] : [];
    const excess = (k) => sum(logPi.map((l) => Math.exp(k * l))) - 1;
    const lnN = Math.log(o.length);
    const neg = logPi.map((l) => -l);
    const kLo = (0.5 * lnN) / Math.max(...neg);
    const kHi = (2 * lnN) / Math.min(...neg);
    const r = bisect(excess, kLo, kHi);
    if (!r || !(r.root > 0 && Number.isFinite(r.root))) return multiplicative(o, 'power', [...base, FLAG.SOLVER_FAILED]);
    const p = finalize(logPi.map((l) => Math.exp(r.root * l)));
    if (!p) return multiplicative(o, 'power', [...base, FLAG.SOLVER_FAILED]);
    return result(p, 'power', 'power', r.root, booksum, r.iterations, base);
  }

  /* Por omissão: Power para 2 resultados, Shin para 3 ou mais (ex.: 1X2). */
  function devig(odds, method) {
    const o = validateOdds(odds);
    const m = method || (o.length === 2 ? 'power' : 'shin');
    if (m === 'shin') return shin(o);
    if (m === 'power') return power(o);
    if (m === 'multiplicative') return multiplicative(o, 'multiplicative', []);
    throw new QuantError('invalid_method', `método desconhecido: ${m}`);
  }

  /* ---------------------------------------------------------------- Kelly */

  const DEFAULT_CONFIG = Object.freeze({
    alpha: 0.25, max_stake_pct: 0.02, max_event_pct: 0.03, max_round_pct: 0.10,
    rho_event: 0.50, rho_round: 0.05, rho_direction: 0.20,
  });

  function validateConfig(c) {
    for (const k of Object.keys(DEFAULT_CONFIG)) {
      if (typeof c[k] !== 'number' || !Number.isFinite(c[k])) throw new QuantError('invalid_config', `${k} tem de ser um número finito`);
    }
    if (!(c.alpha > 0 && c.alpha <= 1)) throw new QuantError('invalid_config', 'α tem de estar em (0, 1]');
    if (!(c.max_stake_pct > 0 && c.max_stake_pct <= c.max_event_pct && c.max_event_pct <= c.max_round_pct && c.max_round_pct <= 1)) {
      throw new QuantError('invalid_config', 'exige-se 0 < teto aposta ≤ teto evento ≤ teto jornada ≤ 100 %');
    }
    for (const k of ['rho_event', 'rho_round', 'rho_direction']) {
      if (!(c[k] >= 0 && c[k] <= 1)) throw new QuantError('invalid_config', `${k} tem de estar em [0, 1]`);
    }
    return c;
  }

  const expectedValue = (p, o) => validateProb(p) * validateOdds([o], 1)[0] - 1;

  function fullKelly(p, o) {
    validateProb(p);
    const [odd] = validateOdds([o], 1);
    const b = odd - 1;
    return Math.max(p - (1 - p) / b, 0);
  }

  const correlationFactor = (n, rho) => 1 / (1 + Math.max(n - 1, 0) * rho);

  /* Dimensionamento sequencial de UMA aposta nova face às apostas já abertas (cujas stakes
   * ficam fixas): mesmo pipeline do size_stakes do Python — α·f*, fator de correlação
   * min_s 1/(1+(n_s−1)ρ_s) com n_s a contar as abertas do mesmo grupo + esta, teto por
   * aposta — mas os tetos de evento/jornada limitam ao espaço que sobra em vez de
   * reescalar apostas já feitas. */
  function sizeNewBet(cand, open, cfg) {
    validateConfig(cfg);
    const ev = expectedValue(cand.p, cand.odds);
    const kf = fullKelly(cand.p, cand.odds);
    const frac = cfg.alpha * kf;
    const sameEvent = open.filter((b) => b.event_id === cand.event_id);
    const sameRound = open.filter((b) => b.round === cand.round);
    const sameDir = cand.direction ? open.filter((b) => b.direction === cand.direction) : [];
    const usedEvent = sum(sameEvent.map((b) => b.stake_pct));
    const usedRound = sum(sameRound.map((b) => b.stake_pct));
    const adj = [];
    if (frac <= 0) {
      return { ev, kellyFull: kf, kellyFrac: 0, corr: 1, stakePct: 0, adjustments: ['no_edge'], usedEvent, usedRound };
    }
    let corr = Math.min(
      correlationFactor(sameEvent.length + 1, cfg.rho_event),
      correlationFactor(sameRound.length + 1, cfg.rho_round),
      cand.direction ? correlationFactor(sameDir.length + 1, cfg.rho_direction) : 1,
    );
    if (corr < 1) adj.push('correlation_reduced');
    let s = frac * corr;
    if (s > cfg.max_stake_pct) { s = cfg.max_stake_pct; adj.push('capped_bet'); }
    const roomEvent = Math.max(0, cfg.max_event_pct - usedEvent);
    if (s > roomEvent) { s = roomEvent; adj.push('capped_event'); }
    const roomRound = Math.max(0, cfg.max_round_pct - usedRound);
    if (s > roomRound) { s = roomRound; adj.push('capped_round'); }
    return { ev, kellyFull: kf, kellyFrac: frac, corr, stakePct: s, adjustments: adj, usedEvent, usedRound };
  }

  /* ------------------------------------------------- liquidação, CLV, métricas */

  const RESULTS = ['win', 'loss', 'void', 'half_win', 'half_loss'];

  function settle(stake, odds, res) {
    switch (res) {
      case 'win': return stake * (odds - 1);
      case 'loss': return -stake;
      case 'void': return 0;
      case 'half_win': return (stake * (odds - 1)) / 2;
      case 'half_loss': return -stake / 2;
      default: throw new QuantError('invalid_result', `resultado desconhecido: ${res}`);
    }
  }

  /* CLV em odd (contra a odd sharp de fecho da seleção, com margem) e no-vig
   * (EV medido com a probabilidade justa de fecho: o_exec · p_close − 1). */
  function clv(oddsExec, closeOdds, sel, method) {
    const d = devig(closeOdds, method);
    const pClose = d.probabilities[sel];
    return { clvOdds: oddsExec / closeOdds[sel] - 1, clvNoVig: oddsExec * pClose - 1, pClose, devig: d };
  }

  function brier(ps, ys) { return ps.length ? sum(ps.map((p, i) => (p - ys[i]) ** 2)) / ps.length : null; }

  function logLoss(ps, ys) {
    if (!ps.length) return null;
    const e = 1e-15;
    return -sum(ps.map((p, i) => { const q = Math.min(Math.max(p, e), 1 - e); return ys[i] ? Math.log(q) : Math.log(1 - q); })) / ps.length;
  }

  function ece(ps, ys, nBins = 5) {
    if (!ps.length) return null;
    const bins = Array.from({ length: nBins }, () => ({ n: 0, p: 0, y: 0 }));
    ps.forEach((p, i) => { const b = bins[Math.min(nBins - 1, Math.floor(p * nBins))]; b.n++; b.p += p; b.y += ys[i]; });
    return sum(bins.filter((b) => b.n).map((b) => (b.n / ps.length) * Math.abs(b.p / b.n - b.y / b.n)));
  }

  /* Gerador determinístico (mulberry32) para o bootstrap. */
  function rng(seed) {
    let a = seed >>> 0;
    return () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }

  /* IC 95 % da média por block bootstrap: blocos = grupos (ex.: semanas). */
  function blockBootstrapMean(groups, reps = 2000, seed = 20261210) {
    const g = groups.filter((x) => x.length);
    const all = g.flat();
    if (!all.length) return null;
    const mean = sum(all) / all.length;
    if (g.length < 2) return { mean, lo: null, hi: null, blocks: g.length };
    const r = rng(seed);
    const means = [];
    for (let i = 0; i < reps; i++) {
      let s = 0, n = 0;
      for (let j = 0; j < g.length; j++) { const blk = g[Math.floor(r() * g.length)]; s += sum(blk); n += blk.length; }
      means.push(s / n);
    }
    means.sort((x, y) => x - y);
    return { mean, lo: means[Math.floor(0.025 * reps)], hi: means[Math.ceil(0.975 * reps) - 1], blocks: g.length };
  }

  const api = {
    FLAG, DEFAULT_CONFIG, RESULTS, QuantError, devig, validateOdds, validateConfig,
    expectedValue, fullKelly, correlationFactor, sizeNewBet, settle, clv,
    brier, logLoss, ece, blockBootstrapMean, rng,
  };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.Quant = Object.freeze(api);
})(typeof globalThis !== 'undefined' ? globalThis : this);
