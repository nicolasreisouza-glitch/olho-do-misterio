/* evquant — núcleo quantitativo para o browser.
 * Porta de evquant/src/evquant/modeling_calibration/devig.py, risk_bankroll/{kelly,sequential,
 * quarter_kelly,settlement,clv}.py, da matriz de placares e dos mercados derivados de
 * modeling_calibration/dixon_coles.py, do pool logarítmico (core_contracts/numeric.py) e da
 * validação dos contratos mesa-feed/1, /2 e /3 (core_contracts/schemas.py e
 * presentation_alerts/feed.py).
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
    return applyRiskLimits(ev, kf, cand, open, cfg);
  }

  /* Passos 2–6 do pipeline (risk_bankroll/sequential.py::apply_risk_limits): partilhados pelo
   * Kelly binário e pelo Kelly sobre a distribuição de liquidação (linhas de quarto). */
  function applyRiskLimits(ev, kf, cand, open, cfg) {
    validateConfig(cfg);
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

  /* ------------------------------------------------- Kelly sobre a distribuição (quartos) */

  /* Porta de risk_bankroll/quarter_kelly.py. Uma seleção liquida em cinco resultados com
   * retorno por unidade (b = o − 1): ganha +b, meio ganho +b/2, anulada 0, meia perdida −1/2,
   * perdida −1. f* maximiza G(f) = Σ π·log(1 + f·r): raiz de G'(f) = Σ π·r/(1 + f·r) por
   * bisseção com BISECTION_STEPS passos fixos em [0, 1], só com + − × ÷ pela mesma ordem do
   * Python (igual bit a bit; devolve o extremo esquerdo, o lado conservador). */
  const BISECTION_STEPS = 100;
  const DISTRIBUTION_SUM_TOLERANCE = 1e-9;
  const SETTLEMENT_KEYS = Object.freeze(['win', 'halfWin', 'void', 'halfLoss', 'loss']);

  function settlementDistribution(d) {
    if (!d || typeof d !== 'object') throw new QuantError('invalid_distribution', 'distribuição de liquidação: esperado um objeto');
    const values = SETTLEMENT_KEYS.map((k) => d[k]);
    for (const v of values) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) throw new QuantError('invalid_distribution', `probabilidade de liquidação inválida: ${v}`);
    }
    const total = fsum(values);
    if (Math.abs(total - 1) > DISTRIBUTION_SUM_TOLERANCE) throw new QuantError('invalid_distribution', `distribuição de liquidação soma ${total}, não 1`);
    return Object.freeze({ win: values[0], halfWin: values[1], void: values[2], halfLoss: values[3], loss: values[4] });
  }

  /* Inclina a distribuição do modelo para que W/(W + L) = p (a probabilidade usada no EV):
   * o lado ganhador é multiplicado por c = p·L/((1 − p)·W) e tudo é renormalizado. */
  function tiltDistribution(dist, p) {
    validateProb(p);
    const d = settlementDistribution(dist);
    const winShare = d.win + d.halfWin / 2;
    const lossShare = d.loss + d.halfLoss / 2;
    if (winShare <= 0 || lossShare <= 0) throw new QuantError('invalid_distribution', 'distribuição sem lado ganhador ou perdedor: não inclinável');
    const c = p * lossShare / ((1 - p) * winShare);
    const win = c * d.win;
    const halfWin = c * d.halfWin;
    const z = win + halfWin + d.void + d.halfLoss + d.loss;
    return settlementDistribution({ win: win / z, halfWin: halfWin / z, void: d.void / z, halfLoss: d.halfLoss / z, loss: d.loss / z });
  }

  const settlementReturns = (odds) => { const b = odds - 1; return [b, b / 2, 0, -0.5, -1]; };

  /* G'(f): soma sequencial que salta os resultados com π = 0. */
  function logGrowthSlope(dist, odds, f) {
    const r = settlementReturns(odds);
    const pi = [dist.win, dist.halfWin, dist.void, dist.halfLoss, dist.loss];
    let total = 0;
    for (let k = 0; k < 5; k++) if (pi[k] > 0) total += pi[k] * r[k] / (1 + f * r[k]);
    return total;
  }

  /* G(f) = Σ π·log(1 + f·r) (só para mostrar o crescimento; fora da paridade bit a bit). */
  function logGrowth(dist, odds, f) {
    const d = settlementDistribution(dist);
    const r = settlementReturns(validateOdds([odds], 1)[0]);
    const pi = [d.win, d.halfWin, d.void, d.halfLoss, d.loss];
    const terms = [];
    for (let k = 0; k < 5; k++) if (pi[k] > 0) terms.push(pi[k] * Math.log1p(f * r[k]));
    return fsum(terms);
  }

  function kellyDistribution(dist, odds) {
    const d = settlementDistribution(dist);
    const [o] = validateOdds([odds], 1);
    if (logGrowthSlope(d, o, 0) <= 0) return 0;
    if (d.loss <= 0 && d.halfLoss <= 0) throw new QuantError('invalid_distribution', 'sem resultados perdedores e EV > 0: Kelly ilimitado');
    if (d.loss <= 0 && logGrowthSlope(d, o, 1) >= 0) return 1;
    let lo = 0, hi = 1;
    for (let i = 0; i < BISECTION_STEPS; i++) {
      const mid = (lo + hi) / 2;
      if (logGrowthSlope(d, o, mid) > 0) lo = mid; else hi = mid;
    }
    return lo;
  }

  /* Como sizeNewBet, mas f* maximiza E[log] sobre a distribuição do modelo inclinada para
   * cand.p (risk_bankroll/quarter_kelly.py::size_new_bet_distribution). O EV continua p·o − 1. */
  function sizeNewBetDist(cand, dist, open, cfg) {
    validateConfig(cfg);
    const ev = expectedValue(cand.p, cand.odds);
    const kf = kellyDistribution(tiltDistribution(dist, cand.p), cand.odds);
    return applyRiskLimits(ev, kf, cand, open, cfg);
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


  /* ------------------------------------------------- EV mínimo e odd mínima */

  function validateMinEv(minEv) {
    if (typeof minEv !== 'number' || !Number.isFinite(minEv) || minEv < 0 || minEv >= 1) {
      throw new QuantError('invalid_config', 'O EV mínimo tem de estar entre 0 e 100 %.');
    }
    return minEv;
  }

  /* EV de uma odd o: p·o − 1 >= EV mín. ⇔ o >= (1 + EV mín.)/p (risk_bankroll/sequential.py). */
  const minValueOdds = (p, minEv) => (1 + validateMinEv(minEv)) / validateProb(p);

  /* Stake a colocar: 0 se o EV ficar abaixo do mínimo. */
  const finalStake = (res, minEv) => (res.ev < validateMinEv(minEv) ? 0 : res.stakePct);

  /* ------------------------------------------------- calibração */

  /* 1/0 só para resultados binários: anuladas e meios resultados ficam fora de Brier/ECE. */
  const binaryOutcome = (res) => (res === 'win' ? 1 : res === 'loss' ? 0 : null);

  function calibrationCounts(results) {
    const out = { binary: 0, void: 0, half: 0 };
    for (const r of results) {
      if (r === 'win' || r === 'loss') out.binary++;
      else if (r === 'void') out.void++;
      else if (r === 'half_win' || r === 'half_loss') out.half++;
    }
    return out;
  }

  /* ------------------------------------------------- registo: esquema v2 */

  const QUALITY_FLAGS = Object.freeze([
    'non_positive_margin', 'devig_solver_failed', 'devig_fallback_multiplicative', 'clock_skew',
    'backfill_proxy_ts', 'future_excluded', 'stale', 'missing', 'after_kickoff', 'model_missing',
    'source_unavailable', 'circuit_open', 'rate_limited', 'quota_exhausted', 'provider_stale',
    'model_not_converged', 'model_fallback_previous', 'model_fallback_prior', 'insufficient_history',
    'xg_missing', 'xgot_missing', 'score_tail_truncated', 'blend_market_only', 'oos_insufficient',
    'kelly_binary_approx', 'rho_clamped', 'lineup_unconfirmed', 'player_data_missing',
    'context_window_incomplete', 'travel_unknown', 'moves_insufficient_data',
  ]);
  const sortedFlags = (...groups) => [...new Set(groups.flat().filter((f) => QUALITY_FLAGS.includes(f)))].sort();

  /* v1 → v2: separa p_model (modelo/probabilidade própria), p_market_fair (justa da referência)
   * e p_used (a que entrou no EV), e acrescenta os instantes. Devolve só os campos a alterar,
   * ou null se o documento já for v2. Nada é inventado: o v1 não guardava a hora do jogo nem a
   * do fecho (ficam null); decisão e execução eram o próprio registo (created_at). */
  function migrateBet(d) {
    if (!d || d.v === 2) return null;
    const manual = d.p_source === 'manual';
    const fair = Array.isArray(d.p_fair) ? d.p_fair[d.sel] : undefined;
    const used = typeof d.p_model === 'number' && Number.isFinite(d.p_model) ? d.p_model : null;
    return {
      v: 2,
      kickoff_utc: null,
      t_decision_utc: d.created_at ?? null,
      t_execution_utc: d.created_at ?? null,
      closing_ts_utc: null,
      p_model: manual ? used : null,
      p_market_fair: typeof fair === 'number' && Number.isFinite(fair) ? fair : null,
      p_used: used,
      p_source: manual ? 'model' : 'market_fair',
      quality_flags: sortedFlags(Array.isArray(d.flags) ? d.flags : [], manual ? [] : ['model_missing']),
      migrated_from: 1,
    };
  }

  /* ------------------------------------------------- modelo de golos (Dixon-Coles) */

  const MAX_GRID_GOALS = 30;
  const MATRIX_SUM_TOLERANCE = 1e-12;
  const BLEND_POOL_TOLERANCE = 1e-12;
  const MODEL_REPRODUCTION_TOLERANCE = 1e-9;

  function checkRate(v, name) {
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0) throw new QuantError('model_invalid', `${name} tem de ser finito e > 0`);
    return v;
  }

  /* Pois(k; rate), k = 0..maxGoals, pela recorrência p_k = p_{k−1}·rate/k (como no Python). */
  function poissonPmf(rate, maxGoals) {
    const lam = checkRate(rate, 'rate');
    const out = [Math.exp(-lam)];
    for (let k = 1; k <= maxGoals; k++) out.push(out[k - 1] * lam / k);
    return out;
  }

  /* Matriz de Dixon-Coles P(casa = i, fora = j), i, j = 0..maxGoals, com a correção τ nas quatro
   * células de poucos golos e normalizada pela soma sequencial (mesma ordem de operações do
   * Python). O feed traz sempre maxGoals (a grelha adaptativa só existe no ajuste em Python). */
  function scoreMatrix(lambdaHome, lambdaAway, rho, maxGoals) {
    const lam = checkRate(lambdaHome, 'lambda_home');
    const mu = checkRate(lambdaAway, 'lambda_away');
    if (typeof rho !== 'number' || !Number.isFinite(rho)) throw new QuantError('model_invalid', 'rho tem de ser real finito');
    if (!Number.isInteger(maxGoals) || maxGoals < 1 || maxGoals > MAX_GRID_GOALS) throw new QuantError('model_invalid', `max_goals tem de ser inteiro em [1, ${MAX_GRID_GOALS}]`);
    const taus = [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho];
    if (Math.min(...taus) <= 0) throw new QuantError('model_invalid', `τ <= 0 com λ=${lam}, μ=${mu}, ρ=${rho}: matriz inválida`);
    const px = poissonPmf(lam, maxGoals), py = poissonPmf(mu, maxGoals);
    const rows = px.map((x) => py.map((y) => x * y));
    rows[0][0] *= taus[0]; rows[0][1] *= taus[1]; rows[1][0] *= taus[2]; rows[1][1] *= taus[3];
    let total = 0;
    for (const row of rows) for (const v of row) total += v;
    const matrix = rows.map((row) => row.map((v) => v / total));
    const check = fsum(matrix.flat());
    if (!(Math.abs(check - 1) <= MATRIX_SUM_TOLERANCE) || matrix.some((row) => row.some((v) => !(v >= 0)))) {
      throw new QuantError('model_invalid', `matriz de placares mal formada (soma ${check})`);
    }
    return Object.freeze({ probabilities: matrix, lambdaHome: lam, lambdaAway: mu, rho, maxGoals, tailMass: 1 - total });
  }

  /* Totais T[k] (k = 0..2G) e diferenças D[m + G] (m = −G..G), somas por i crescente. */
  function distributions(matrix) {
    const g = matrix.length - 1;
    const totals = new Array(2 * g + 1).fill(0), diffs = new Array(2 * g + 1).fill(0);
    for (let i = 0; i <= g; i++) for (let j = 0; j <= g; j++) { totals[i + j] += matrix[i][j]; diffs[i - j + g] += matrix[i][j]; }
    return { totals, diffs };
  }

  function lineLegs(line) {
    const q = Math.round(line * 4);
    if (Math.abs(line * 4 - q) > 1e-9) throw new QuantError('invalid_line', `linha ${line} não é múltiplo de 0,25`);
    return q % 2 === 0 ? [q / 4] : [(q - 1) / 4, (q + 1) / 4];
  }

  /* Linha x.25/x.75 (dividida em duas meias apostas): o Kelly binário é só aproximado. */
  function isQuarterLine(line) {
    if (line === null || line === undefined) return false;
    const q = Math.round(line * 4);
    return Math.abs(line * 4 - q) <= 1e-9 && q % 2 !== 0;
  }

  const signOf = (v) => (v > 0 ? 1 : v < 0 ? -1 : 0);
  /* Seleção 0 de um mercado de duas vias (over: margem = valor − perna; AH casa: valor + perna). */
  function twoWay(support, masses, legs, over) {
    let win = 0, halfWin = 0, voidP = 0, halfLoss = 0, loss = 0;
    support.forEach((value, idx) => {
      const mass = masses[idx];
      const s = legs.map((leg) => signOf(over ? value - leg : value + leg)).sort((a, b) => a - b);
      if (s.length === 1) { if (s[0] > 0) win += mass; else if (s[0] < 0) loss += mass; else voidP += mass; }
      else if (s[0] === 1 && s[1] === 1) win += mass;
      else if (s[0] === 0 && s[1] === 1) halfWin += mass;
      else if (s[0] === -1 && s[1] === 0) halfLoss += mass;
      else if (s[0] === -1 && s[1] === -1) loss += mass;
      else throw new QuantError('model_invalid', `pernas incoerentes na linha ${legs}`);
    });
    return { win, halfWin, void: voidP, halfLoss, loss };
  }
  const mirror = (s) => ({ win: s.loss, halfWin: s.halfLoss, void: s.void, halfLoss: s.halfWin, loss: s.win });

  /* Probabilidades de um mercado a partir da matriz (1X2, OU, AH; DNB = AH 0), na ordem canónica
   * de OUTCOMES: 1X2 dá os três resultados; duas vias dão q sem push (win + ½·half_win, …). */
  function marketProbabilities(sm, kind, line) {
    const matrix = sm.probabilities;
    const g = matrix.length - 1;
    const { totals, diffs } = distributions(matrix);
    if (kind === '1X2') {
      let home = 0, draw = 0, away = 0;
      for (let m = -g; m <= g; m++) { const mass = diffs[m + g]; if (m > 0) home += mass; else if (m === 0) draw += mass; else away += mass; }
      const sel = [home, draw, away].map((p) => ({ win: p, halfWin: 0, void: 0, halfLoss: 0, loss: 1 - p }));
      return { probabilities: [home, draw, away], selections: sel };
    }
    if (kind !== 'OU' && kind !== 'AH') throw new QuantError('invalid_market', `mercado desconhecido: ${kind}`);
    if (typeof line !== 'number' || !Number.isFinite(line)) throw new QuantError('invalid_line', `${kind} exige linha`);
    const legs = lineLegs(line);
    const first = kind === 'OU'
      ? twoWay(Array.from({ length: 2 * g + 1 }, (_, k) => k), totals, legs, true)
      : twoWay(Array.from({ length: 2 * g + 1 }, (_, k) => k - g), diffs, legs, false);
    const a = first.win + first.halfWin / 2, b = first.loss + first.halfLoss / 2;
    if (!(a + b > 0)) throw new QuantError('model_invalid', `${kind} ${line}: sem massa fora do push`);
    return { probabilities: [a / (a + b), b / (a + b)], selections: [first, mirror(first)] };
  }

  /* Pool logarítmico p_i ∝ a_i^w · b_i^(1−w): w = 0 devolve b e w = 1 devolve a exatamente
   * (core_contracts/numeric.py::logarithmic_pool, mesma ordem de operações). */
  function logPool(a, b, weight) {
    const open = (v) => Array.isArray(v) && v.length >= 2 && v.every((x) => typeof x === 'number' && Number.isFinite(x) && x > 0 && x < 1);
    if (!open(a) || !open(b)) throw new QuantError('invalid_probability', 'pool: probabilidades fora de (0, 1)');
    if (a.length !== b.length) throw new QuantError('invalid_probability', `pool: tamanhos diferentes ${a.length} e ${b.length}`);
    if (typeof weight !== 'number' || !Number.isFinite(weight) || weight < 0 || weight > 1) throw new QuantError('invalid_probability', 'pool: peso fora de [0, 1]');
    if (weight === 0) return [...b];
    if (weight === 1) return [...a];
    const logs = a.map((x, i) => weight * Math.log(x) + (1 - weight) * Math.log(b[i]));
    const top = Math.max(...logs);
    const expo = logs.map((v) => Math.exp(v - top));
    let total = 0;
    for (const v of expo) total += v;
    return expo.map((v) => v / total);
  }

  /* ------------------------------------------------- mesa-feed/1, /2 e /3 */

  const FEED_VERSION = 'mesa-feed/1';
  const FEED_VERSION_2 = 'mesa-feed/2';
  const FEED_VERSION_3 = 'mesa-feed/3';
  const FEED_VERSIONS = Object.freeze([FEED_VERSION, FEED_VERSION_2, FEED_VERSION_3]);
  const CONTEXT_VERSION = 'context/1';
  const MOVES_VERSION = 'moves/1';
  const MOVE_KINDS = Object.freeze(['steam', 'rlm']);
  // |λ_final − λ_base·ataque·defesa| <= tolerância·λ_final (core_contracts/schemas.py).
  const CONTEXT_LAMBDA_TOLERANCE = 1e-12;
  const OUTCOMES = Object.freeze({ '1X2': ['home', 'draw', 'away'], OU: ['over', 'under'], AH: ['home', 'away'] });
  const DEVIG_METHODS = ['shin', 'power', 'multiplicative'];
  const PROB_TOL = 1e-9;
  const HASH_RE = /^sha256:[0-9a-f]{64}$/;
  const FEED_CSV_COLUMNS = Object.freeze([
    'schema_version', 'generated_at_utc', 'model_version', 'config_hash', 'match_id', 'competition',
    'home', 'away', 'kickoff_utc', 'market', 'line', 'outcomes', 'devig_method', 'p_market_fair',
    'p_model', 'market_model_version', 'p_used', 'p_source', 'market_flags', 'role', 'book', 'odds',
    'source_ts_utc', 'fetched_at_utc', 'effective_ts_utc', 'quote_flags',
  ]);
  const MATCH_MODEL_COLUMNS = Object.freeze(['match_model_version', 'fit_t_decision_utc', 'lambda_home', 'lambda_away', 'rho', 'max_goals', 'match_model_flags']);
  const BLEND_COLUMNS = Object.freeze(['p_model_raw', 'blend_weight', 'oos_skill', 'oos_matches', 'model_freshness', 'market_freshness', 'tau_factor']);
  const FEED_CSV_COLUMNS_V2 = Object.freeze([...FEED_CSV_COLUMNS, ...MATCH_MODEL_COLUMNS, ...BLEND_COLUMNS]);
  const V3_COLUMNS = Object.freeze(['synthetic', 'context_json', 'moves_json']);
  const FEED_CSV_COLUMNS_V3 = Object.freeze([...FEED_CSV_COLUMNS_V2, ...V3_COLUMNS]);

  class FeedError extends Error {
    constructor(message, fatal = false) { super(message); this.name = 'FeedError'; this.fatal = fatal; }
  }
  const bad = (m) => { throw new FeedError(m); };
  const causality = (m) => { throw new FeedError(`causalidade: ${m}`, true); };

  /* Microssegundos UTC desde 1970 (inteiro exato até ao ano 2255). Mesmas formas que o
   * Python (core_contracts/timeutils.py::ISO_DATETIME_PATTERN): separador T/t/espaço, segundos e
   * fração opcionais (fração truncada a µs), fuso Z/z ou ±HH:MM/±HHMM. Sem fuso (naive) ou em
   * número (Unix time) é recusado. strict = formato persistido YYYY-MM-DDTHH:MM:SS.ffffffZ (CSV). */
  const ISO_RE = /^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d+))?)?([Zz]|[+-]\d{2}:?\d{2})?$/;
  const STRICT_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$/;
  function parseUtcMicros(text, name, strict = false) {
    if (typeof text !== 'string') bad(`${name}: esperado texto ISO 8601 com fuso`);
    if (strict && !STRICT_RE.test(text)) bad(`${name}: timestamp ${JSON.stringify(text)} fora do formato YYYY-MM-DDTHH:MM:SS.ffffffZ`);
    const m = ISO_RE.exec(text);
    if (!m) bad(`${name}: esperado texto ISO 8601 com fuso (${JSON.stringify(text)})`);
    if (m[8] === undefined) bad(`${name}: datetime naive (sem fuso) é proibido (${text})`);
    const [y, mo, d, h, mi] = m.slice(1, 6).map(Number);
    const se = Number(m[6] ?? '0');
    const frac = Number((m[7] ?? '').slice(0, 6).padEnd(6, '0'));
    const back = new Date(0);
    back.setUTCFullYear(y, mo - 1, d); // Date.UTC trataria 0–99 como 1900–1999
    back.setUTCHours(h, mi, se, 0);
    const ms = back.getTime();
    if (back.getUTCFullYear() !== y || back.getUTCMonth() !== mo - 1 || back.getUTCDate() !== d || h > 23 || mi > 59 || se > 59) {
      bad(`${name}: data inexistente (${text})`);
    }
    let off = 0;
    if (m[8] !== 'Z' && m[8] !== 'z') {
      const sign = m[8][0] === '-' ? -1 : 1;
      const digits = m[8].slice(1).replace(':', '');
      const oh = Number(digits.slice(0, 2)), om = Number(digits.slice(2));
      if (oh > 23 || om > 59) bad(`${name}: fuso inválido (${text})`);
      off = sign * (oh * 60 + om) * 60000;
    }
    return (ms - off) * 1000 + frac;
  }

  const isNum = (x) => typeof x === 'number' && Number.isFinite(x);
  const KEYS = Object.freeze({
    quote: ['book', 'odds', 'source_ts_utc', 'fetched_at_utc', 'effective_ts_utc', 'flags'],
    market: ['market', 'line', 'outcomes', 'sharp', 'targets', 'devig_method', 'p_market_fair', 'p_model', 'model_version', 'p_used', 'p_source', 'blend', 'moves', 'flags'],
    match: ['match_id', 'competition', 'home', 'away', 'kickoff_utc', 'markets', 'model', 'context'],
    blend: ['p_model_raw', 'weight', 'oos_skill', 'oos_matches', 'model_freshness', 'market_freshness', 'tau_factor'],
    model: ['model_version', 'fit_t_decision_utc', 'lambda_home', 'lambda_away', 'rho', 'max_goals', 'flags'],
    feed: ['schema_version', 'synthetic', 'generated_at_utc', 'model_version', 'config_hash', 'matches'],
    context: ['context_version', 't_decision_utc', 'window_days', 'home', 'away', 'lambda_home_base', 'lambda_away_base'],
    team: ['team_id', 'rest_hours', 'matches_window', 'travel_km', 'lineup_confirmed', 'absent_minutes_share', 'absent_attack_share', 'fatigue', 'attack_multiplier', 'defence_multiplier', 'flags'],
    moves: ['moves_version', 't_decision_utc', 'lookback_hours', 'snapshots', 'sharp_books', 'soft_books', 'first_ts_utc', 'last_ts_utc', 'signals', 'flags'],
    signal: ['kind', 'outcome', 'start_utc', 'end_utc', 'sharp_shift', 'soft_shift', 'consistency', 'intensity', 'books'],
  });
  function onlyKeys(obj, kind) {
    const extra = Object.keys(obj).filter((k) => !KEYS[kind].includes(k));
    if (extra.length) bad(`${kind}: campos desconhecidos ${extra.join(', ')}`);
  }
  const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
  const optional = (obj, key, fallback) => (Object.hasOwn(obj, key) ? obj[key] : fallback);
  const text = (v, name) => {
    if (typeof v !== 'string' || !v.trim()) bad(`${name}: texto não vazio`);
    return v.trim();
  };
  function flagsOf(v, name) {
    if (!Array.isArray(v)) bad(`${name}: esperada uma lista`);
    for (const f of v) if (!QUALITY_FLAGS.includes(f)) bad(`${name}: flag desconhecida ${JSON.stringify(f)}`);
    return [...new Set(v)].sort();
  }
  function fsum(xs) { // soma compensada (Neumaier), como math.fsum na prática
    let s = 0, c = 0;
    for (const x of xs) { const t = s + x; c += Math.abs(s) >= Math.abs(x) ? (s - t) + x : (x - t) + s; s = t; }
    return s + c;
  }
  function distribution(v, size, name) {
    if (!Array.isArray(v) || v.length !== size) bad(`${name}: ${Array.isArray(v) ? v.length : 0} probabilidades para ${size} resultados`);
    for (const p of v) if (!isNum(p) || p <= 0 || p >= 1) bad(`${name}: probabilidade fora de (0, 1)`);
    const total = fsum(v);
    if (Math.abs(total - 1) > PROB_TOL) bad(`${name}: soma ${total} fora de 1 ± ${PROB_TOL}`);
    return v;
  }
  function lineOf(kind, line) {
    if (kind === '1X2') { if (line !== null && line !== undefined) bad('1X2 não tem linha'); return null; }
    if (!isNum(line)) bad(`${kind} exige linha`);
    if (Math.abs(line * 4 - Math.round(line * 4)) > 1e-9) bad(`linha ${line} não é múltiplo de 0,25`);
    if (kind === 'OU' && line <= 0) bad(`linha de golos tem de ser > 0 (${line})`);
    return line === 0 ? 0 : line;
  }

  /* FeedQuote: odds > 1 e regra de effective_ts (max(source, fetched), salvo proxy de backfill). */
  function validateQuote(q, size, strictTs = false) {
    if (!isObj(q)) bad('cotação: esperado um objeto');
    onlyKeys(q, 'quote');
    const book = text(q.book, 'book');
    if (!Array.isArray(q.odds)) bad(`${book}: odds têm de ser uma lista`);
    if (size !== null && q.odds.length !== size) bad(`${book}: ${q.odds.length} odds para ${size} resultados`);
    for (const o of q.odds) if (!isNum(o) || o <= 1) bad(`${book}: odds decimais têm de ser números > 1`);
    const flags = flagsOf(optional(q, 'flags', []), 'flags');
    const srcText = optional(q, 'source_ts_utc', null);
    const src = srcText === null ? null : parseUtcMicros(srcText, 'source_ts_utc', strictTs);
    const fetched = parseUtcMicros(q.fetched_at_utc, 'fetched_at_utc', strictTs);
    const eff = parseUtcMicros(q.effective_ts_utc, 'effective_ts_utc', strictTs);
    if (!flags.includes('backfill_proxy_ts')) {
      const expected = src !== null && src > fetched ? src : fetched;
      if (eff !== expected) bad(`${book}: effective_ts_utc difere de max(source_ts, fetched_at)`);
      if (flags.includes('clock_skew') !== (src !== null && src > fetched)) bad(`${book}: flag clock_skew incoerente`);
    }
    return { book, odds: [...q.odds], flags, source_ts_utc: srcText, fetched_at_utc: q.fetched_at_utc, effective_ts_utc: q.effective_ts_utc, effectiveUs: eff };
  }

  function required(obj, kind) {
    const missing = KEYS[kind].filter((k) => k !== 'flags' && !Object.hasOwn(obj, k));
    if (missing.length) bad(`${kind}: campos em falta ${missing.join(', ')}`);
  }
  const inRange = (v, name, lo, hi, loOpen = false) => {
    if (!isNum(v) || (loOpen ? v <= lo : v < lo) || v > hi) bad(`${name}: valor fora de ${loOpen ? '(' : '['}${lo}, ${hi}]`);
    return v;
  };
  /* oos_matches/max_goals são inteiros estritos no Python; num JSON já lido, 3 e 3.0 são o mesmo
   * número em JS, por isso só booleanos, texto e frações são distinguíveis (e recusados). */
  const strictInt = (v, name, lo, hi) => {
    if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < lo || v > hi) bad(`${name}: inteiro em [${lo}, ${hi}]`);
    return v;
  };

  /* FeedBlend (mesa-feed/2): p_model = pool(p_model_raw, p_market_fair, weight) e componentes. */
  function validateBlend(b, size) {
    if (!isObj(b)) bad('blend: esperado um objeto');
    onlyKeys(b, 'blend');
    required(b, 'blend');
    return {
      p_model_raw: [...distribution(b.p_model_raw, size, 'p_model_raw')],
      weight: inRange(b.weight, 'blend.weight', 0, 1),
      oos_skill: inRange(b.oos_skill, 'blend.oos_skill', 0, Infinity),
      oos_matches: strictInt(b.oos_matches, 'blend.oos_matches', 0, Number.MAX_SAFE_INTEGER),
      model_freshness: inRange(b.model_freshness, 'blend.model_freshness', 0, 1, true),
      market_freshness: inRange(b.market_freshness, 'blend.market_freshness', 0, 1, true),
      tau_factor: inRange(b.tau_factor, 'blend.tau_factor', 1, Infinity),
    };
  }

  /* FeedMatchModel (mesa-feed/2): (λ, μ, ρ) e a grelha de golos do jogo. */
  function validateMatchModel(x, strictTs) {
    if (!isObj(x)) bad('model: esperado um objeto');
    onlyKeys(x, 'model');
    required(x, 'model');
    return {
      model_version: text(x.model_version, 'model.model_version'),
      fit_t_decision_utc: x.fit_t_decision_utc,
      fitUs: parseUtcMicros(x.fit_t_decision_utc, 'model.fit_t_decision_utc', strictTs),
      lambda_home: inRange(x.lambda_home, 'model.lambda_home', 0, Infinity, true),
      lambda_away: inRange(x.lambda_away, 'model.lambda_away', 0, Infinity, true),
      rho: inRange(x.rho, 'model.rho', -1, 1),
      max_goals: strictInt(x.max_goals, 'model.max_goals', 1, MAX_GRID_GOALS),
      flags: flagsOf(optional(x, 'flags', []), 'flags do modelo'),
    };
  }

  /* Motivo pelo qual (λ, μ, ρ, max_goals) não reproduz p_model_raw (null se coerente). */
  function modelInconsistency(match) {
    const blended = match.markets.filter((m) => m.blend);
    if (!match.model) return blended.length ? 'blend sem o modelo do jogo (model)' : null;
    const md = match.model;
    let sm;
    try { sm = scoreMatrix(md.lambda_home, md.lambda_away, md.rho, md.max_goals); } catch (e) { if (e instanceof QuantError) return `modelo não avaliável: ${e.message}`; throw e; }
    for (const mk of blended) {
      const expected = marketProbabilities(sm, mk.market, mk.line).probabilities;
      const worst = Math.max(...expected.map((p, i) => Math.abs(p - mk.blend.p_model_raw[i])));
      if (worst > MODEL_REPRODUCTION_TOLERANCE) return `${mk.market}${mk.line === null ? '' : ' ' + mk.line}: p_model_raw não reproduz (λ, μ, ρ) (diferença ${worst.toExponential(3)})`;
    }
    return null;
  }

  /* ---- mesa-feed/3: contexto do jogo e movimentos de linha (TeamContext, MatchContext,
   * MoveSignal e MarketMoves do Python). Todos os campos são validados antes das regras do
   * modelo, como no pydantic; a única regra fatal é a causalidade dos movimentos. */
  function needKeys(obj, kind, keys) {
    const missing = keys.filter((k) => !Object.hasOwn(obj, k));
    if (missing.length) bad(`${kind}: campos em falta ${missing.join(', ')}`);
  }
  const orNull = (v, fn) => (v === null ? null : fn(v));
  const MAX_COUNT = Number.MAX_SAFE_INTEGER;
  /* Ordem de str do Python (por ponto de código, não por unidade UTF-16). */
  function cmpCodePoints(a, b) {
    const x = Array.from(a), y = Array.from(b);
    for (let i = 0; i < Math.min(x.length, y.length); i++) {
      const d = x[i].codePointAt(0) - y[i].codePointAt(0);
      if (d) return d;
    }
    return x.length - y.length;
  }
  const sortedUnique = (xs) => xs.every((v, i) => i === 0 || cmpCodePoints(xs[i - 1], v) < 0);
  function textList(v, name) {
    if (!Array.isArray(v)) bad(`${name}: esperada uma lista`);
    return v.map((b) => text(b, name));
  }

  function validateTeamContext(x, side) {
    if (!isObj(x)) bad(`contexto ${side}: esperado um objeto`);
    onlyKeys(x, 'team');
    needKeys(x, `contexto ${side}`, KEYS.team.filter((k) => k !== 'flags'));
    if (typeof x.lineup_confirmed !== 'boolean') bad(`${side}.lineup_confirmed: esperado true ou false`);
    const t = {
      team_id: text(x.team_id, `${side}.team_id`),
      rest_hours: orNull(x.rest_hours, (v) => inRange(v, `${side}.rest_hours`, 0, Infinity)),
      matches_window: strictInt(x.matches_window, `${side}.matches_window`, 0, MAX_COUNT),
      travel_km: orNull(x.travel_km, (v) => inRange(v, `${side}.travel_km`, 0, Infinity)),
      lineup_confirmed: x.lineup_confirmed,
      absent_minutes_share: orNull(x.absent_minutes_share, (v) => inRange(v, `${side}.absent_minutes_share`, 0, 1)),
      absent_attack_share: orNull(x.absent_attack_share, (v) => inRange(v, `${side}.absent_attack_share`, 0, 1)),
      fatigue: inRange(x.fatigue, `${side}.fatigue`, 0, 1),
      attack_multiplier: inRange(x.attack_multiplier, `${side}.attack_multiplier`, 0, Infinity, true),
      defence_multiplier: inRange(x.defence_multiplier, `${side}.defence_multiplier`, 0, Infinity, true),
      flags: flagsOf(optional(x, 'flags', []), `flags do contexto ${side}`),
    };
    if (t.lineup_confirmed === t.flags.includes('lineup_unconfirmed')) bad('LINEUP_UNCONFIRMED ⇔ lineup_confirmed = false');
    if ((t.travel_km === null) !== t.flags.includes('travel_unknown')) bad('TRAVEL_UNKNOWN tem de acompanhar exatamente travel_km vazio');
    if ((t.absent_minutes_share === null || t.absent_attack_share === null) && !t.flags.includes('player_data_missing')) {
      bad('ausências sem valor exigem PLAYER_DATA_MISSING');
    }
    return t;
  }

  function validateMatchContext(x) {
    if (!isObj(x)) bad('context: esperado um objeto');
    onlyKeys(x, 'context');
    needKeys(x, 'context', ['t_decision_utc', 'window_days', 'home', 'away']);
    const version = optional(x, 'context_version', CONTEXT_VERSION);
    if (version !== CONTEXT_VERSION) bad(`context_version ${JSON.stringify(version)} ≠ ${CONTEXT_VERSION}`);
    const tUs = parseUtcMicros(x.t_decision_utc, 'context.t_decision_utc');
    const window_days = strictInt(x.window_days, 'context.window_days', 1, 60);
    const home = validateTeamContext(x.home, 'casa');
    const away = validateTeamContext(x.away, 'fora');
    const lambda_home_base = orNull(optional(x, 'lambda_home_base', null), (v) => inRange(v, 'context.lambda_home_base', 0, Infinity, true));
    const lambda_away_base = orNull(optional(x, 'lambda_away_base', null), (v) => inRange(v, 'context.lambda_away_base', 0, Infinity, true));
    if (home.team_id === away.team_id) bad(`casa e fora iguais no contexto: ${home.team_id}`);
    if ((lambda_home_base === null) !== (lambda_away_base === null)) bad('lambda_home_base e lambda_away_base vão juntos');
    if (home.travel_km !== 0) bad('a equipa da casa não viaja (travel_km = 0)');
    return { context_version: version, t_decision_utc: x.t_decision_utc, tUs, window_days, home, away, lambda_home_base, lambda_away_base, flags: sortedFlags(home.flags, away.flags) };
  }

  /* (λ, μ) finais a partir das bases (MatchContext.adjusted_lambdas; null sem modelo). */
  function adjustedLambdas(ctx) {
    if (ctx.lambda_home_base === null || ctx.lambda_away_base === null) return null;
    return [
      ctx.lambda_home_base * ctx.home.attack_multiplier * ctx.away.defence_multiplier,
      ctx.lambda_away_base * ctx.away.attack_multiplier * ctx.home.defence_multiplier,
    ];
  }

  function validateMoveSignal(x) {
    if (!isObj(x)) bad('sinal: esperado um objeto');
    onlyKeys(x, 'signal');
    needKeys(x, 'sinal', KEYS.signal.filter((k) => k !== 'soft_shift'));
    if (!MOVE_KINDS.includes(x.kind)) bad(`tipo de sinal desconhecido: ${JSON.stringify(x.kind)}`);
    if (!Array.isArray(x.books) || !x.books.length) bad('sinal.books: esperada uma lista não vazia');
    const sg = {
      kind: x.kind,
      outcome: text(x.outcome, 'sinal.outcome'),
      start_utc: x.start_utc, startUs: parseUtcMicros(x.start_utc, 'sinal.start_utc'),
      end_utc: x.end_utc, endUs: parseUtcMicros(x.end_utc, 'sinal.end_utc'),
      sharp_shift: inRange(x.sharp_shift, 'sinal.sharp_shift', 0, 1, true),
      soft_shift: orNull(optional(x, 'soft_shift', null), (v) => inRange(v, 'sinal.soft_shift', -1, 1)),
      consistency: inRange(x.consistency, 'sinal.consistency', 0, 1),
      intensity: inRange(x.intensity, 'sinal.intensity', 0, 1),
      books: textList(x.books, 'sinal.books'),
    };
    if (sg.endUs <= sg.startUs) bad('sinal com fim não posterior ao início');
    if (!sortedUnique(sg.books)) bad('books do sinal têm de vir ordenados e sem repetições');
    if (sg.kind === 'rlm' && (sg.soft_shift === null || sg.soft_shift >= 0)) bad('RLM exige soft_shift < 0 (consenso soft no sentido contrário)');
    return sg;
  }

  function validateMarketMoves(x) {
    if (!isObj(x)) bad('moves: esperado um objeto');
    onlyKeys(x, 'moves');
    needKeys(x, 'moves', ['t_decision_utc', 'lookback_hours', 'snapshots']);
    const version = optional(x, 'moves_version', MOVES_VERSION);
    if (version !== MOVES_VERSION) bad(`moves_version ${JSON.stringify(version)} ≠ ${MOVES_VERSION}`);
    const rawSignals = optional(x, 'signals', []);
    if (!Array.isArray(rawSignals)) bad('moves.signals: esperada uma lista');
    const firstRaw = optional(x, 'first_ts_utc', null), lastRaw = optional(x, 'last_ts_utc', null);
    const mv = {
      moves_version: version,
      t_decision_utc: x.t_decision_utc, tUs: parseUtcMicros(x.t_decision_utc, 'moves.t_decision_utc'),
      lookback_hours: inRange(x.lookback_hours, 'moves.lookback_hours', 0, Infinity, true),
      snapshots: strictInt(x.snapshots, 'moves.snapshots', 0, MAX_COUNT),
      sharp_books: textList(optional(x, 'sharp_books', []), 'moves.sharp_books'),
      soft_books: textList(optional(x, 'soft_books', []), 'moves.soft_books'),
      first_ts_utc: firstRaw, firstUs: orNull(firstRaw, (v) => parseUtcMicros(v, 'moves.first_ts_utc')),
      last_ts_utc: lastRaw, lastUs: orNull(lastRaw, (v) => parseUtcMicros(v, 'moves.last_ts_utc')),
      signals: rawSignals.map((sg) => validateMoveSignal(sg)),
      flags: flagsOf(optional(x, 'flags', []), 'flags dos movimentos'),
    };
    const { firstUs, lastUs } = mv;
    if (firstUs === null || lastUs === null) {
      if (firstUs !== null || lastUs !== null || mv.snapshots !== 0) bad('first_ts_utc/last_ts_utc vazios exatamente quando snapshots = 0');
    } else {
      if (mv.snapshots === 0) bad('first_ts_utc/last_ts_utc vazios exatamente quando snapshots = 0');
      if (firstUs > lastUs) bad('first_ts_utc posterior a last_ts_utc');
      if (lastUs > mv.tUs) causality('cotação posterior a t_decision_utc nos movimentos');
      if ((mv.tUs - firstUs) / 1e6 / 3600 > mv.lookback_hours + 1e-9) bad('cotação anterior à janela lookback_hours');
    }
    for (const books of [mv.sharp_books, mv.soft_books]) if (!sortedUnique(books)) bad('listas de casas têm de vir ordenadas e sem repetições');
    if (mv.sharp_books.some((b) => mv.soft_books.includes(b))) bad('uma casa não pode ser sharp e soft');
    if (mv.flags.includes('moves_insufficient_data') === mv.sharp_books.length > 0) bad('MOVES_INSUFFICIENT_DATA ⇔ nenhuma casa sharp com série suficiente');
    for (const sg of mv.signals) {
      if (!sg.books.every((b) => mv.sharp_books.includes(b))) bad('sinal apoiado em casas que não são sharp com série');
      if (firstUs === null || lastUs === null || sg.startUs < firstUs || sg.endUs > lastUs) bad('sinal fora do intervalo das cotações');
    }
    return mv;
  }

  /* FeedMarket (cotações já validadas ou ainda por validar). Os movimentos são validados
   * primeiro: no pydantic a causalidade dentro de MarketMoves interrompe a validação (fatal)
   * mesmo que outros campos do mercado estejam errados. */
  function validateMarket(m, quotesValidated = false) {
    if (!isObj(m)) bad('mercado: esperado um objeto');
    const rawMoves = Object.hasOwn(m, 'moves') ? m.moves : null;
    const moves = rawMoves === null ? null : validateMarketMoves(rawMoves);
    onlyKeys(m, 'market');
    const kind = m.market;
    if (typeof kind !== 'string' || !Object.hasOwn(OUTCOMES, kind)) bad(`mercado desconhecido: ${JSON.stringify(kind)}`);
    const line = lineOf(kind, optional(m, 'line', null));
    const outcomes = OUTCOMES[kind];
    if (!Array.isArray(m.outcomes) || m.outcomes.length !== outcomes.length || m.outcomes.some((o, i) => o !== outcomes[i])) {
      bad(`outcomes ${JSON.stringify(m.outcomes)} ≠ canónicos ${JSON.stringify(outcomes)}`);
    }
    const size = outcomes.length;
    const sharp = quotesValidated ? m.sharp : validateQuote(m.sharp, null);
    if (sharp.odds.length !== size) bad(`sharp: ${sharp.odds.length} odds para ${size} resultados`);
    const rawTargets = optional(m, 'targets', []);
    if (!Array.isArray(rawTargets)) bad('targets: esperada uma lista');
    const targets = rawTargets.map((t) => {
      const v = quotesValidated ? t : validateQuote(t, null);
      if (v.odds.length !== size) bad(`target ${v.book}: ${v.odds.length} odds para ${size} resultados`);
      return v;
    });
    const books = targets.map((t) => t.book);
    if (new Set(books).size !== books.length) bad(`casas alvo repetidas: ${books.join(', ')}`);
    if (!DEVIG_METHODS.includes(m.devig_method)) bad(`devig_method desconhecido: ${JSON.stringify(m.devig_method)}`);
    const flags = flagsOf(optional(m, 'flags', []), 'flags do mercado');
    const fair = distribution(m.p_market_fair, size, 'p_market_fair');
    const used = distribution(m.p_used, size, 'p_used');
    const rawModel = optional(m, 'p_model', null);
    const model = rawModel === null ? null : distribution(rawModel, size, 'p_model');
    const rawMv = optional(m, 'model_version', null);
    const mv = rawMv === null ? null : text(rawMv, 'model_version');
    if (!['model', 'market_fair'].includes(m.p_source)) bad(`p_source desconhecido: ${JSON.stringify(m.p_source)}`);
    if (model === null) {
      if (m.p_source !== 'market_fair') bad('sem p_model, p_source tem de ser market_fair');
      if (!flags.includes('model_missing')) bad('sem p_model, a flag model_missing é obrigatória');
      if (mv !== null) bad('model_version sem p_model');
    } else {
      if (mv === null) bad('p_model exige model_version');
      if (flags.includes('model_missing')) bad('model_missing com p_model presente');
    }
    const expected = m.p_source === 'model' ? model : fair;
    if (!expected || expected.some((p, i) => p !== used[i])) bad(`p_used tem de ser exatamente a probabilidade de p_source=${m.p_source}`);
    if (flags.includes('kelly_binary_approx') && !isQuarterLine(line)) bad('KELLY_BINARY_APPROX só se aplica a linhas x.25/x.75');
    const rawBlend = optional(m, 'blend', null);
    const blend = rawBlend === null ? null : validateBlend(rawBlend, size);
    const marketOnly = flags.includes('blend_market_only');
    if (blend === null) {
      if (marketOnly || flags.includes('oos_insufficient')) bad('flags de blend sem bloco blend');
    } else {
      if (model === null) bad('blend exige p_model (a probabilidade final do modelo)');
      if ((blend.weight === 0) !== marketOnly) bad('BLEND_MARKET_ONLY tem de acompanhar exatamente weight = 0');
      const pooled = logPool(blend.p_model_raw, fair, blend.weight);
      const worst = Math.max(...pooled.map((p, i) => Math.abs(p - model[i])));
      if (worst > BLEND_POOL_TOLERANCE) bad(`p_model ≠ pool(p_model_raw, p_market_fair, weight) (diferença ${worst.toExponential(3)})`);
    }
    if (moves) {
      const unknown = moves.signals.map((sg) => sg.outcome).filter((o) => !outcomes.includes(o));
      if (unknown.length) bad(`sinais com resultados fora do mercado: ${unknown.join(', ')}`);
    }
    return { market: kind, line, outcomes: [...outcomes], sharp, targets, devig_method: m.devig_method, p_market_fair: [...fair], p_model: model && [...model], model_version: mv, p_used: [...used], p_source: m.p_source, blend, moves, flags };
  }

  /* Contexto do jogo face ao kickoff e ao modelo (FeedMatch._check_context). */
  function checkContext(match) {
    const ctx = match.context;
    if (ctx.tUs >= match.kickoffUs) causality(`${match.match_id}: contexto não anterior ao kickoff`);
    const adjusted = adjustedLambdas(ctx);
    if (!match.model) {
      if (adjusted !== null) bad('bases λ do contexto sem modelo do jogo');
      return;
    }
    if (adjusted === null) bad('com modelo, o contexto tem de trazer lambda_home_base/away_base');
    const pairs = [['λ casa', match.model.lambda_home, adjusted[0]], ['λ fora', match.model.lambda_away, adjusted[1]]];
    for (const [name, final, expected] of pairs) {
      if (Math.abs(final - expected) > CONTEXT_LAMBDA_TOLERANCE * final) bad(`${name} do modelo (${final}) ≠ base × multiplicadores (${expected})`);
    }
  }

  /* FeedMatch + reprodutibilidade do modelo (presentation_alerts/feed.py::model_inconsistency).
   * model/context: null = ausente; objetos já validados. */
  function validateMatchShell(x, markets, model = null, context = null) {
    const match_id = text(x.match_id, 'match_id');
    const competition = text(x.competition, 'competition');
    const home = text(x.home, 'home');
    const away = text(x.away, 'away');
    if (home === away) bad(`casa e fora iguais: ${home}`);
    const kickoffUs = parseUtcMicros(x.kickoff_utc, 'kickoff_utc', x.strictTs === true);
    if (!markets.length) bad('jogo sem mercados');
    const keys = markets.map((m) => `${m.market}|${m.line}`);
    if (new Set(keys).size !== keys.length) bad(`mercados repetidos em ${match_id}`);
    const match = { match_id, competition, home, away, kickoff_utc: x.kickoff_utc, kickoffUs, markets, model, context };
    for (const mk of markets) if (mk.moves && mk.moves.tUs >= kickoffUs) causality(`${match_id}: movimentos depois do kickoff`);
    if (context) checkContext(match);
    const problem = modelInconsistency(match);
    if (problem !== null) bad(problem);
    return match;
  }

  /* Validação isolada (mesmas regras de FeedMarket/FeedMatch do Python); lançam FeedError. */
  const validateFeedMarket = (m) => validateMarket(m);
  function validateFeedMatch(x) {
    if (!isObj(x)) bad('jogo: esperado um objeto');
    onlyKeys(x, 'match');
    if (!Array.isArray(x.markets)) bad('markets: esperada uma lista');
    const markets = x.markets.map((m) => validateMarket(m));
    const raw = optional(x, 'model', null);
    const model = raw === null ? null : validateMatchModel(raw, false);
    const rawCtx = optional(x, 'context', null);
    return validateMatchShell({ ...x, strictTs: false }, markets, model, rawCtx === null ? null : validateMatchContext(rawCtx));
  }

  function feedHead(h, strict) {
    const version = Object.hasOwn(h, 'schema_version') ? h.schema_version : FEED_VERSION; // default do pydantic
    if (!FEED_VERSIONS.includes(version)) throw new FeedError(`schema_version ${JSON.stringify(version)} ∉ ${FEED_VERSIONS.join(', ')}`, true);
    let generatedUs;
    try { generatedUs = parseUtcMicros(h.generated_at_utc, 'generated_at_utc', strict); } catch (e) { throw new FeedError(e.message, true); }
    if (typeof h.model_version !== 'string' || !h.model_version.trim()) throw new FeedError('model_version vazio', true);
    if (typeof h.config_hash !== 'string' || !HASH_RE.test(h.config_hash)) throw new FeedError('config_hash inválido', true);
    const synthetic = Object.hasOwn(h, 'synthetic') ? h.synthetic : false;
    if (typeof synthetic !== 'boolean') throw new FeedError('synthetic: esperado true ou false', true);
    if (synthetic && version !== FEED_VERSION_3) throw new FeedError(`'synthetic' só existe em ${FEED_VERSION_3}`, true);
    return { schemaVersion: version, synthetic, generatedAt: h.generated_at_utc, generatedUs, modelVersion: h.model_version.trim(), configHash: h.config_hash };
  }

  /* Regras do feed inteiro (MesaFeed): kickoff > generated_at, effective_ts <= generated_at,
   * ajuste do modelo, contexto e movimentos <= generated_at; model/blend só a partir da v2;
   * context/moves/synthetic só na v3; linhas x.25/x.75 com kelly_binary_approx sempre na v2 e,
   * na v3, exatamente quando o jogo não tem modelo. Qualquer falha recusa o ficheiro. */
  function finishFeed(meta, matches, rejected, nowUs) {
    const v1 = meta.schemaVersion === FEED_VERSION, v3 = meta.schemaVersion === FEED_VERSION_3;
    for (const m of matches) {
      if (m.kickoffUs <= meta.generatedUs) causality(`${m.match_id}: kickoff não é posterior a generated_at_utc`);
      if (m.model) {
        if (v1) throw new FeedError(`${m.match_id}: 'model' não existe em ${FEED_VERSION}`, true);
        if (m.model.fitUs > meta.generatedUs) causality(`${m.match_id}: ajuste do modelo posterior a generated_at_utc`);
      }
      if (m.context) {
        if (!v3) throw new FeedError(`${m.match_id}: 'context' só existe em ${FEED_VERSION_3}`, true);
        if (m.context.tUs > meta.generatedUs) causality(`${m.match_id}: contexto posterior a generated_at_utc`);
      }
      for (const mk of m.markets) {
        const label = `${m.match_id}/${mk.market} ${mk.line}`;
        if (mk.blend && v1) throw new FeedError(`${m.match_id}: 'blend' não existe em ${FEED_VERSION}`, true);
        if (mk.moves) {
          if (!v3) throw new FeedError(`${m.match_id}: 'moves' só existe em ${FEED_VERSION_3}`, true);
          if (mk.moves.tUs > meta.generatedUs) causality(`${label}: movimentos posteriores a generated_at_utc`);
        }
        if (v1 || !isQuarterLine(mk.line)) continue;
        const approx = mk.flags.includes('kelly_binary_approx');
        if (!v3 && !approx) throw new FeedError(`${label}: linha x.25/x.75 sem kelly_binary_approx`, true);
        if (v3 && approx !== !m.model) throw new FeedError(`${label}: na ${FEED_VERSION_3}, kelly_binary_approx ⇔ jogo sem modelo`, true);
      }
      for (const mk of m.markets) {
        for (const q of [mk.sharp, ...mk.targets]) {
          if (q.effectiveUs > meta.generatedUs) causality(`${m.match_id}/${q.book}: effective_ts_utc posterior a generated_at_utc (look-ahead no feed)`);
        }
      }
      m.started = m.kickoffUs <= nowUs;
    }
    const markets = matches.reduce((s, m) => s + m.markets.length, 0);
    const quotes = matches.reduce((s, m) => s + m.markets.reduce((t, mk) => t + 1 + mk.targets.length, 0), 0);
    return { fatal: null, meta, matches, rejected, counts: { matches: matches.length, markets, quotes, started: matches.filter((m) => m.started).length } };
  }

  const fatalResult = (message) => ({ fatal: message, meta: null, matches: [], rejected: [], counts: { matches: 0, markets: 0, quotes: 0, started: 0 } });

  /* JSON: recusa por mercado/jogo com caminho (matches[i].markets[j]); ficheiro inteiro só se o
   * cabeçalho for inválido ou houver look-ahead. */
  function parseFeedJson(raw, nowMs) {
    let obj;
    try { obj = typeof raw === 'string' ? JSON.parse(raw) : raw; } catch (e) { return fatalResult('JSON inválido: ' + e.message); }
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return fatalResult('mesa-feed: esperado um objeto JSON');
    try {
      const extra = Object.keys(obj).filter((k) => !KEYS.feed.includes(k));
      if (extra.length) throw new FeedError(`feed: campos desconhecidos ${extra.join(', ')}`, true);
      const meta = feedHead(obj, false);
      if (!Array.isArray(obj.matches)) throw new FeedError('matches: esperada uma lista', true);
      // Campos de versões posteriores recusam o ficheiro inteiro (como o MesaFeed do Python),
      // antes da recusa por mercado/jogo.
      for (const x of obj.matches) {
        if (!isObj(x)) continue;
        const marketsOf = Array.isArray(x.markets) ? x.markets.filter(isObj) : [];
        if (meta.schemaVersion === FEED_VERSION) {
          if (optional(x, 'model', null) !== null) throw new FeedError(`'model' não existe em ${FEED_VERSION}`, true);
          if (marketsOf.some((m) => optional(m, 'blend', null) !== null)) throw new FeedError(`'blend' não existe em ${FEED_VERSION}`, true);
        }
        if (meta.schemaVersion !== FEED_VERSION_3) {
          if (optional(x, 'context', null) !== null) throw new FeedError(`'context' só existe em ${FEED_VERSION_3}`, true);
          if (marketsOf.some((m) => optional(m, 'moves', null) !== null)) throw new FeedError(`'moves' só existe em ${FEED_VERSION_3}`, true);
        }
      }
      const rejected = [], matches = [], seen = new Set();
      obj.matches.forEach((x, i) => {
        const where = `matches[${i}]`;
        if (!isObj(x) || !Array.isArray(x.markets)) { rejected.push({ where, reason: 'jogo: esperado um objeto com markets' }); return; }
        const markets = [];
        x.markets.forEach((m, j) => {
          try { markets.push(validateMarket(m)); } catch (e) { if (e.fatal || !(e instanceof FeedError)) throw e; rejected.push({ where: `${where}.markets[${j}]`, reason: e.message }); }
        });
        if (!markets.length && x.markets.length) return;
        try {
          onlyKeys(x, 'match');
          const rawModel = optional(x, 'model', null);
          const model = rawModel === null ? null : validateMatchModel(rawModel, false);
          const rawCtx = optional(x, 'context', null);
          const match = validateMatchShell({ ...x, strictTs: false }, markets, model, rawCtx === null ? null : validateMatchContext(rawCtx));
          if (seen.has(match.match_id)) bad(`match_id repetido: ${match.match_id}`);
          seen.add(match.match_id);
          matches.push(match);
        } catch (e) { if (e.fatal || !(e instanceof FeedError)) throw e; rejected.push({ where, reason: e.message }); }
      });
      return finishFeed(meta, matches, rejected, nowMs * 1000);
    } catch (e) {
      if (e instanceof FeedError) return fatalResult(e.message);
      throw e;
    }
  }

  const CSV_FIELD_LIMIT = 131072; // csv.field_size_limit() por omissão no Python

  /* CSV como o módulo csv do Python (dialeto excel, strict=False): aspas só abrem no início
   * do campo, "" dentro de aspas é uma aspa, texto após a aspa de fecho junta-se ao campo,
   * CR, LF ou CRLF terminam a linha e linhas totalmente vazias são saltadas (não contam). */
  function parseCsv(src) {
    const t = src.charCodeAt(0) === 0xfeff ? src.slice(1) : src;
    const rows = [];
    let row = [], cell = '', q = false, started = false;
    const endField = () => {
      if (cell.length > CSV_FIELD_LIMIT) throw new FeedError(`CSV ilegível: campo maior que o limite (${CSV_FIELD_LIMIT})`, true);
      row.push(cell); cell = ''; started = false;
    };
    const endRow = () => {
      if (row.length || started) { endField(); rows.push(row); }
      row = []; cell = ''; started = false;
    };
    for (let i = 0; i < t.length; i++) {
      const ch = t[i];
      if (q) {
        if (ch === '"') { if (t[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += ch;
      } else if (ch === '"' && cell === '' && !started) { q = true; started = true; }
      else if (ch === ',') endField();
      else if (ch === '\n' || ch === '\r') {
        if (ch === '\r' && t[i + 1] === '\n') i++;
        endRow();
      } else { cell += ch; started = true; }
    }
    endRow(); // aspas por fechar no fim: o campo fica com o resto do texto, como no Python
    return rows;
  }

  const NUM_RE = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
  function floats(s, name) {
    if (s === '') return [];
    return s.split('|').map((v) => { if (!NUM_RE.test(v)) bad(`${name}: lista numérica inválida ${JSON.stringify(s)}`); const x = Number(v); if (!Number.isFinite(x)) bad(`${name}: valores não finitos`); return x; });
  }
  const splitList = (s) => (s === '' ? [] : s.split('|'));
  const linesTxt = (rows) => (rows.length === 1 ? `linha ${rows[0].n}` : `linhas ${rows.map((r) => r.n).join(', ')}`);
  function sameFields(rows, fields, what) {
    const first = rows[0].c;
    for (const r of rows.slice(1)) {
      const diff = fields.filter((f) => r.c[f] !== first[f]);
      if (diff.length) bad(`campos do ${what} diferentes entre linhas: ${diff.join(', ')}`);
    }
    return first;
  }

  function csvNumber(s, name) {
    if (!NUM_RE.test(s)) bad(`${name}: número inválido ${JSON.stringify(s)}`);
    const x = Number(s);
    if (!Number.isFinite(x)) bad(`${name}: valor não finito ${JSON.stringify(s)}`);
    return x;
  }
  function csvInt(s, name) {
    if (!/^\d+$/.test(s)) bad(`${name}: inteiro inválido ${JSON.stringify(s)}`);
    return Number(s);
  }
  /* Blocos da v2 no CSV: vazios = ausentes; parcialmente preenchidos = recusa. */
  function csvBlend(c) {
    const values = BLEND_COLUMNS.map((k) => c[k]);
    if (!values.some((v) => v !== '')) return null;
    const empty = BLEND_COLUMNS.filter((k) => c[k] === '');
    if (empty.length) bad(`blend incompleto: ${empty.join(', ')} vazios`);
    return {
      p_model_raw: floats(c.p_model_raw, 'p_model_raw'), weight: csvNumber(c.blend_weight, 'blend_weight'),
      oos_skill: csvNumber(c.oos_skill, 'oos_skill'), oos_matches: csvInt(c.oos_matches, 'oos_matches'),
      model_freshness: csvNumber(c.model_freshness, 'model_freshness'), market_freshness: csvNumber(c.market_freshness, 'market_freshness'),
      tau_factor: csvNumber(c.tau_factor, 'tau_factor'),
    };
  }
  function csvMatchModel(c) {
    const fields = MATCH_MODEL_COLUMNS.filter((k) => k !== 'match_model_flags');
    if (!fields.some((k) => c[k] !== '') && c.match_model_flags === '') return null;
    const empty = fields.filter((k) => c[k] === '');
    if (empty.length) bad(`modelo do jogo incompleto: ${empty.join(', ')} vazios`);
    return validateMatchModel({
      model_version: c.match_model_version, fit_t_decision_utc: c.fit_t_decision_utc,
      lambda_home: csvNumber(c.lambda_home, 'lambda_home'), lambda_away: csvNumber(c.lambda_away, 'lambda_away'),
      rho: csvNumber(c.rho, 'rho'), max_goals: csvInt(c.max_goals, 'max_goals'), flags: splitList(c.match_model_flags),
    }, true);
  }

  /* Célula JSON do CSV v3 (context_json/moves_json): JSON inválido recusa o jogo/mercado. */
  function csvJson(s, name) {
    try { return JSON.parse(s); } catch (e) { return bad(`${name}: JSON inválido (${e.message})`); }
  }

  /* CSV mesa-feed/1, /2 e /3: mesma semântica de presentation_alerts/feed.py::read_feed_csv (recusa
   * por linha, mercado ou jogo, com "linha N"/"linhas a, b"; ficheiro inteiro só no cabeçalho e
   * nas regras do feed inteiro). */
  function parseFeedCsv(src, nowMs) {
    try {
      const table = parseCsv(String(src));
      if (!table.length) throw new FeedError('CSV vazio', true);
      const header = table[0];
      const missing = FEED_CSV_COLUMNS.filter((c) => !header.includes(c));
      if (missing.length) throw new FeedError(`CSV mesa-feed sem colunas: ${missing.join(', ')}`, true);
      const raw = [];
      table.slice(1).forEach((cells, i) => {
        const c = {};
        header.forEach((h, j) => { c[h] = (cells[j] ?? '').trim(); });
        if (Object.values(c).some((v) => v !== '')) raw.push({ n: i + 2, c }); // n = registo CSV, como o DictReader
      });
      if (!raw.length) throw new FeedError('CSV mesa-feed sem linhas: os campos do feed vêm em cada linha', true);
      const heads = new Set(raw.map((r) => FEED_CSV_COLUMNS.slice(0, 4).map((k) => r.c[k]).join('\u0000')));
      if (heads.size !== 1) throw new FeedError('campos do feed diferentes entre linhas', true);
      const h = raw[0].c;
      if (!FEED_VERSIONS.includes(h.schema_version)) throw new FeedError(`schema_version ${JSON.stringify(h.schema_version)} ∉ ${FEED_VERSIONS.join(', ')}`, true);
      const v3 = h.schema_version === FEED_VERSION_3;
      const v2 = v3 || h.schema_version === FEED_VERSION_2;
      const v2Only = [...MATCH_MODEL_COLUMNS, ...BLEND_COLUMNS];
      const filled = (cols) => raw.some((r) => cols.some((k) => (r.c[k] ?? '') !== ''));
      if (v2) {
        const missingV2 = v2Only.filter((c) => !header.includes(c));
        if (missingV2.length) throw new FeedError(`CSV ${h.schema_version} sem colunas: ${missingV2.join(', ')}`, true);
      } else if (filled(v2Only)) {
        throw new FeedError(`campos de ${FEED_VERSION_2} num ficheiro ${FEED_VERSION}`, true);
      }
      let synthetic = false;
      if (v3) {
        const missingV3 = V3_COLUMNS.filter((c) => !header.includes(c));
        if (missingV3.length) throw new FeedError(`CSV ${FEED_VERSION_3} sem colunas: ${missingV3.join(', ')}`, true);
        const marks = [...new Set(raw.map((r) => r.c.synthetic))];
        if (marks.length !== 1 || !['true', 'false'].includes(marks[0])) throw new FeedError(`synthetic tem de ser true ou false em todas as linhas: ${marks.join(', ')}`, true);
        synthetic = marks[0] === 'true';
      } else if (filled(V3_COLUMNS)) {
        throw new FeedError(`campos de ${FEED_VERSION_3} num ficheiro ${h.schema_version}`, true);
      }
      if (h.generated_at_utc === '') throw new FeedError('generated_at_utc vazio', true);
      const meta = feedHead({ ...h, synthetic }, true);
      const rejected = [], rows = [];
      for (const r of raw) {
        try {
          if (r.c.role !== 'sharp' && r.c.role !== 'target') bad(`role ${JSON.stringify(r.c.role)} (esperado sharp ou target)`);
          const odds = floats(r.c.odds, 'odds');
          if (r.c.fetched_at_utc === '') bad('fetched_at_utc vazio');
          if (r.c.effective_ts_utc === '') bad('effective_ts_utc vazio');
          r.quote = validateQuote({ book: r.c.book, odds, source_ts_utc: r.c.source_ts_utc || null, fetched_at_utc: r.c.fetched_at_utc, effective_ts_utc: r.c.effective_ts_utc, flags: splitList(r.c.quote_flags) }, null, true);
          rows.push(r);
        } catch (e) { if (!(e instanceof FeedError) || e.fatal) throw e; rejected.push({ first: r.n, where: `linha ${r.n}`, reason: e.message }); }
      }
      const groups = new Map();
      for (const r of rows) {
        const k = [r.c.match_id, r.c.market, r.c.line].join('\u0000');
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push(r);
      }
      const byMatch = new Map();
      for (const g of groups.values()) {
        try {
          const c = sameFields(g, [...FEED_CSV_COLUMNS.slice(9, 19), ...(v2 ? BLEND_COLUMNS : []), ...(v3 ? ['moves_json'] : [])], 'mercado');
          const sharp = g.filter((r) => r.c.role === 'sharp');
          if (sharp.length !== 1) bad(`esperada 1 linha sharp por mercado, encontradas ${sharp.length}`);
          let line = null;
          if (c.line !== '') {
            if (!NUM_RE.test(c.line)) bad(`line: número inválido ${JSON.stringify(c.line)}`);
            line = Number(c.line);
            if (!Number.isFinite(line)) bad(`line: valor não finito ${JSON.stringify(c.line)}`);
          }
          const pModel = floats(c.p_model, 'p_model');
          const market = validateMarket({
            market: c.market, line, outcomes: splitList(c.outcomes), sharp: sharp[0].quote,
            targets: g.filter((r) => r.c.role === 'target').map((r) => r.quote), devig_method: c.devig_method,
            p_market_fair: floats(c.p_market_fair, 'p_market_fair'), p_model: pModel.length ? pModel : null,
            model_version: c.market_model_version || null, p_used: floats(c.p_used, 'p_used'), p_source: c.p_source,
            blend: v2 ? csvBlend(c) : null, moves: v3 && c.moves_json !== '' ? csvJson(c.moves_json, 'moves_json') : null,
            flags: splitList(c.market_flags),
          }, true);
          if (!byMatch.has(c.match_id)) byMatch.set(c.match_id, []);
          byMatch.get(c.match_id).push({ market, rows: g });
        } catch (e) { if (!(e instanceof FeedError) || e.fatal) throw e; rejected.push({ first: g[0].n, where: linesTxt(g), reason: e.message }); }
      }
      const matches = [];
      for (const entries of byMatch.values()) {
        const all = entries.flatMap((e) => e.rows);
        try {
          const c = sameFields(all, [...FEED_CSV_COLUMNS.slice(4, 9), ...(v2 ? MATCH_MODEL_COLUMNS : []), ...(v3 ? ['context_json'] : [])], 'jogo');
          if (c.kickoff_utc === '') bad('kickoff_utc vazio');
          const model = v2 ? csvMatchModel(c) : null;
          const context = v3 && c.context_json !== '' ? validateMatchContext(csvJson(c.context_json, 'context_json')) : null;
          matches.push(validateMatchShell({ ...c, strictTs: true }, entries.map((e) => e.market), model, context));
        } catch (e) { if (!(e instanceof FeedError) || e.fatal) throw e; rejected.push({ first: all[0].n, where: linesTxt(all), reason: e.message }); }
      }
      rejected.sort((a, b) => a.first - b.first);
      return finishFeed(meta, matches, rejected.map(({ where, reason }) => ({ where, reason })), nowMs * 1000);
    } catch (e) {
      if (e instanceof FeedError) return fatalResult(e.message);
      throw e;
    }
  }

  /* Modo do Kelly de um mercado: sobre a distribuição Dixon-Coles nas linhas x.25/x.75 de um
   * jogo com modelo e sem kelly_binary_approx (mesa-feed/3); binário em todos os outros casos
   * (nas linhas inteiras/meias o Kelly binário com p sem push já é o ótimo de E[log]). */
  const kellyModeOf = (match, market) => (match.model && isQuarterLine(market.line) && !market.flags.includes('kelly_binary_approx') ? 'distribution' : 'binary');

  /* Distribuição de liquidação de uma seleção pela grelha do modelo do jogo
   * (risk_bankroll/quarter_kelly.py::selection_distribution). */
  function selectionDistribution(model, market, outcomeIndex, sm = null) {
    const grid = sm ?? scoreMatrix(model.lambda_home, model.lambda_away, model.rho, model.max_goals);
    const sel = marketProbabilities(grid, market.market, market.line).selections;
    if (!(outcomeIndex >= 0 && outcomeIndex < sel.length)) throw new QuantError('invalid_distribution', `resultado ${outcomeIndex} fora do mercado ${market.market}`);
    return settlementDistribution(sel[outcomeIndex]);
  }

  /* Oportunidades de um feed validado: cada casa alvo × resultado, com EV pela p_used, o modo do
   * Kelly e, na v3, o contexto do jogo e os sinais de movimento a favor/contra a seleção. */
  function feedOpportunities(feed, minEv) {
    validateMinEv(minEv);
    const out = [];
    for (const m of feed.matches) {
      let grid = null;
      for (const mk of m.markets) {
        const mode = kellyModeOf(m, mk);
        const signals = mk.moves ? mk.moves.signals : [];
        for (const t of mk.targets) {
          t.odds.forEach((o, i) => {
            const p = mk.p_used[i];
            let distribution = null;
            if (mode === 'distribution') {
              grid = grid ?? scoreMatrix(m.model.lambda_home, m.model.lambda_away, m.model.rho, m.model.max_goals);
              distribution = selectionDistribution(m.model, mk, i, grid);
            }
            out.push({
              match: m, market: mk, target: t, outcome: i, odds: o, p, ev: p * o - 1, minOdds: (1 + minEv) / p,
              flags: sortedFlags(mk.flags, t.flags, mk.sharp.flags), modelFlags: m.model ? [...m.model.flags] : [],
              contextFlags: m.context ? [...m.context.flags] : [], movesFlags: mk.moves ? [...mk.moves.flags] : [],
              kellyMode: mode, distribution,
              signalsFor: signals.filter((sg) => sg.outcome === mk.outcomes[i]),
              signalsAgainst: signals.filter((sg) => sg.outcome !== mk.outcomes[i]),
            });
          });
        }
      }
    }
    return out;
  }

  /* ------------------------------------------------- múltiplas (risk_bankroll/multiples.py) */

  /* Posição aberta: { events: [...], rounds: [...], stake_pct, direction } (uma múltipla tem
   * vários jogos/jornadas). P = ∏p, Odd = ∏odd (produtos pela ordem das pernas); α 0,10 e teto
   * de 1 % por múltipla; ρ e tetos de evento/jornada da configuração, aplicados a cada jogo e a
   * cada jornada da múltipla. Uma só casa, jogos e equipas diferentes, sem linhas de quarto. */
  const DEFAULT_MULTIPLE_CONFIG = Object.freeze({ alpha: 0.10, max_stake_pct: 0.01 });
  const MIN_LEGS = 2, MAX_LEGS = 5;

  function validateMultipleConfig(m, cfg) {
    for (const k of ['alpha', 'max_stake_pct']) {
      if (typeof m[k] !== 'number' || !Number.isFinite(m[k])) throw new QuantError('invalid_config', `${k} da múltipla tem de ser um número finito`);
    }
    if (!(m.alpha > 0 && m.alpha <= 1)) throw new QuantError('invalid_config', 'α da múltipla tem de estar em (0, 1]');
    if (!(m.max_stake_pct > 0 && m.max_stake_pct <= 1)) throw new QuantError('invalid_config', 'teto da múltipla tem de estar em (0, 100 %]');
    if (m.max_stake_pct > cfg.max_event_pct) throw new QuantError('invalid_config', 'o teto da múltipla não pode exceder o teto por evento');
    return m;
  }

  function multipleProblem(legs) {
    if (!(legs.length >= MIN_LEGS && legs.length <= MAX_LEGS)) return `uma múltipla tem de ${MIN_LEGS} a ${MAX_LEGS} pernas`;
    if (new Set(legs.map((l) => l.book)).size !== 1) return 'todas as pernas têm de ser da mesma casa (um só boletim)';
    const ids = legs.map((l) => l.match_id);
    if (new Set(ids).size !== ids.length) return 'duas pernas do mesmo jogo não são independentes';
    const teams = legs.flatMap((l) => l.teams);
    if (new Set(teams).size !== teams.length) return 'a mesma equipa em duas pernas não é independente';
    if (legs.some((l) => isQuarterLine(l.line))) return 'linhas de quarto (x,25/x,75) ainda não entram em múltiplas';
    return null;
  }

  function multipleOf(legs) {
    const problem = multipleProblem(legs);
    if (problem !== null) throw new QuantError('invalid_multiple', problem);
    let p = 1, odds = 1;
    for (const l of legs) { p *= validateProb(l.p); odds *= validateOdds([l.odds], 1)[0]; }
    if (!(p > 0 && p < 1)) throw new QuantError('invalid_multiple', `probabilidade combinada fora de (0, 1): ${p}`);
    const raw = p - (1 - p) / (odds - 1);
    return { legs, book: legs[0].book, p, odds, ev: p * odds - 1, kellyFull: raw > 0 ? raw : 0 };
  }

  const uniqueKeys = (xs) => { const out = []; for (const x of xs) if (!out.includes(x)) out.push(x); return out; };

  function roomFor(keys, positions, cap, field) {
    let room = cap;
    for (const key of keys) {
      let used = 0;
      for (const x of positions) if (x[field].includes(key)) used += x.stake_pct;
      const free = cap - used;
      room = Math.min(room, free > 0 ? free : 0);
    }
    return room;
  }

  function sizeMultiple(mult, positions, cfg, mcfg) {
    validateConfig(cfg); validateMultipleConfig(mcfg, cfg);
    const frac = mcfg.alpha * mult.kellyFull;
    if (frac <= 0) return { multiple: mult, kellyFrac: 0, corr: 1, stakePct: 0, adjustments: ['no_edge'] };
    const events = uniqueKeys(mult.legs.map((l) => l.event_id));
    const rounds = uniqueKeys(mult.legs.map((l) => l.round));
    let corr = 1;
    for (const e of events) corr = Math.min(corr, 1 / (1 + positions.filter((x) => x.events.includes(e)).length * cfg.rho_event));
    for (const r of rounds) corr = Math.min(corr, 1 / (1 + positions.filter((x) => x.rounds.includes(r)).length * cfg.rho_round));
    const adj = [];
    if (corr < 1) adj.push('correlation_reduced');
    let s = frac * corr;
    if (s > mcfg.max_stake_pct) { s = mcfg.max_stake_pct; adj.push('capped_bet'); }
    const roomEvent = roomFor(events, positions, cfg.max_event_pct, 'events');
    if (s > roomEvent) { s = roomEvent; adj.push('capped_event'); }
    const roomRound = roomFor(rounds, positions, cfg.max_round_pct, 'rounds');
    if (s > roomRound) { s = roomRound; adj.push('capped_round'); }
    return { multiple: mult, kellyFrac: frac, corr, stakePct: s, adjustments: adj };
  }

  /* Posições vistas por uma aposta simples em (eventId, round): uma múltipla que toca esse
   * jogo/jornada conta lá com a stake inteira; as somas ficam as de uma lista de simples. */
  const projectPositions = (positions, eventId, round) => positions.map((x) => ({
    event_id: x.events.includes(eventId) ? eventId : x.events[0],
    round: x.rounds.includes(round) ? round : x.rounds[0],
    direction: x.direction || '', stake_pct: x.stake_pct,
  }));

  const LEG_RESULTS = Object.freeze(['win', 'loss', 'void']);
  /* P&L de uma múltipla: perde tudo se alguma perna perder; pernas anuladas saem do produto. */
  function settleMultiple(stake, legOdds, results) {
    if (legOdds.length !== results.length || !legOdds.length) throw new QuantError('invalid_multiple', 'uma odd e um resultado por perna');
    for (const r of results) if (!LEG_RESULTS.includes(r)) throw new QuantError('invalid_multiple', `resultado de perna inválido: ${r}`);
    if (results.includes('loss')) return -stake;
    let odds = 1;
    legOdds.forEach((o, i) => { if (results[i] === 'win') odds *= validateOdds([o], 1)[0]; });
    return stake * (odds - 1);
  }

  const expectedLogGrowth = (p, odds, s) => p * Math.log1p(s * (odds - 1)) + (1 - p) * Math.log1p(-s);

  /* ------------------------------------------------- Oportunidades do Dia (opportunities.py) */

  const MINUS = '−';
  const AUTO_POOL = 12, AUTO_KEEP = 10, AUTO_SIZES = Object.freeze([2, 3]);
  const formatLine = (v) => String(Math.abs(v)).replace('.', ',');
  const signedLine = (v) => (v === 0 ? '0' : (v > 0 ? '+' : MINUS) + formatLine(v));

  function selectionLabel(match, market, i) {
    if (market.market === '1X2') return [`${match.home} vence`, 'Empate', `${match.away} vence`][i];
    const line = market.line ?? 0;
    if (market.market === 'OU') return `${['Mais', 'Menos'][i]} de ${formatLine(line)} golos`;
    return i === 0 ? `${match.home} ${signedLine(line)} (AH)` : `${match.away} ${signedLine(-line)} (AH)`;
  }

  function marketLabel(market) {
    if (market.market === '1X2') return 'Resultado final (1X2)';
    const line = market.line ?? 0;
    return market.market === 'OU' ? `Total de golos ${formatLine(line)}` : `Handicap asiático ${signedLine(line)}`;
  }

  const CONFIDENCE_LOW = Object.freeze([
    [['stale', 'provider_stale'], 'Odds possivelmente desatualizadas'],
    [['clock_skew'], 'Relógio da fonte adiantado'],
    [['devig_fallback_multiplicative', 'devig_solver_failed', 'non_positive_margin'], 'Margem da referência calculada por recurso'],
  ]);
  const CONFIDENCE_MEDIUM = Object.freeze([
    [['lineup_unconfirmed', 'player_data_missing', 'context_window_incomplete', 'travel_unknown'], 'Contexto incompleto'],
    [['model_missing', 'model_fallback_previous', 'model_fallback_prior', 'model_not_converged', 'insufficient_history'], 'Modelo de recurso ou histórico curto'],
    [['blend_market_only'], 'Probabilidade só do mercado (modelo sem peso)'],
  ]);
  const SIGNAL_AGAINST = 'Mercado afiado a mexer contra esta aposta';
  const NO_CONTEXT = 'Sem dados de contexto (onzes, lesões, fadiga)';

  function confidenceOf(match, market, i, quote) {
    const flags = new Set([...market.flags, ...quote.flags, ...market.sharp.flags,
      ...(match.model ? match.model.flags : []), ...(match.context ? match.context.flags : []), ...(market.moves ? market.moves.flags : [])]);
    const hit = (group) => group.some((f) => flags.has(f));
    const low = CONFIDENCE_LOW.filter(([g]) => hit(g)).map(([, t]) => t);
    const signals = market.moves ? market.moves.signals : [];
    if (signals.some((s) => s.outcome !== market.outcomes[i])) low.push(SIGNAL_AGAINST);
    const medium = match.context ? [] : [NO_CONTEXT];
    for (const [g, t] of CONFIDENCE_MEDIUM) if (hit(g)) medium.push(t);
    return { level: low.length ? 'baixa' : medium.length ? 'media' : 'alta', reasons: [...low, ...medium] };
  }

  function bestQuote(quotes, i) {
    let best = null;
    for (const q of quotes) {
      if (best === null || q.odds[i] > best.odds[i] || (q.odds[i] === best.odds[i] && cmpCodePoints(q.book, best.book) < 0)) best = q;
    }
    return best;
  }

  function cmpOrder(a, b) {
    return cmpCodePoints(a.match_id, b.match_id) || cmpCodePoints(a.market, b.market)
      || ((a.line ?? -1e9) - (b.line ?? -1e9)) || (a.outcome_index - b.outcome_index);
  }
  const byDesc = (key, tie) => (a, b) => (a[key] !== b[key] ? (a[key] > b[key] ? -1 : 1) : tie(a, b));

  function preferencesOf(prefs) {
    const cfg = validateConfig({ ...DEFAULT_CONFIG, ...(prefs.cfg || {}) });
    const mcfg = validateMultipleConfig({ ...DEFAULT_MULTIPLE_CONFIG, ...(prefs.mcfg || {}) }, cfg);
    return { books: prefs.books || [], minEv: validateMinEv(prefs.min_ev ?? 0.02), cfg, mcfg };
  }

  /* Cartões do dia de um feed validado. eventKey(match) → { event_id, round } (as chaves das
   * apostas registadas); positions = posições abertas (simples e múltiplas). */
  function recommend(feed, prefs, positions, eventKey) {
    const { books, minEv, cfg } = preferencesOf(prefs);
    const mine = new Set(books);
    const withBook = [], minOddsCards = [];
    for (const m of feed.matches) {
      const { event_id: eventId, round } = eventKey(m);
      const openHere = projectPositions(positions, eventId, round);
      let grid = null;
      for (const mk of m.markets) {
        const mode = kellyModeOf(m, mk);
        mk.outcomes.forEach((outcome, i) => {
          const bestAll = bestQuote(mk.targets, i);
          if (bestAll === null) return;
          const p = mk.p_used[i];
          const refOdds = bestAll.odds[i];
          const refEv = p * refOdds - 1;
          const bestMine = bestQuote(mk.targets.filter((t) => !mine.size || mine.has(t.book)), i);
          const useBook = bestMine !== null && p * bestMine.odds[i] - 1 >= minEv;
          if (!useBook && refEv < minEv) return;
          const quote = useBook ? bestMine : bestAll;
          const conf = confidenceOf(m, mk, i, quote);
          const base = {
            match_id: m.match_id, competition: m.competition, home: m.home, away: m.away, kickoff_utc: m.kickoff_utc,
            event_id: eventId, round, market: mk.market, line: mk.line, outcome_index: i, outcome,
            selection: selectionLabel(m, mk, i), market_label: marketLabel(mk), mode: 'min_odds',
            book: null, odds: null, p_used: p, p_implied: null, edge: null, ev: null, min_odds: minValueOdds(p, minEv),
            stake_pct: 0, kelly_mode: mode, adjustments: [], growth: 0, confidence: conf.level, reasons: conf.reasons,
            ref_book: bestAll.book, ref_odds: refOdds, ref_ev: refEv, match: m, marketObj: mk,
          };
          if (!useBook) { minOddsCards.push(base); return; }
          const odds = bestMine.odds[i];
          const cand = { p, odds, event_id: eventId, round, direction: '' };
          let decision, stake, growth;
          if (mode === 'distribution') {
            grid = grid ?? scoreMatrix(m.model.lambda_home, m.model.lambda_away, m.model.rho, m.model.max_goals);
            const dist = selectionDistribution(m.model, mk, i, grid);
            decision = sizeNewBetDist(cand, dist, openHere, cfg);
            stake = finalStake(decision, minEv);
            growth = logGrowth(tiltDistribution(dist, p), odds, stake);
          } else {
            decision = sizeNewBet(cand, openHere, cfg);
            stake = finalStake(decision, minEv);
            growth = expectedLogGrowth(p, odds, stake);
          }
          const implied = 1 / odds;
          withBook.push({ ...base, mode: 'book', book: bestMine.book, odds, p_implied: implied, edge: p - implied,
            ev: decision.ev, stake_pct: stake, adjustments: [...decision.adjustments], growth, decision });
        });
      }
    }
    withBook.sort(byDesc('growth', cmpOrder));
    minOddsCards.sort(byDesc('ref_ev', cmpOrder));
    return [...withBook, ...minOddsCards];
  }

  /* Melhor seleção +EV de cada jogo na casa (sem quartos), as AUTO_POOL de maior EV. */
  function bookLegs(feed, book, minEv, eventKey) {
    const picks = [];
    for (const m of feed.matches) {
      const { event_id: eventId, round } = eventKey(m);
      let best = null;
      for (const mk of m.markets) {
        if (isQuarterLine(mk.line)) continue;
        const q = mk.targets.find((t) => t.book === book);
        if (!q) continue;
        mk.outcomes.forEach((_, i) => {
          const p = mk.p_used[i], odds = q.odds[i], ev = p * odds - 1;
          if (ev < minEv || (best !== null && ev <= best.ev)) return;
          best = { ev, label: selectionLabel(m, mk, i), leg: { match_id: m.match_id, event_id: eventId, round, teams: [m.home, m.away], book, line: mk.line, p, odds, outcome: mk.outcomes[i], market: mk.market, match: m } };
        });
      }
      if (best !== null) picks.push(best);
    }
    picks.sort((a, b) => (a.ev !== b.ev ? (a.ev > b.ev ? -1 : 1) : cmpCodePoints(a.leg.match_id, b.leg.match_id)));
    return picks.slice(0, AUTO_POOL);
  }

  function combinations(xs, k, start = 0, acc = [], out = []) {
    if (acc.length === k) { out.push(acc.slice()); return out; }
    for (let i = start; i < xs.length; i++) { acc.push(xs[i]); combinations(xs, k, i + 1, acc, out); acc.pop(); }
    return out;
  }

  function cmpMultiple(a, b) {
    const x = [a.decision.multiple.book, ...a.decision.multiple.legs.map((l) => l.match_id)];
    const y = [b.decision.multiple.book, ...b.decision.multiple.legs.map((l) => l.match_id)];
    for (let i = 0; i < Math.min(x.length, y.length); i++) { const d = cmpCodePoints(x[i], y[i]); if (d) return d; }
    return x.length - y.length;
  }

  /* Duplas e triplas sugeridas (as AUTO_KEEP melhores de cada tamanho, por E[log]). */
  function autoMultiples(feed, prefs, positions, eventKey) {
    const { books, minEv, cfg, mcfg } = preferencesOf(prefs);
    const all = new Set();
    for (const m of feed.matches) for (const mk of m.markets) for (const t of mk.targets) all.add(t.book);
    const list = [...(books.length ? new Set(books) : all)].sort(cmpCodePoints);
    const found = Object.fromEntries(AUTO_SIZES.map((s) => [s, []]));
    for (const book of list) {
      const pool = bookLegs(feed, book, minEv, eventKey);
      for (const size of AUTO_SIZES) {
        for (const combo of combinations(pool, size)) {
          const legs = combo.map((c) => c.leg);
          if (multipleProblem(legs) !== null) continue;
          const mult = multipleOf(legs);
          if (mult.ev < minEv) continue;
          const decision = sizeMultiple(mult, positions, cfg, mcfg);
          if (decision.stakePct <= 0) continue;
          found[size].push({ decision, growth: expectedLogGrowth(mult.p, mult.odds, decision.stakePct), selections: combo.map((c) => c.label) });
        }
      }
    }
    return AUTO_SIZES.flatMap((s) => found[s].sort(byDesc('growth', cmpMultiple)).slice(0, AUTO_KEEP));
  }

  const api = {
    FLAG, DEFAULT_CONFIG, RESULTS, QuantError, devig, validateOdds, validateConfig,
    expectedValue, fullKelly, correlationFactor, sizeNewBet, settle, clv,
    brier, logLoss, ece, blockBootstrapMean, rng,
    validateMinEv, minValueOdds, finalStake, binaryOutcome, calibrationCounts,
    QUALITY_FLAGS, sortedFlags, migrateBet,
    FEED_VERSION, FEED_VERSION_2, FEED_VERSION_3, FEED_VERSIONS, FEED_CSV_COLUMNS, FEED_CSV_COLUMNS_V2,
    FEED_CSV_COLUMNS_V3, FeedError, CONTEXT_VERSION, MOVES_VERSION,
    parseUtcMicros, parseCsv, parseFeedJson, parseFeedCsv, validateFeedMarket, validateFeedMatch,
    validateMatchContext, validateMarketMoves, adjustedLambdas,
    feedOpportunities, poissonPmf, scoreMatrix, marketProbabilities, logPool, isQuarterLine,
    modelInconsistency, kellyModeOf, selectionDistribution,
    BISECTION_STEPS, settlementDistribution, tiltDistribution, logGrowthSlope, logGrowth,
    kellyDistribution, applyRiskLimits, sizeNewBetDist,
    DEFAULT_MULTIPLE_CONFIG, MIN_LEGS, MAX_LEGS, validateMultipleConfig, multipleProblem, multipleOf,
    sizeMultiple, projectPositions, expectedLogGrowth, LEG_RESULTS, settleMultiple, AUTO_POOL, AUTO_KEEP, AUTO_SIZES,
    formatLine, signedLine, selectionLabel, marketLabel, confidenceOf, recommend, autoMultiples,
  };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.Quant = Object.freeze(api);
})(typeof globalThis !== 'undefined' ? globalThis : this);
