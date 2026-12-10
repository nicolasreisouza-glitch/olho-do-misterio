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
for (const c of fx.kelly) {
  const d = Q.sizeNewBet({ p: c.p, odds: c.o, event_id: 'E', round: 'R', direction: '' }, [], Q.DEFAULT_CONFIG);
  close(d.ev, c.ev, 1e-12, 'ev');
  close(d.kellyFull, c.kf, 1e-12, 'kelly');
  close(d.stakePct, c.stake, 1e-12, 'stake');
  assert.deepEqual([...d.adjustments].sort(), c.adj, `ajustes p=${c.p} o=${c.o}`);
}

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
