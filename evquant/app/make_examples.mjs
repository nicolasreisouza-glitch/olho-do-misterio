// Gera apostas de exemplo (marcadas example:true, esquema v2) com o núcleo quant.js: node make_examples.mjs > ex.json
import { createRequire } from 'node:module';
const Q = createRequire(import.meta.url)('./quant.js');
const L3 = ['Casa', 'Empate', 'Fora'];
const r2 = (x) => Math.round(x * 100) / 100;
const iso = (s) => { const [y, m, d] = s.split('-').map(Number); const t = new Date(Date.UTC(y, m - 1, d)); t.setUTCDate(t.getUTCDate() - ((t.getUTCDay() + 6) % 7) + 3); const j4 = new Date(Date.UTC(t.getUTCFullYear(), 0, 4)); j4.setUTCDate(j4.getUTCDate() - ((j4.getUTCDay() + 6) % 7) + 3); return `${t.getUTCFullYear()}-S${String(1 + Math.round((t - j4) / 604800000)).padStart(2, '0')}`; };
const SPEC = [
  ['2026-11-22', 'Sporting – Famalicão', L3, [1.42, 4.8, 7.4], 0, 0.04, -0.03, 'win', 'Betano'],
  ['2026-11-22', 'Arsenal – Chelsea', ['Over 2,5', 'Under 2,5'], [1.92, 1.96], 0, 0.035, -0.02, 'loss', 'Betclic'],
  ['2026-11-23', 'Braga – Vitória SC', L3, [1.95, 3.5, 4.1], 2, 0.05, -0.04, 'loss', 'Betano'],
  ['2026-11-29', 'Porto – Santa Clara', L3, [1.33, 5.2, 10.0], 0, 0.03, -0.01, 'win', 'Placard'],
  ['2026-11-29', 'Real Sociedad – Betis', ['Over 2,5', 'Under 2,5'], [2.05, 1.83], 1, 0.045, -0.03, 'win', 'Betclic'],
  ['2026-11-30', 'Inter – Lazio', L3, [1.8, 3.7, 4.8], 1, 0.04, 0.06, 'loss', 'Betano'],
  ['2026-12-06', 'Benfica – Braga', L3, [1.72, 3.9, 4.9], 0, 0.035, -0.025, 'win', 'Betano'],
  ['2026-12-06', 'Liverpool – Aston Villa', ['Liverpool −1', 'Aston Villa +1'], [2.02, 1.88], 0, 0.04, -0.03, 'void', 'Betclic'],
  ['2026-12-07', 'Sporting – Porto', L3, [2.25, 3.3, 3.4], 2, 0.05, -0.05, 'loss', 'Placard'],
  ['2026-12-07', 'Bayern – Dortmund', ['Over 3,5', 'Under 3,5'], [2.0, 1.9], 0, 0.03, -0.015, 'win', 'Betano'],
  ['2026-12-13', 'Benfica – Sporting', L3, [2.3, 3.4, 3.25], 0, 0.04, null, null, 'Betano'],
  ['2026-12-14', 'Napoli – Milan', ['Over 2,5', 'Under 2,5'], [2.1, 1.78], 1, 0.035, null, null, 'Betclic'],
];
const cfg = Q.DEFAULT_CONFIG;
let bank = 1000;
const out = [];
SPEC.forEach(([date, event, labels, sharp, sel, edge, shift, result, book], i) => {
  const dv = Q.devig(sharp), p = dv.probabilities[sel], oexec = r2((1 / p) * (1 + edge));
  const round = iso(date), event_id = `${event.toLowerCase()}|${date}`;
  const open = out.filter((b) => b.data.round === round && (b.data.status === 'pending' || b.data.date >= date)).map((b) => ({ event_id: b.data.event_id, round: b.data.round, direction: '', stake_pct: b.data.stake_eur / bank }));
  const s = Q.sizeNewBet({ p, odds: oexec, event_id, round, direction: '' }, open, cfg);
  const stake_eur = r2(s.stakePct * bank);
  const d = {
    v: 1, example: true, created_at: `${date}T10:${String(10 + i).padStart(2, '0')}:00.000Z`, date, event, event_id, round, direction: '',
    kind: labels.length, labels, sel, sharp_odds: sharp, method: dv.methodUsed, param: dv.parameter, p_fair: [...dv.probabilities],
    p_model: p, p_source: 'sharp', odds_exec: oexec, book, ev: s.ev, kelly_full: s.kellyFull, kelly_frac: s.kellyFrac, corr: s.corr,
    stake_pct: s.stakePct, stake_eur, bankroll_at_bet: bank, adjustments: s.adjustments, flags: [...dv.flags],
    status: 'pending', result: null, close_odds: null, p_close: null, clv_odds: null, clv_novig: null, pnl_eur: null, settled_at: null,
  };
  if (shift !== null) {
    const pi = sharp.map((o) => 1 / o), B = pi.reduce((a, x) => a + x, 0);
    const selNew = 1 / (sharp[sel] * (1 + shift)), k = (B - selNew) / (B - pi[sel]);
    const close = pi.map((x, j) => r2(j === sel ? 1 / selNew : 1 / (x * k)));
    const c = Q.clv(oexec, close, sel);
    Object.assign(d, { close_odds: close, p_close: c.pClose, clv_odds: c.clvOdds, clv_novig: c.clvNoVig, status: 'settled', result, pnl_eur: r2(Q.settle(stake_eur, oexec, result)), settled_at: `${date}T22:00:00.000Z` });
    bank += d.pnl_eur;
  }
  // Esquema v2 pela mesma regra da migração (sem inventar hora de início nem de fecho).
  Object.assign(d, Q.migrateBet(d));
  delete d.migrated_from; delete d.flags;
  out.push({ id: `ex-${String(i + 1).padStart(2, '0')}`, data: d });
});
process.stdout.write(JSON.stringify(out));
