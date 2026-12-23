import { rng, MLP, Opt } from '../lib/nn.js';
export function make(kind, n, noise, seed) { // returns {X, Y} in roughly [-1.5, 1.5]²
  const r = rng(seed), X = new Float64Array(n * 2), Y = new Float64Array(n);
  for (let i = 0; i < n; i++) { const c = i % 2; let x, y; const t = r();
    if (kind === 'moons') { const a = Math.PI * t; x = c ? 1 - Math.cos(a) : Math.cos(a); y = c ? 0.5 - Math.sin(a) : Math.sin(a); x = (x - 0.5) * 0.9; y = (y - 0.25) * 1.3; }
    else if (kind === 'circles') { const a = 2 * Math.PI * t, R = c ? 0.45 : 1.1; x = R * Math.cos(a); y = R * Math.sin(a); }
    else if (kind === 'xor') { x = (0.25 + r() * 0.95) * (r() < 0.5 ? -1 : 1); y = (0.25 + r() * 0.95) * Math.sign(x) * (c ? 1 : -1); }
    else { const a = 3.4 * Math.PI * t * 0.75, R = 0.12 + t * 1.2; x = R * Math.cos(a + c * Math.PI); y = R * Math.sin(a + c * Math.PI); }
    X[2 * i] = x + r.n() * noise; X[2 * i + 1] = y + r.n() * noise; Y[i] = c; }
  return { X, Y, n };
}
export const PRE = {
  good: { n: 'Good fit', data: 'moons', noise: 0.18, train: 200, layers: 2, units: 8, act: 'tanh', init: 'xavier', opt: 'adam', lr: 0.01, batch: 32, epochs: 150, drop: 0, l2: 0 },
  under: { n: 'Underfitting', data: 'circles', noise: 0.12, train: 200, layers: 1, units: 1, act: 'tanh', init: 'xavier', opt: 'adam', lr: 0.01, batch: 32, epochs: 150, drop: 0, l2: 0 },
  over: { n: 'Overfitting', data: 'moons', noise: 0.38, train: 40, layers: 3, units: 24, act: 'relu', init: 'he', opt: 'adam', lr: 0.01, batch: 16, epochs: 400, drop: 0, l2: 0 },
  high: { n: 'Learning rate too high', data: 'moons', noise: 0.18, train: 200, layers: 2, units: 8, act: 'tanh', init: 'xavier', opt: 'sgd', lr: 12, batch: 32, epochs: 150, drop: 0, l2: 0 },
  low: { n: 'Learning rate too low', data: 'moons', noise: 0.18, train: 200, layers: 2, units: 8, act: 'tanh', init: 'xavier', opt: 'sgd', lr: 0.001, batch: 32, epochs: 150, drop: 0, l2: 0 },
  vanish: { n: 'Vanishing gradients', data: 'moons', noise: 0.18, train: 200, layers: 6, units: 8, act: 'sigmoid', init: 'xavier', opt: 'sgd', lr: 0.3, batch: 32, epochs: 150, drop: 0, l2: 0 },
  explode: { n: 'Exploding gradients', data: 'moons', noise: 0.18, train: 200, layers: 6, units: 8, act: 'relu', init: 'large', opt: 'sgd', lr: 0.05, batch: 32, epochs: 150, drop: 0, l2: 0 },
};
export const xent = (z, y) => Math.max(z, 0) - z * y + Math.log1p(Math.exp(-Math.abs(z))); // binary cross-entropy from the raw score
export class Trainer {
  constructor(h, seed = 1) { this.h = h; this.r = rng(seed + 99); this.tr = make(h.data, h.train, h.noise, seed); this.va = make(h.data, 300, h.noise, seed + 1000); this.net = new MLP([2, ...Array(h.layers).fill(h.units), 1], { hidden: h.act, out: 'sigmoid', init: h.init, seed }); this.opt = new Opt(this.net, h.opt, h.lr, { l2: h.l2 }); this.ep = 0; this.log = []; this.norms = null; this.record(); }
  eval(D) { this.net.forward(D.X, D.n); const Z = this.net.Z.at(-1); let l = 0, ok = 0; for (let i = 0; i < D.n; i++) { l += xent(Z[i], D.Y[i]); ok += Z[i] > 0 === D.Y[i] > 0.5; } return [l / D.n, ok / D.n]; }
  record() { const a = this.eval(this.tr), b = this.eval(this.va); this.log.push({ e: this.ep, tl: a[0], ta: a[1], vl: b[0], va: b[1] }); }
  epoch() { const { X, Y, n } = this.tr, B = Math.min(n, this.h.batch), id = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(this.r() * (i + 1)); [id[i], id[j]] = [id[j], id[i]]; }
    for (let s = 0; s < n; s += B) { const m = Math.min(B, n - s), x = new Float64Array(m * 2), d = new Float64Array(m); for (let q = 0; q < m; q++) { x[2 * q] = X[2 * id[s + q]]; x[2 * q + 1] = X[2 * id[s + q] + 1]; } const p = this.net.forward(x, m, this.h.drop); for (let q = 0; q < m; q++) d[q] = (p[q] - Y[id[s + q]]) / m; this.net.backward(d); if (!this.norms) this.first = this.net.gradNorms(); this.norms = this.net.gradNorms(); this.opt.step(); }
    this.ep++; this.record(); }
}
