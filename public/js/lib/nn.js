// A tiny neural network that really trains in the browser. Used by the tuning, autoencoder and GAN labs.
export function rng(seed = 1) { let a = seed >>> 0; const r = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; r.n = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r()); return r; }
const sg = (z) => 1 / (1 + Math.exp(-z));
export const ACT = {
  linear: { f: (z) => z, d: () => 1 },
  step: { f: (z) => (z >= 0 ? 1 : 0), d: () => 0 },
  sigmoid: { f: sg, d: (z) => { const a = sg(z); return a * (1 - a); } },
  tanh: { f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0) },
  leaky: { f: (z) => (z > 0 ? z : 0.1 * z), d: (z) => (z > 0 ? 1 : 0.1) },
  elu: { f: (z) => (z > 0 ? z : Math.exp(z) - 1), d: (z) => (z > 0 ? 1 : Math.exp(z)) },
  gelu: { f: (z) => z * phi(z), d: (z) => phi(z) + z * Math.exp((-z * z) / 2) * 0.3989422804 },
};
function phi(x) { const t = 1 / (1 + 0.2316419 * Math.abs(x)), d = 0.3989422804 * Math.exp((-x * x) / 2), p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x >= 0 ? 1 - p : p; }
export const softmax = (z) => { const m = Math.max(...z), e = z.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };

const INIT = {
  zeros: () => () => 0, small: (i, o, r) => () => 0.01 * r.n(), large: (i, o, r) => () => 3 * r.n(), uniform: (i, o, r) => () => r() * 2 - 1, normal: (i, o, r) => () => r.n(),
  xavier: (i, o, r) => { const a = Math.sqrt(6 / (i + o)); return () => (r() * 2 - 1) * a; }, he: (i, o, r) => { const a = Math.sqrt(2 / i); return () => a * r.n(); }, lecun: (i, o, r) => { const a = Math.sqrt(1 / i); return () => a * r.n(); },
};
export class MLP {
  constructor(sizes, { hidden = 'tanh', out = 'sigmoid', init = 'xavier', seed = 1, r = rng(seed) } = {}) {
    this.sizes = sizes; this.n = sizes.length - 1; this.r = r; this.act = Array.from({ length: this.n }, (_, l) => (l === this.n - 1 ? out : hidden));
    this.W = []; this.b = []; this.gW = []; this.gb = [];
    for (let l = 0; l < this.n; l++) { const [i, o] = [sizes[l], sizes[l + 1]], g = INIT[init](i, o, r); this.W.push(Float64Array.from({ length: i * o }, g)); this.b.push(new Float64Array(o)); this.gW.push(new Float64Array(i * o)); this.gb.push(new Float64Array(o)); }
  }
  /** X: flat Float64Array, m rows. Returns flat output. */
  forward(X, m, drop = 0) {
    this.m = m; this.A = [X]; this.Z = []; this.M = [];
    for (let l = 0; l < this.n; l++) {
      const i = this.sizes[l], o = this.sizes[l + 1], W = this.W[l], b = this.b[l], A = this.A[l], Z = new Float64Array(m * o), H = new Float64Array(m * o), f = ACT[this.act[l]].f, D = drop && l < this.n - 1 ? new Float64Array(m * o) : null;
      for (let q = 0; q < m; q++) for (let k = 0; k < o; k++) { let v = b[k]; for (let j = 0; j < i; j++) v += W[k * i + j] * A[q * i + j]; Z[q * o + k] = v; let a = f(v); if (D) { const keep = this.r() < drop ? 0 : 1 / (1 - drop); D[q * o + k] = keep; a *= keep; } H[q * o + k] = a; }
      this.Z.push(Z); this.A.push(H); this.M.push(D);
    }
    return this.A[this.n];
  }
  /** dZ = dLoss/dz at the output layer (already averaged). Fills gW, gb; returns dLoss/dInput. */
  backward(dZ) {
    const m = this.m; let d = dZ;
    for (let l = this.n - 1; l >= 0; l--) {
      const i = this.sizes[l], o = this.sizes[l + 1], W = this.W[l], A = this.A[l], gW = this.gW[l].fill(0), gb = this.gb[l].fill(0), nd = new Float64Array(m * i);
      for (let q = 0; q < m; q++) for (let k = 0; k < o; k++) { const e = d[q * o + k]; if (e === 0) continue; gb[k] += e; for (let j = 0; j < i; j++) { gW[k * i + j] += e * A[q * i + j]; nd[q * i + j] += e * W[k * i + j]; } }
      if (l > 0) { const df = ACT[this.act[l - 1]].d, Z = this.Z[l - 1], M = this.M[l - 1]; for (let q = 0; q < nd.length; q++) nd[q] *= df(Z[q]) * (M ? M[q] : 1); }
      d = nd;
    }
    return d;
  }
  gradNorms() { return this.gW.map((g) => Math.sqrt(g.reduce((a, b) => a + b * b, 0) / g.length)); }
}
export class Opt {
  constructor(net, type = 'sgd', lr = 0.1, { l2 = 0, b1 = 0.9, b2 = 0.999 } = {}) { Object.assign(this, { net, type, lr, l2, b1, b2, t: 0 }); this.s = [...net.W, ...net.b].map((p) => [new Float64Array(p.length), new Float64Array(p.length)]); }
  step() {
    this.t++; const n = this.net, P = [...n.W, ...n.b], G = [...n.gW, ...n.gb];
    P.forEach((p, k) => { const g = G[k], [m, v] = this.s[k], wd = k < n.W.length ? this.l2 : 0; for (let i = 0; i < p.length; i++) p[i] -= upd(this, g[i] + wd * p[i], m, v, i); });
  }
}
export function upd(o, g, m, v, i) { // same formulas as the Unit 2 slides
  const { type, lr, b1, b2, t } = o;
  if (type === 'momentum') { m[i] = b1 * m[i] + (1 - b1) * g; return lr * m[i]; }
  if (type === 'adagrad') { v[i] += g * g; return (lr * g) / Math.sqrt(v[i] + 1e-8); }
  if (type === 'rmsprop') { v[i] = 0.9 * v[i] + 0.1 * g * g; return (lr * g) / Math.sqrt(v[i] + 1e-8); }
  if (type === 'adam') { m[i] = b1 * m[i] + (1 - b1) * g; v[i] = b2 * v[i] + (1 - b2) * g * g; return (lr * (m[i] / (1 - b1 ** t))) / (Math.sqrt(v[i] / (1 - b2 ** t)) + 1e-8); }
  return lr * g;
}
