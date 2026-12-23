import { h, colors, viridis, f2 } from './ui.js';

const nice = (a, b, n = 6) => {
  const r = (b - a) / n || 1, p = 10 ** Math.floor(Math.log10(r)), m = r / p;
  const st = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(a / st) * st; v <= b + st * 1e-6; v += st) out.push(Math.abs(v) < st * 1e-6 ? 0 : v);
  return out;
};
const tick = (v) => (v !== 0 && (Math.abs(v) < 0.01 || Math.abs(v) >= 1e4) ? v.toExponential(0) : String(+v.toFixed(3))).replace('-', '−');

/** Small canvas chart: lines, dots, heat map, contours, drag. */
export class Plot {
  constructor(L, { height = 260, xlabel = '', ylabel = '', x = [0, 1], y = [0, 1], aria = 'Chart', square = false, bare = false } = {}) {
    Object.assign(this, { height, xlabel, ylabel, x, y, square, bare });
    this.cv = h('canvas', { role: 'img', 'aria-label': aria });
    this.tip = h('div.plot-tip', { hidden: true });
    this.leg = h('div.legend');
    this.el = h('figure.plot', this.leg, h('div.plot-box', this.cv, this.tip));
    this.data = null;
    const ro = new ResizeObserver(() => this.paint()); ro.observe(this.cv.parentNode); L.add(() => ro.disconnect()); L.theme(() => this.paint());
    const at = (e) => { const r = this.cv.getBoundingClientRect(); return [this.ix(e.clientX - r.left), this.iy(e.clientY - r.top)]; };
    this.cv.addEventListener('pointermove', (e) => {
      if (this.drag && this.down) { this.drag(...at(e), 'move'); return; }
      const l = this.data?.lines?.filter((q) => q.hover !== false && q.pts.length); if (!l?.length || e.pointerType === 'touch') return;
      const [x0] = at(e); if (x0 < this.x[0] || x0 > this.x[1]) { this.tip.hidden = true; return; }
      const near = l.map((q) => [q, q.pts.reduce((a, b) => (Math.abs(b[0] - x0) < Math.abs(a[0] - x0) ? b : a))]);
      this.tip.replaceChildren(h('b', `${xlabel || 'x'} ${tick(+near[0][1][0].toPrecision(3))}`), ...near.slice(0, 6).map(([q, p]) => h('div', h('i', { style: { background: q.color } }), `${q.label || ''} ${f2(p[1])}`)));
      this.tip.hidden = false; const px = this.px(x0); this.tip.style.left = (px > this.w * 0.6 ? px - this.tip.offsetWidth - 12 : px + 12) + 'px';
    });
    this.cv.addEventListener('pointerleave', () => { this.tip.hidden = true; });
    this.cv.addEventListener('pointerdown', (e) => { if (this.drag) { this.down = true; this.cv.setPointerCapture(e.pointerId); this.drag(...at(e), 'down'); } });
    this.cv.addEventListener('pointerup', (e) => { if (this.down) { this.down = false; this.drag?.(...at(e), 'up'); } });
  }
  onDrag(f) { this.drag = f; this.cv.style.touchAction = 'none'; this.cv.style.cursor = 'crosshair'; return this; }
  px(v) { return this.L + ((v - this.x[0]) / (this.x[1] - this.x[0])) * this.pw; }
  py(v) { return this.T + (1 - (v - this.y[0]) / (this.y[1] - this.y[0])) * this.ph; }
  ix(p) { return this.x[0] + ((p - this.L) / this.pw) * (this.x[1] - this.x[0]); }
  iy(p) { return this.y[0] + (1 - (p - this.T) / this.ph) * (this.y[1] - this.y[0]); }
  render(d) {
    this.data = d; if (d.x) this.x = d.x; if (d.y) this.y = d.y;
    const items = [...(d.lines || []), ...(d.dots || [])].filter((q) => q.label && q.legend !== false), key = items.map((q) => q.label + q.color).join();
    if (key !== this.key) { this.key = key; this.leg.replaceChildren(...(items.length > 1 ? items.map((q) => h('span', h('i', { style: { background: q.color } }), q.label)) : [])); }
    this.paint();
  }
  paint() {
    const d = this.data, box = this.cv.parentNode; if (!d || !box.clientWidth) return;
    const c = colors(), w = box.clientWidth, H = this.square ? Math.min(w, this.height) : this.height, dpr = Math.min(2, devicePixelRatio || 1);
    if (this.cv.width !== Math.round(w * dpr) || this.cv.height !== Math.round(H * dpr)) { this.cv.width = Math.round(w * dpr); this.cv.height = Math.round(H * dpr); this.cv.style.height = H + 'px'; }
    const g = this.cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, H);
    this.w = w; const b = this.bare; this.L = b ? 1 : 46; this.T = b ? 1 : 8; this.pw = w - this.L - (b ? 1 : 10); this.ph = H - this.T - (b ? 1 : this.xlabel ? 38 : 24);
    if (this.square) { const m = Math.min(this.pw, this.ph); if (!b) this.L += (this.pw - m) / 2; else this.L = (w - m) / 2; this.pw = this.ph = m; }
    g.font = '12px "Atkinson Hyperlegible", sans-serif'; g.lineJoin = 'round'; g.lineCap = 'round';
    if (d.heat) this.drawHeat(g, d.heat);
    if (!b) {
      g.fillStyle = c.soft; g.strokeStyle = c.line; g.lineWidth = 1;
      for (const v of nice(...this.x, w < 420 ? 4 : 7)) { const p = this.px(v); if (!d.heat) { g.beginPath(); g.moveTo(p, this.T); g.lineTo(p, this.T + this.ph); g.stroke(); } g.textAlign = 'center'; g.textBaseline = 'top'; g.fillText(tick(v), p, this.T + this.ph + 6); }
      for (const v of nice(...this.y, 5)) { const p = this.py(v); if (!d.heat) { g.beginPath(); g.moveTo(this.L, p); g.lineTo(this.L + this.pw, p); g.stroke(); } g.textAlign = 'right'; g.textBaseline = 'middle'; g.fillText(d.ylog ? tick(10 ** v) : tick(v), this.L - 6, p); }
      if (!d.heat) { g.strokeStyle = c.soft; if (this.y[0] < 0 && this.y[1] > 0) { g.beginPath(); g.moveTo(this.L, this.py(0)); g.lineTo(this.L + this.pw, this.py(0)); g.stroke(); } if (this.x[0] < 0 && this.x[1] > 0) { g.beginPath(); g.moveTo(this.px(0), this.T); g.lineTo(this.px(0), this.T + this.ph); g.stroke(); } }
      if (this.xlabel) { g.textAlign = 'center'; g.textBaseline = 'bottom'; g.fillText(this.xlabel, this.L + this.pw / 2, H - 1); }
      if (this.ylabel) { g.save(); g.translate(Math.max(10, this.L - 36), this.T + this.ph / 2); g.rotate(-Math.PI / 2); g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(this.ylabel, 0, 0); g.restore(); }
    }
    g.save(); g.beginPath(); g.rect(this.L, this.T, this.pw, this.ph); g.clip();
    for (const a of d.areas || []) { g.fillStyle = a.color; g.globalAlpha = a.alpha ?? 0.2; g.beginPath(); a.pts.forEach(([x, y], i) => g[i ? 'lineTo' : 'moveTo'](this.px(x), this.py(y))); g.closePath(); g.fill(); g.globalAlpha = 1; }
    for (const a of d.bars || []) { g.fillStyle = a.color; g.globalAlpha = a.alpha ?? 1; const y0 = this.py(Math.max(0, this.y[0])), y1 = this.py(a.y); g.fillRect(this.px(a.x0), Math.min(y0, y1), Math.max(1, this.px(a.x1) - this.px(a.x0) - 1), Math.abs(y1 - y0)); g.globalAlpha = 1; }
    for (const l of d.lines || []) {
      g.strokeStyle = l.color; g.lineWidth = l.width ?? 2.5; g.setLineDash(l.dash || []); g.globalAlpha = l.alpha ?? 1; g.beginPath(); let pen = false;
      for (const [x, y] of l.pts) { if (!isFinite(y)) { pen = false; continue; } const Y = Math.max(-1e4, Math.min(1e4, this.py(y))); g[pen ? 'lineTo' : 'moveTo'](this.px(x), Y); pen = true; }
      g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
    }
    for (const p of d.dots || []) {
      for (const [x, y] of p.pts || [[p.x, p.y]]) { g.beginPath(); g.arc(this.px(x), this.py(y), p.r ?? 5, 0, 7); g.fillStyle = p.color; g.globalAlpha = p.alpha ?? 1; g.fill(); g.globalAlpha = 1; if (p.ring !== false) { g.lineWidth = 1.5; g.strokeStyle = p.ring || c.panel; g.stroke(); } }
    }
    for (const t of d.texts || []) { g.fillStyle = t.color || c.ink; g.font = `${t.bold ? '700 ' : ''}${t.size || 13}px "Atkinson Hyperlegible", sans-serif`; g.textAlign = t.align || 'left'; g.textBaseline = 'middle'; g.fillText(t.text, this.px(t.x) + (t.dx || 0), this.py(t.y) + (t.dy || 0)); }
    d.custom?.(g, this, c);
    g.restore();
  }
  drawHeat(g, { z, nx, ny, min, max, map = viridis, alpha = 1, levels, version }) {
    if (this.hv !== version || version == null || !this.hc) {
      const cv = this.hc = this.hc || document.createElement('canvas'); cv.width = nx; cv.height = ny; const im = new ImageData(nx, ny);
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { const [r, q, b] = map((z[(ny - 1 - j) * nx + i] - min) / (max - min || 1)), k = (j * nx + i) * 4; im.data[k] = r; im.data[k + 1] = q; im.data[k + 2] = b; im.data[k + 3] = 255; }
      cv.getContext('2d').putImageData(im, 0, 0); this.hv = version;
    }
    g.save(); g.globalAlpha = alpha; g.imageSmoothingEnabled = true; g.drawImage(this.hc, this.L, this.T, this.pw, this.ph); g.restore();
    if (levels) {
      g.strokeStyle = 'rgba(255,255,255,.45)'; g.lineWidth = 1; g.beginPath();
      const X = (i) => this.L + (i / (nx - 1)) * this.pw, Y = (j) => this.T + (1 - j / (ny - 1)) * this.ph;
      for (const v of levels) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
        const a = z[j * nx + i], b = z[j * nx + i + 1], c = z[(j + 1) * nx + i + 1], d = z[(j + 1) * nx + i], p = [];
        if (a < v !== b < v) p.push([i + (v - a) / (b - a), j]); if (b < v !== c < v) p.push([i + 1, j + (v - b) / (c - b)]);
        if (d < v !== c < v) p.push([i + (v - d) / (c - d), j + 1]); if (a < v !== d < v) p.push([i, j + (v - a) / (d - a)]);
        for (let k = 0; k + 1 < p.length; k += 2) { g.moveTo(X(p[k][0]), Y(p[k][1])); g.lineTo(X(p[k + 1][0]), Y(p[k + 1][1])); }
      }
      g.stroke();
    }
  }
}
export const curve = (f, a, b, n = 240) => Array.from({ length: n + 1 }, (_, i) => { const x = a + ((b - a) * i) / n; return [x, f(x)]; });
export function grid(f, [x0, x1], [y0, y1], n = 70) {
  const z = new Float64Array(n * n); let min = Infinity, max = -Infinity;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const v = f(x0 + ((x1 - x0) * i) / (n - 1), y0 + ((y1 - y0) * j) / (n - 1)); z[j * n + i] = v; if (v < min) min = v; if (v > max) max = v; }
  return { z, nx: n, ny: n, min, max };
}
