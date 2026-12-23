import { THREE, stage3d, surface, trail, ball, clear, C3, label } from '../lib/stage3d.js';
import { viridis } from '../lib/ui.js';
import { grid } from '../lib/plot.js';
const gs = (x, y, a, b, s) => Math.exp(-((x - a) ** 2 + (y - b) ** 2) / s);
/** Loss landscapes. Each has a loss f(x, y); the gradient is measured numerically. */
export const SURF = {
  bowl: { name: 'Round bowl', f: (x, y) => 0.5 * (x * x + y * y), r: 3, start: [-2.6, 2.2], say: 'One lowest point. Every downhill step leads to it.' },
  ravine: { name: 'Narrow ravine', f: (x, y) => 0.5 * (0.12 * x * x + 2.4 * y * y), r: 3, start: [-2.7, 1.4], say: 'Steep one way, nearly flat the other. Plain gradient descent zig-zags here.' },
  valleys: { name: 'Two valleys', f: (x, y) => 2.55 + 0.12 * (x * x + y * y) - 1.7 * gs(x, y, 1.6, 1, 0.9) - 2.7 * gs(x, y, -1.4, -1.2, 1.2) + 0.9 * gs(x, y, 0.2, -0.1, 0.5), r: 3, start: [2.6, 2.3], say: 'The deep valley is the global minimum. The shallow one is a local minimum, and the ball can get stuck in it.' },
  saddle: { name: 'Saddle', f: (x, y) => 0.78 + 0.5 * x * x - 0.5 * y * y + 0.08 * y ** 4, r: 2.6, start: [-2.2, 0.02], say: 'The middle goes up one way and down the other. The gradient there is almost zero, so the ball slows down.' },
};
export const grad = (f, x, y, e = 1e-4) => [(f(x + e, y) - f(x - e, y)) / (2 * e), (f(x, y + e) - f(x, y - e)) / (2 * e)];

/** 3D surface + helpers shared by the hero, the gradient descent lab and the optimizer race. */
export function terrain(L, opts = {}) {
  const S = stage3d(L, { height: 400, cam: [5.4, 5.6, 6.8], target: [0, 0.6, 0], aria: '3D loss surface', ...opts }), size = 6, H = 2.6; let cur, f;
  const T = { S, size };
  T.set = (fn, xr, yr, pow = 0.6) => {
    if (cur) { clear(cur); S.scene.remove(cur); } f = fn; T.xr = xr; T.yr = yr; const g = (T.grid = grid(fn, xr, yr, 80)); T.pow = pow;
    T.tone = (v) => Math.max(0, Math.min(1.25, (v - g.min) / (g.max - g.min || 1))) ** pow; T.map = (t) => viridis(Math.max(0, t) ** pow);
    T.levels = Array.from({ length: 13 }, (_, i) => g.min + (g.max - g.min) * ((i + 0.6) / 13.5) ** (1 / pow));
    cur = surface(fn, xr, yr, (v) => T.tone(v) * H, { size, tone: T.tone }); S.scene.add(cur); T.mesh = cur.mesh;
  };
  T.pos = (x, y, lift = 0.1) => { const u = (x - T.xr[0]) / (T.xr[1] - T.xr[0]), v = (y - T.yr[0]) / (T.yr[1] - T.yr[0]), U = Math.max(-0.05, Math.min(1.05, u)), W = Math.max(-0.05, Math.min(1.05, v)); return [(U - 0.5) * size, T.tone(f(T.xr[0] + U * (T.xr[1] - T.xr[0]), T.yr[0] + W * (T.yr[1] - T.yr[0]))) * H + lift, (0.5 - W) * size]; };
  T.pick = (cb) => S.onPick(() => (T.mesh ? [T.mesh] : []), (h) => cb(T.xr[0] + (h.point.x / size + 0.5) * (T.xr[1] - T.xr[0]), T.yr[0] + (0.5 - h.point.z / size) * (T.yr[1] - T.yr[0])));
  T.ball = (color = C3.mark, r = 0.15) => { const b = ball(r, color, { emissive: color, emissiveIntensity: 0.35 }), t = trail(1200, color, 0.03); S.scene.add(b, t); return { b, t, show(v) { b.visible = t.visible = v; }, put(path) { if (!path.length) return; b.position.set(...T.pos(...path[path.length - 1], r * 0.85)); t.put(path.map((p) => T.pos(p[0], p[1], 0.05))); } }; };
  T.inside = (x, y) => isFinite(x) && isFinite(y) && x >= T.xr[0] && x <= T.xr[1] && y >= T.yr[0] && y <= T.yr[1];
  T.axes = (a, b) => { const p = label(a, { size: 0.3 }), q = label(b, { size: 0.3 }); p.position.set(0, -0.35, size / 2 + 0.5); q.position.set(-size / 2 - 0.5, -0.35, 0); S.scene.add(p, q); };
  return T;
}
export { THREE };
