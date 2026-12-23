import { terrain, SURF, grad } from './labs/terrain.js';
import { calm } from './lib/ui.js';
export function hero(el, L) {
  const wide = innerWidth > 900;
  const T = terrain(L, { bg: null, zoom: false, spin: true, cam: wide ? [6.2, 5, 7.4] : [4.6, 4.4, 5.8], target: wide ? [-2.1, 0.5, 1.2] : [0, -2.4, 0], aria: 'A hilly loss surface. A yellow ball rolls down to the lowest valley.' });
  el.append(T.S.el); if (!T.S.controls.update) return; const s = SURF.valleys; T.set(s.f, [-s.r, s.r], [-s.r, s.r], 0.75); const B = T.ball(0xfde725, 0.17);
  let path = [[0.55, 2.2]], rest = 0, acc = 0, v = [0, 0]; const starts = [[0.55, 2.2], [2.7, -2.4], [-2.6, 2.4], [2.6, 2.4]]; let k = 0;
  const drop = (x, y) => { path = [[x, y]]; v = [0, 0]; rest = 0; };
  T.pick(drop);
  T.S.onTick((dt) => { acc += dt; if (acc < 0.03) return; acc = 0; const [x, y] = path[path.length - 1], g = grad(s.f, x, y); if (Math.hypot(...g) < 0.012 && Math.hypot(...v) < 0.012) { if ((rest += 0.03) > 3.2 && !calm()) drop(...starts[++k % starts.length]); } else { v = [0.8 * v[0] + 0.2 * g[0], 0.8 * v[1] + 0.2 * g[1]]; path.push([x - 0.06 * v[0], y - 0.06 * v[1]]); } B.put(path); });
  B.put(path);
}
