import { h, s, slider, seg, drop, btn, row, stats, badge, layout, player, rich, tex, num, f2, f4, viridis, colors, set } from '../lib/ui.js';
import { stage3d, ball, rod, label, clear, C3, THREE } from '../lib/stage3d.js';
import { MLP, ACT, rng } from '../lib/nn.js';
const ACTS = [['tanh', 'Tanh'], ['sigmoid', 'Sigmoid'], ['relu', 'ReLU'], ['leaky', 'Leaky ReLU'], ['elu', 'ELU'], ['gelu', 'GELU'], ['linear', 'None (linear)']];

export default function (root, L) {
  let sizes = [2, 3, 3, 1], hid = 'tanh', out = 'sigmoid', x = [0.6, -0.4], net, sel = { l: 1, k: 0 }, seed = 4, view = '3d', step = 9, only = 'all';
  const S = stage3d(L, { height: 440, cam: [2.2, 2.2, 8.6], aria: '3D neural network. Click a neuron to select it.' }), flat = h('div', { hidden: true, style: { minHeight: '440px' } });
  let nodes = [], edges = [], labs = [], svg = {};
  const nx = (l) => (l - (sizes.length - 1) / 2) * 2.5;
  const P = (l, k) => { const n = sizes[l]; if (n < 5) return [nx(l), (k - (n - 1) / 2) * -1.25, 0]; const c = Math.ceil(n / 2), a = k % c, b = Math.floor(k / c), m = b ? n - c : c; return [nx(l), (a - (m - 1) / 2) * -1.15, b ? 0.85 : -0.85]; };
  const run = () => net.forward(Float64Array.from(x), 1);
  const val = (l, k) => net.A[l][k], bright = (v) => Math.min(1, Math.abs(v));
  function rebuild(keep) {
    if (!keep) net = new MLP(sizes, { hidden: hid, out, init: 'xavier', seed }); while (x.length < sizes[0]) x.push(+(rng(x.length + 3)() * 2 - 1).toFixed(2)); x.length = sizes[0]; run();
    if (sel.l >= sizes.length || sel.k >= sizes[sel.l]) sel = { l: sizes.length - 1, k: 0 };
    clear(S.group); nodes = []; edges = []; labs = [];
    sizes.forEach((n, l) => { for (let k = 0; k < n; k++) { const b = ball(0.33, 0xffffff); b.position.set(...P(l, k)); b.userData = { l, k }; S.group.add(b); nodes.push(b); } const t = label(l === 0 ? 'Input' : l === sizes.length - 1 ? 'Output' : `Hidden ${l}`, { size: 0.3, color: '#cbb8e0' }); t.position.set(nx(l), Math.max(...sizes.map((m) => (m < 5 ? (m - 1) * 0.63 : (Math.ceil(m / 2) - 1) * 0.58))) + 1, 0); S.group.add(t); });
    drawEdges(); inputs.replaceChildren(...x.map((v, i) => slider(`Input $x_${i + 1}$`, { min: -1, max: 1, step: 0.05, value: v }, (q) => { x[i] = q; run(); paint(); }))); layers(); pl.setCount(sizes.length); draw2(); pl.go(sizes.length - 1);
  }
  function drawEdges() {
    edges.forEach((e) => { S.group.remove(e.m, e.p); e.m.geometry.dispose(); e.m.material.dispose(); }); edges = [];
    for (let l = 1; l < sizes.length; l++) for (let k = 0; k < sizes[l]; k++) for (let j = 0; j < sizes[l - 1]; j++) { const w = net.W[l - 1][k * sizes[l - 1] + j], m = rod(P(l - 1, j), P(l, k), Math.min(0.075, 0.012 + Math.abs(w) * 0.03), w >= 0 ? C3.pos : C3.neg, 0.75), p = new THREE.Mesh(new THREE.SphereGeometry(0.075, 10, 8), new THREE.MeshBasicMaterial({ color: C3.mark })); p.visible = false; S.group.add(m, p); edges.push({ m, p, l, k, j, a: new THREE.Vector3(...P(l - 1, j)), b: new THREE.Vector3(...P(l, k)) }); }
  }
  function paint() {
    labs.forEach((t) => { S.group.remove(t); t.material.map.dispose(); t.material.dispose(); }); labs = [];
    nodes.forEach((b) => { const { l, k } = b.userData, on = l <= step, v = val(l, k), q = viridis(0.12 + 0.88 * bright(v)), me = l === sel.l && k === sel.k; b.material.color.setRGB(...(on ? q.map((c) => c / 255) : [0.25, 0.2, 0.32]), THREE.SRGBColorSpace); b.material.emissive.copy(b.material.color); b.material.emissiveIntensity = on ? 0.15 + 0.5 * bright(v) : 0; b.scale.setScalar(me ? 1.28 : 1); b.visible = only === 'all' || +only === l || +only === l + 1 || true; if (on) { const t = label(f2(v), { size: 0.26, color: me ? '#fde725' : '#fff' }); t.position.set(b.position.x, b.position.y + 0.55, b.position.z); S.group.add(t); labs.push(t); } });
    edges.forEach((e) => { const foc = e.l === sel.l && e.k === sel.k, inl = only === 'all' || +only === e.l; e.m.material.opacity = foc ? 1 : inl ? 0.5 : 0.07; });
    info(); draw2();
  }
  S.onPick(() => nodes, (hit) => { sel = { ...hit.object.userData }; paint(); });
  S.onTick((dt, t) => { const q = (t * 0.9) % 1; edges.forEach((e) => { const on = e.l === step && (only === 'all' || +only === e.l); e.p.visible = on; if (on) e.p.position.lerpVectors(e.a, e.b, q); }); });
  // 2D view
  function draw2() {
    if (view !== '2d') return; const W = 760, H = 430, c = colors(), X = (l) => 60 + (l * (W - 120)) / (sizes.length - 1), Y = (l, k) => H / 2 + (k - (sizes[l] - 1) / 2) * Math.min(80, 390 / sizes[l]), g = s('svg', { viewBox: `0 0 ${W} ${H}`, class: 'dia', role: 'img', 'aria-label': '2D neural network diagram' });
    for (let l = 1; l < sizes.length; l++) for (let k = 0; k < sizes[l]; k++) for (let j = 0; j < sizes[l - 1]; j++) { const w = net.W[l - 1][k * sizes[l - 1] + j], f = l === sel.l && k === sel.k; g.append(s('line', { x1: X(l - 1), y1: Y(l - 1, j), x2: X(l), y2: Y(l, k), stroke: w >= 0 ? c.pos : c.neg, 'stroke-width': 1 + Math.min(7, Math.abs(w) * 3), opacity: f ? 1 : l <= step ? 0.45 : 0.15 })); if (f) g.append(s('text', { x: X(l - 1) * 0.62 + X(l) * 0.38, y: Y(l - 1, j) * 0.62 + Y(l, k) * 0.38 - 6, 'text-anchor': 'middle', class: 'b' }, f2(w))); }
    sizes.forEach((n, l) => { for (let k = 0; k < n; k++) { const v = val(l, k), q = viridis(0.12 + 0.88 * bright(v)), on = l <= step; g.append(s('circle', { cx: X(l), cy: Y(l, k), r: 23, fill: on ? `rgb(${q})` : c.line, stroke: l === sel.l && k === sel.k ? c.bwd : c.panel, 'stroke-width': 4, style: 'cursor:pointer', onclick: () => { sel = { l, k }; paint(); } })); if (on) g.append(s('text', { x: X(l), y: Y(l, k) + 5, 'text-anchor': 'middle', style: `pointer-events:none;font-size:13px;font-weight:700;fill:${bright(v) > 0.6 ? '#240a38' : '#fff'}` }, f2(v))); } });
    flat.replaceChildren(g);
  }
  // side panels
  const inputs = h('div.two'), calc = h('div.calc'), lay = h('div'), tell = h('p.say', { 'aria-live': 'polite' });
  function info() {
    const { l, k } = sel; if (l === 0) { calc.replaceChildren(h('p', rich(`**Input neuron ${k + 1}.** It only passes in the value $x_${k + 1} = ${x[k]}$. Click a hidden or output neuron to see its sum and edit its weights.`))); return; }
    const n = sizes[l - 1], W = net.W[l - 1], z = net.Z[l - 1][k], a = val(l, k), nm = ACTS.find((q) => q[0] === net.act[l - 1])?.[1];
    const same = calc.dataset.k === `${l},${k},${sizes}`; calc.dataset.k = `${l},${k},${sizes}`;
    const head = [h('p', h('b', `${l === sizes.length - 1 ? 'Output' : 'Hidden layer ' + l} neuron ${k + 1}`), `. ${bright(a) > 0.5 ? 'This neuron is strongly active.' : 'This neuron is quiet right now.'}`), tex(`z = ${Array.from({ length: n }, (_, j) => `(${f2(W[k * n + j])})(${f2(val(l - 1, j))})`).join('+')} + (${f2(net.b[l - 1][k])}) = ${f4(z)}`.replace(/−/g, '-')), h('br'), tex(`a = \\text{${nm}}(${f4(z)}) = ${f4(a)}`.replace(/−/g, '-'))];
    if (same && calc.contains(document.activeElement)) { calc.querySelector('.eqs').replaceChildren(...head); return; }
    calc.replaceChildren(h('div.eqs', head), h('p.cap', 'Change its weights and bias'), h('div.nums', Array.from({ length: n }, (_, j) => num(`$w_${j + 1}$`, +W[k * n + j].toFixed(2), (v) => { W[k * n + j] = v; run(); drawEdges(); paint(); }, 0.1)), num('$b$', +net.b[l - 1][k].toFixed(2), (v) => { net.b[l - 1][k] = v; run(); paint(); }, 0.1)));
  }
  const cnt = (label, get, st) => h('div.row', h('span', { style: { flex: 1 } }, label), h('button.btn', { type: 'button', 'aria-label': 'Fewer: ' + label, onclick: () => st(-1) }, '−'), h('b', get()), h('button.btn', { type: 'button', 'aria-label': 'More: ' + label, onclick: () => st(1) }, '+'));
  function layers() {
    lay.replaceChildren(cnt('Hidden layers', () => sizes.length - 2, (d) => { if (d > 0 && sizes.length < 7) sizes.splice(-1, 0, 3); if (d < 0 && sizes.length > 2) sizes.splice(-2, 1); rebuild(); }), ...sizes.map((n, l) => cnt(l === 0 ? 'Input neurons' : l === sizes.length - 1 ? 'Output neurons' : `Hidden ${l} neurons`, () => sizes[l], (d) => { sizes[l] = Math.max(1, Math.min(l === 0 || l === sizes.length - 1 ? 4 : 8, sizes[l] + d)); rebuild(); })));
    pick.replaceChildren(seg('Show connections into', [['all', 'All'], ...sizes.slice(1).map((_, i) => [i + 1, i + 2 === sizes.length ? 'Output' : 'H' + (i + 1)])], (only = 'all'), (v) => { only = v; paint(); }));
  }
  const pick = h('div'), pl = player(L, { count: sizes.length, label: 'Layer', ms: 1700, onStep: (i) => { step = i; tell.replaceChildren(rich(i === 0 ? 'The input values enter the network. Nothing is calculated yet.' : `Values move from ${i === 1 ? 'the input layer' : 'hidden layer ' + (i - 1)} along the connections. Each neuron in ${i === sizes.length - 1 ? 'the output layer' : 'hidden layer ' + i} multiplies by its weights, adds its bias, then applies ${i === sizes.length - 1 ? 'its output activation' : 'the activation function'}.`)); paint(); } });
  layout(root, { stage: [badge('real', 'Every number comes from a real forward pass with the weights shown.'), S.el, flat, pl, tell, calc], side: [seg('View', [['3d', '3D'], ['2d', '2D']], '3d', (v) => { view = v; S.el.hidden = v === '2d'; flat.hidden = v === '3d'; paint(); }), inputs, drop('Hidden activation', ACTS, hid, (v) => { hid = v; net.act.fill(v, 0, -1); run(); paint(); }), drop('Output activation', ACTS, out, (v) => { out = v; net.act[net.n - 1] = v; run(); paint(); }), pick, lay, btn('New random weights', () => { seed++; rebuild(); }), h('p.hint', 'Blue connection: positive weight. Pink or red: negative weight. Thicker means a bigger weight. Bright neuron: strong output.')] });
  rebuild(); L.theme(() => draw2());
}
