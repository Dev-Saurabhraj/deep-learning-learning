import katex from 'katex';

// ---------- elements ----------
export function h(sel, props, ...kids) {
  const [tag, ...cls] = sel.split('.');
  const el = document.createElement(tag || 'div');
  if (cls.length) el.className = cls.join(' ');
  if (props && (props.nodeType || typeof props !== 'object' || Array.isArray(props))) { kids.unshift(props); props = null; }
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k === 'html') el.innerHTML = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  el.append(...kids.flat(9).filter((x) => x != null && x !== false));
  return el;
}
const NS = 'http://www.w3.org/2000/svg';
export function s(tag, props = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v); else el.setAttribute(k, v);
  }
  el.append(...kids.flat(9).filter((x) => x != null));
  return el;
}
export const set = (el, props) => { for (const k in props) el.setAttribute(k, props[k]); return el; };

export const tex = (str, block = false) => h('span', { html: katex.renderToString(str, { displayMode: block, throwOnError: false, strict: false }) });
export const texHTML = (str, block) => katex.renderToString(str, { displayMode: block, throwOnError: false, strict: false });
// "plain text with $math$ and **bold**"
export function rich(str) {
  const el = h('span');
  str.split(/(\$[^$]+\$|\*\*[^*]+\*\*)/).forEach((p) => {
    if (p.startsWith('$') && p.length > 1) el.append(tex(p.slice(1, -1)));
    else if (p.startsWith('**')) el.append(h('b', p.slice(2, -2)));
    else el.append(p);
  });
  return el;
}

// ---------- controls ----------
let uid = 0;
export const f2 = (v) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(1) : (+v).toFixed(2)).replace('-', '−');
export const f4 = (v) => (!isFinite(v) ? 'too big' : Math.abs(v) >= 1e5 || (v !== 0 && Math.abs(v) < 5e-5) ? v.toExponential(2) : (+v).toFixed(4)).replace('-', '−');

export function slider(label, { min, max, step = 0.01, value, fmt = f2, log = false }, cb = () => {}) {
  const id = 'c' + ++uid;
  const to = (v) => (log ? Math.log10(v) : v), from = (v) => (log ? 10 ** v : +v);
  const out = h('output', { for: id }, fmt(value));
  const inp = h('input', { id, type: 'range', min: to(min), max: to(max), step: log ? 0.01 : step, value: to(value), 'aria-valuetext': fmt(value) });
  const el = h('div.ctl.range', h('label', { for: id }, typeof label === 'string' ? rich(label) : label), out, inp);
  let cur = value;
  inp.addEventListener('input', () => { cur = from(inp.value); out.textContent = fmt(cur); inp.setAttribute('aria-valuetext', fmt(cur)); cb(cur); });
  el.get = () => cur;
  el.set = (v) => { cur = v; inp.value = to(v); out.textContent = fmt(v); };
  return el;
}
export function seg(label, opts, value, cb = () => {}) {
  const box = h('div.seg', { role: 'group', 'aria-label': label || 'Choose' });
  let cur = value;
  const paint = () => [...box.children].forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === String(cur))));
  opts.forEach(([v, t]) => box.append(h('button', { type: 'button', 'data-v': v, onclick: () => { cur = v; paint(); cb(v); } }, t)));
  paint();
  const el = h('div.ctl', label ? h('span.cl', label) : null, box);
  el.get = () => cur; el.set = (v) => { cur = v; paint(); };
  return el;
}
export function drop(label, opts, value, cb = () => {}) {
  const id = 'c' + ++uid;
  const sel = h('select', { id, onchange: () => cb(sel.value) }, opts.map(([v, t]) => h('option', { value: v }, t)));
  sel.value = value;
  const el = h('div.ctl', h('label', { for: id }, label), sel);
  el.get = () => sel.value; el.set = (v) => { sel.value = v; };
  return el;
}
export function check(label, value, cb = () => {}) {
  const inp = h('input', { type: 'checkbox', onchange: () => cb(inp.checked) });
  inp.checked = value;
  const el = h('label.ctl.check', inp, h('span', rich(label)));
  el.get = () => inp.checked; el.set = (v) => { inp.checked = v; };
  return el;
}
export function num(label, value, cb = () => {}, step = 0.05) {
  const inp = h('input', { type: 'number', step, value, 'aria-label': typeof label === 'string' ? label.replace(/[$_{}\\]/g, '') : 'value', oninput: () => { if (inp.value !== '' && isFinite(inp.value)) cb(+inp.value); } });
  const el = h('label.num', label ? rich(label) : null, inp);
  el.get = () => +inp.value; el.set = (v) => { inp.value = +(+v).toFixed(4); };
  return el;
}
export const btn = (text, cb, cls = '') => h('button.btn' + (cls ? '.' + cls : ''), { type: 'button', onclick: cb }, text);
export const row = (...k) => h('div.row', ...k);

export function stats(defs) {
  const cells = {};
  const el = h('dl.stats', Object.entries(defs).map(([k, label]) => h('div', h('dt', rich(label)), (cells[k] = h('dd', '–')))));
  el.set = (o) => { for (const k in o) if (cells[k]) cells[k].textContent = o[k]; };
  return el;
}
// honest badge: is this lab really computing, or only illustrating?
export const badge = (kind, text) => h('p.badge.' + kind, h('b', kind === 'real' ? 'Really computed. ' : 'Illustration. '), text);

export function layout(root, { stage, side, below }) {
  root.append(h('div.lab-grid', h('div.lab-stage', stage), side ? h('div.lab-side', side) : null), ...(below ? [h('div.lab-below', below)] : []));
  if (!side) root.firstChild.classList.add('wide');
}

// ---------- lifetime: everything a lab starts is stopped when you leave the page ----------
export function life(root) {
  const ends = []; let seen = true, dead = false;
  const io = new IntersectionObserver((e) => { seen = e[e.length - 1].isIntersecting; }, { rootMargin: '120px' });
  io.observe(root); ends.push(() => io.disconnect());
  const L = {
    end() { dead = true; ends.splice(0).forEach((f) => f()); },
    add(f) { ends.push(f); return f; },
    on(t, e, f, o) { t.addEventListener(e, f, o); ends.push(() => t.removeEventListener(e, f, o)); },
    raf(fn) {
      let id, last = performance.now();
      const tick = (t) => { if (dead) return; id = requestAnimationFrame(tick); const dt = Math.min(0.05, (t - last) / 1000); last = t; if (seen) fn(dt, t / 1000); };
      id = requestAnimationFrame(tick); ends.push(() => cancelAnimationFrame(id));
    },
    theme(fn) { const g = () => requestAnimationFrame(fn); L.on(window, 'dl-theme', g); },
  };
  return L;
}
export const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- step player: play, pause, one step at a time ----------
export function player(L, { count, onStep, ms = 1600, loop = false, label = 'Step' }) {
  let i = 0, playing = false, acc = 0, n = count, speed = 1;
  const bar = h('input', { type: 'range', min: 0, max: n - 1, value: 0, 'aria-label': label, oninput: () => { pause(); go(+bar.value); } });
  const txt = h('span.pl-n');
  const playB = btn('Play', () => (playing ? pause() : play()), 'main');
  const el = h('div.player', playB, btn('Back', () => { pause(); go(i - 1); }), btn('Next', () => { pause(); go(i + 1); }), bar, txt,
    h('label.speed', 'Speed ', h('select', { onchange: (e) => { speed = +e.target.value; } }, [['0.5', 'slow'], ['1', 'normal'], ['2.5', 'fast']].map(([v, t]) => h('option', { value: v, selected: v === '1' }, t)))));
  function go(k) { i = Math.max(0, Math.min(n - 1, k)); bar.value = i; txt.textContent = `${label} ${i + 1} of ${n}`; acc = 0; onStep(i); }
  function play() { if (i >= n - 1) go(0); playing = true; playB.textContent = 'Pause'; }
  function pause() { playing = false; playB.textContent = 'Play'; }
  L.raf((dt) => { if (!playing) return; acc += dt * 1000 * speed; if (acc >= ms) { if (i >= n - 1) { if (loop) go(0); else pause(); } else go(i + 1); } });
  return Object.assign(el, { go, play, pause, get i() { return i; }, at: () => i, progress: () => (playing ? Math.min(1, acc / ms) : 1), isPlaying: () => playing, setCount(c) { n = c; bar.max = n - 1; go(Math.min(i, n - 1)); } });
}

// ---------- colours ----------
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export function colors() {
  const c = {}; ['ink', 'soft', 'line', 'panel', 'page', 'fwd', 'bwd', 'pos', 'neg', 'u1', 'u2', 'u3', 'u4', 'u5', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'mark'].forEach((k) => { c[k] = css('--' + k); });
  return c;
}
const V = [[68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141], [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37]];
export function viridis(t) {
  t = Math.max(0, Math.min(1, isFinite(t) ? t : 1)) * (V.length - 1);
  const i = Math.min(V.length - 2, Math.floor(t)), f = t - i;
  return V[i].map((a, k) => Math.round(a + (V[i + 1][k] - a) * f));
}
export const vir = (t) => `rgb(${viridis(t).join(',')})`;
export function diverge(t, dark) { // −1 red … +1 blue
  const m = dark ? [42, 24, 58] : [247, 245, 250], e = t < 0 ? [214, 36, 110] : [31, 120, 209];
  const a = Math.min(1, Math.abs(t)); return m.map((x, i) => Math.round(x + (e[i] - x) * a));
}
export const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; };

// ---------- tables ----------
export function matrix(data, { fmt = f2, color, hi, onedit, cls = '', head, side } = {}) {
  const dark = isDark();
  return h('table.mat' + (cls ? '.' + cls : ''),
    head ? h('tr', side ? h('th') : null, head.map((t) => h('th', t))) : null,
    data.map((r, i) => h('tr', side ? h('th', side[i]) : null, r.map((v, j) => {
      const td = h('td', { style: color ? { background: `rgb(${color(v, i, j)})`, color: lum(color(v, i, j)) > 140 ? '#240a38' : '#fff' } : {} });
      if (hi && hi(i, j)) td.classList.add('hi');
      if (onedit) td.append(h('input', { type: 'number', value: v, step: 1, 'aria-label': `row ${i + 1} column ${j + 1}`, oninput: (e) => { if (e.target.value !== '') onedit(i, j, +e.target.value); } }));
      else td.textContent = v == null ? '' : fmt(v);
      return td;
    }))));
}
export const lum = ([r, g, b]) => 0.3 * r + 0.59 * g + 0.11 * b;
