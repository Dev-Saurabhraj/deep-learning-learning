import { h, life } from './lib/ui.js';
import { render, parseUnit, inline } from './lib/md.js';
import { LABS } from './labs/index.js';
import { hero } from './hero.js';

const $ = (id) => document.getElementById(id), main = $('main'), side = $('side');
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem('dl-' + k)) ?? d; } catch { return d; } }, set(k, v) { try { localStorage.setItem('dl-' + k, JSON.stringify(v)); } catch { /* private window */ } } };
const names = ['unit1', 'unit2', 'unit3', 'unit4', 'unit5', 'practice'];
let units = [], ends = [], done = new Set(store.get('done', []));
const all = () => units.flatMap((u) => u.topics);
const link = (t) => `#/u${t.unit}/${t.id}`;
const unitName = (n) => (n === 6 ? 'Exam practice' : `Unit ${n}`);

function mount(id, el, opts) {
  const lab = LABS[id]; if (!lab) { el.append(h('p.err', `Lab “${id}” is missing.`)); return; }
  const body = h('div.lab-body', h('p.loading', 'Loading the lab…'));
  el.classList.add('lab'); el.append(h('header.lab-h', h('h3', lab.title), h('p', lab.say)), body);
  const L = life(el); let dead = false; ends.push(() => { dead = true; L.end(); });
  const io = new IntersectionObserver(async (e) => { // start a lab only when it is close to the screen
    if (!e.some((x) => x.isIntersecting)) return; io.disconnect();
    try { const mod = await import(`./labs/${lab.file}.js`); if (dead) return; body.replaceChildren(); mod[lab.fn || 'default'](body, L, opts); } catch (err) { console.error(err); body.replaceChildren(h('p.err', `This lab could not start: ${err.message}. Reload the page to try again.`)); }
  }, { rootMargin: '500px' });
  io.observe(el); ends.push(() => io.disconnect());
}

function drawTop() {
  const inp = h('input', { type: 'search', placeholder: 'Search notes, for example “dropout”', 'aria-label': 'Search notes', autocomplete: 'off' }), res = h('div.results', { hidden: true });
  const search = () => {
    const w = inp.value.trim().toLowerCase(); res.hidden = w.length < 2; if (res.hidden) return;
    const hits = all().map((t) => { const T = t.title.toLowerCase(), b = t.body.toLowerCase(); let k = T.includes(w) ? 50 : 0; k += Math.min(20, b.split(w).length - 1); return [k, t]; }).filter((x) => x[0]).sort((a, b) => b[0] - a[0]).slice(0, 8);
    const labs = Object.entries(LABS).filter(([, l]) => (l.title + l.say).toLowerCase().includes(w)).slice(0, 4);
    res.replaceChildren(...(hits.length || labs.length ? [...hits.map(([, t]) => h('a', { href: link(t) }, h('b', t.title), h('small', unitName(t.unit)))), ...labs.map(([id, l]) => h('a', { href: '#/lab/' + id }, h('b', l.title), h('small', 'Lab')))] : [h('p', `Nothing found for “${inp.value}”. Try a shorter word.`)]));
  };
  inp.addEventListener('input', search); inp.addEventListener('focus', search); addEventListener('click', (e) => { if (!e.target.closest('.search')) res.hidden = true; }); inp.addEventListener('keydown', (e) => { if (e.key === 'Escape') { res.hidden = true; inp.blur(); } if (e.key === 'Enter') { const a = res.querySelector('a'); if (a) { location.hash = a.getAttribute('href'); res.hidden = true; } } });
  addEventListener('keydown', (e) => { if (e.key === '/' && !e.target.closest('input,textarea,select')) { e.preventDefault(); inp.focus(); } });
  const theme = h('button.icon', { type: 'button', 'aria-label': 'Switch light and dark', onclick: () => { const r = document.documentElement, dark = r.dataset.theme ? r.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches; r.dataset.theme = dark ? 'light' : 'dark'; try { localStorage.setItem('dl-theme', r.dataset.theme); } catch { /* ok */ } dispatchEvent(new Event('dl-theme')); } }, '◐');
  $('top').append(h('button.icon.menu', { type: 'button', 'aria-label': 'Open topic list', onclick: () => document.body.classList.toggle('nav-open') }, '☰'), h('a.brand', { href: '#/' }, 'Deep Learning'), h('div.search', inp, res), h('nav.tools', { 'aria-label': 'Study tools' }, [['#/labs', 'Labs'], ['#/cards', 'Flash cards'], ['#/quiz', 'Quiz'], ['#/u6', 'Exam']].map(([a, t]) => h('a', { href: a }, t))), theme);
}
function drawSide(un, tid) {
  side.replaceChildren(h('div.side-tools', [['#/labs', 'Labs'], ['#/cards', 'Flash cards'], ['#/quiz', 'Quiz'], ['#/u6', 'Exam']].map(([a, t]) => h('a.btn', { href: a }, t))), ...units.map((u) => {
    const d = u.topics.filter((t) => done.has(u.n + t.id)).length;
    return h('details.unit.k' + u.n, { open: u.n === un }, h('summary', h('i.chip', u.n === 6 ? '✎' : u.n), h('span', u.title), h('small', `${d}/${u.topics.length}`)), h('ol', u.topics.map((t) => h('li', h('a' + (done.has(u.n + t.id) ? '.done' : ''), { href: link(t), 'aria-current': u.n === un && t.id === tid ? 'page' : null }, t.title)))));
  }));
  side.querySelector('[aria-current]')?.scrollIntoView({ block: 'nearest' });
}

// ---------- pages ----------
const bestLabs = ['gd', 'nn3d', 'backprop', 'tuning', 'cnn3d', 'gan', 'transformer3d', 'attention'];
function home() {
  const slot = h('div.hero-3d');
  main.append(h('section.hero', h('div.hero-t', h('h1', 'Learn deep learning by moving things'), h('p', 'Click anywhere on the hill. The ball rolls down by gradient descent, the same way a neural network learns.'), h('p.hero-a', h('a.btn.main', { href: '#/u1' }, 'Start with Unit 1'), h('a.btn', { href: '#/labs' }, 'Open the labs'))), slot),
    h('section.home', h('h2', 'The five units'), h('ol.units', units.slice(0, 5).map((u) => { const d = u.topics.filter((t) => done.has(u.n + t.id)).length; return h('li.k' + u.n, h('a', { href: '#/u' + u.n }, h('i.chip', u.n), h('div', h('h3', u.title), h('p', { html: inline(u.intro) }), h('small', d ? `${d} of ${u.topics.length} topics read` : `${u.topics.length} topics, ${u.topics.reduce((a, t) => a + t.cards.length, 0)} flash cards`)))); })),
      h('h2', 'Labs to try first'), h('ul.lablist', bestLabs.filter((k) => LABS[k]).map(labItem)),
      h('h2', 'Before the exam'), h('ul.lablist', [['#/cards', 'Flash cards', 'Cards you miss come back sooner.'], ['#/quiz', 'Quiz', 'Short questions with the reason for each answer.'], ['#/u6', 'Exam practice', 'Model answers for the sample paper, the 25-question bank and the mock numericals.']].map(([a, t, p]) => h('li', h('a', { href: a }, h('b', t), h('span', p)))))));
  const L = life(slot); ends.push(L.end); hero(slot, L);
}
const labItem = (id) => h('li', h('a', { href: '#/lab/' + id }, h('b', LABS[id].title), h('span', LABS[id].say)));
function labsPage() {
  main.append(h('div.page', h('h1', 'Labs'), h('p.lead', 'Every lab runs in your browser. A green note means the numbers are really computed or trained as you watch. A yellow note means it is only a picture of the idea.'), units.slice(0, 5).map((u) => h('section.k' + u.n, h('h2', h('i.chip', u.n), ' ', u.title), h('ul.lablist', Object.keys(LABS).filter((k) => LABS[k].unit === u.n).map(labItem))))));
}
function labPage(id) {
  if (!LABS[id]) return lost(); const el = h('div.lab-slot'), t = all().find((x) => x.body.includes(`{{lab:${id}`));
  main.append(h('div.page', h('p.crumb', h('a', { href: '#/labs' }, 'All labs'), t ? [' / ', h('a', { href: link(t) }, 'Read the notes: ' + t.title)] : null), el)); mount(id, el, '');
}
function unitPage(u) {
  main.append(h('div.page.k' + u.n, h('h1', h('i.chip.big', u.n === 6 ? '✎' : u.n), ' ', u.title), h('p.lead', { html: inline(u.intro) }), h('ol.toc', u.topics.map((t) => h('li' + (done.has(u.n + t.id) ? '.done' : ''), h('a', { href: link(t) }, t.title)))), u.n < 6 ? h('p.row', h('a.btn', { href: '#/cards/' + u.n }, `Flash cards for Unit ${u.n}`), h('a.btn', { href: '#/quiz/' + u.n }, `Quiz for Unit ${u.n}`)) : null));
}
function topicPage(u, t) {
  const L = all(), i = L.indexOf(t), key = u.n + t.id, pg = h('article.page.k' + u.n);
  pg.append(h('p.crumb', h('a', { href: '#/u' + u.n }, u.n === 6 ? 'Exam practice' : `Unit ${u.n}: ${u.title}`)), h('h1', t.title), render(t.body, mount));
  if (t.cards.length) pg.append(h('section', h('h2', 'Flash cards for this topic'), deck(t.cards, true)));
  if (t.quiz.length) pg.append(h('section', h('h2', 'Check yourself'), quizList(t.quiz)));
  const mark = h('button.btn.main', { type: 'button', onclick: () => { if (done.has(key)) done.delete(key); else done.add(key); store.set('done', [...done]); paint(); drawSide(u.n, t.id); } }), paint = () => { mark.textContent = done.has(key) ? 'Read ✓ (click to undo)' : 'Mark as read'; }; paint();
  pg.append(h('footer.end', mark, t.source ? h('p.src', 'From your files: ' + t.source) : null, h('nav.pn', { 'aria-label': 'Next and previous topic' }, L[i - 1] ? h('a', { href: link(L[i - 1]) }, h('small', 'Previous'), L[i - 1].title) : h('span'), L[i + 1] ? h('a.nx', { href: link(L[i + 1]) }, h('small', 'Next'), L[i + 1].title) : null)));
  main.append(pg);
}
const shuffle = (a) => { a = [...a]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const ckey = (c) => c.t.unit + c.t.id + '|' + c.q;
function deck(cards, small) {
  const box = store.get('box', {}); let list = small ? [...cards] : shuffle(cards).sort((a, b) => (box[ckey(a)] || 0) - (box[ckey(b)] || 0)), i = 0, open = false;
  const el = h('div.deck' + (small ? '.small' : ''), { tabindex: 0, 'aria-label': 'Flash cards. Space to flip, left and right arrows to move.' });
  const move = (d) => { i = (i + d + list.length) % list.length; open = false; draw(); };
  const flip = () => { open = !open; card.classList.toggle('open', open); acts.hidden = !open; card.setAttribute('aria-label', open ? 'Answer shown' : 'Show the answer'); };
  let card, acts;
  const rate = (ok) => { const k = ckey(list[i]); box[k] = ok ? Math.min(5, (box[k] || 0) + 1) : 0; store.set('box', box); if (!ok) list.splice(Math.min(list.length, i + 4), 0, list[i]); move(1); };
  function draw() {
    const c = list[i], known = cards.filter((x) => (box[ckey(x)] || 0) > 0).length;
    acts = h('div.row', { hidden: true }, h('button.btn', { type: 'button', onclick: () => rate(false) }, 'Show me again'), h('button.btn.main', { type: 'button', onclick: () => rate(true) }, 'I knew it'));
    card = h('button.card.k' + c.t.unit, { type: 'button', onclick: flip }, h('span.face', h('span', { html: inline(c.q) })), h('span.face.back', h('span', { html: inline(c.a) })));
    el.replaceChildren(card, h('div.deck-f', h('button.btn', { type: 'button', onclick: () => move(-1) }, 'Back'), h('span', `Card ${i + 1} of ${list.length}. ${known} of ${cards.length} known.`), acts, h('button.btn', { type: 'button', onclick: () => move(1) }, 'Next')), small ? '' : h('p.src', 'From ', h('a', { href: link(c.t) }, c.t.title)));
  }
  el.addEventListener('keydown', (e) => { if (e.key === ' ' && !e.target.closest('.deck-f')) { e.preventDefault(); flip(); } if (e.key === 'ArrowRight') { move(1); el.focus(); } if (e.key === 'ArrowLeft') { move(-1); el.focus(); } });
  draw(); return el;
}
function quizList(qs, onScore) {
  let right = 0, ans = 0; const score = h('p.score', { 'aria-live': 'polite' });
  const el = h('ol.quiz', qs.map((q) => { const why = h('p.why', { hidden: true, html: inline(q.why) }), li = h('li', h('p.qq', { html: inline(q.q) }), h('div.opts', shuffle(q.o).map(([t, ok]) => h('button', { type: 'button', 'data-ok': ok ? 1 : null, html: inline(t), onclick: (e) => { if (li.dataset.a) return; li.dataset.a = 1; ans++; if (ok) right++; e.currentTarget.classList.add(ok ? 'right' : 'wrong'); li.querySelector('[data-ok]').classList.add('right'); why.hidden = false; why.prepend(h('b', ok ? 'Correct. ' : 'Not this one. ')); score.textContent = `${right} right out of ${ans} answered.`; onScore?.(right, ans); } }))), why); return li; }));
  return h('div', el, score);
}
const picker = (base, cur) => h('p.row', [['', 'All units'], ...units.slice(0, 5).map((u) => [u.n, 'Unit ' + u.n])].map(([n, t]) => h('a.btn' + (String(cur) === String(n) ? '.main' : ''), { href: base + (n ? '/' + n : '') }, t)));
function cardsPage(n = '') { const c = units.filter((u) => (n ? u.n === +n : u.n < 6)).flatMap((u) => u.topics.flatMap((t) => t.cards)); main.append(h('div.page', h('h1', 'Flash cards'), h('p.lead', 'Press Space to flip. Use the arrow keys to move. Cards you miss come back after a few turns.'), picker('#/cards', n), deck(c))); }
function quizPage(n = '') { const q = shuffle(units.filter((u) => (n ? u.n === +n : u.n < 6)).flatMap((u) => u.topics.flatMap((t) => t.quiz))).slice(0, 15); main.append(h('div.page', h('h1', 'Quiz'), h('p.lead', `${q.length} questions, mixed. Reload the page for a new set.`), picker('#/quiz', n), quizList(q))); }
function lost() { main.append(h('div.page', h('h1', 'This page does not exist'), h('p', 'The link may be old. ', h('a', { href: '#/' }, 'Go to the start page'), ' or pick a topic from the list.'))); }

function route() {
  ends.splice(0).forEach((f) => f()); main.replaceChildren(); document.body.classList.remove('nav-open');
  const [a = '', b, c] = location.hash.replace(/^#\/?/, '').split('/'); const un = a.match(/^u(\d)$/)?.[1], u = units.find((x) => x.n === +un), t = u?.topics.find((x) => x.id === b);
  document.body.classList.toggle('is-home', !a);
  if (!a) home(); else if (u && b && t) topicPage(u, t); else if (u && !b) unitPage(u); else if (a === 'labs') labsPage(); else if (a === 'lab') labPage(b); else if (a === 'cards') cardsPage(b); else if (a === 'quiz') quizPage(b); else lost();
  drawSide(u?.n, b); document.title = (t?.title || u?.title || (a === 'lab' && LABS[b]?.title) || { labs: 'Labs', cards: 'Flash cards', quiz: 'Quiz' }[a] || 'Start') + ' | Deep Learning notes';
  scrollTo(0, 0); if (route.ran) main.focus({ preventScroll: true }); route.ran = true;
}
try {
  const src = await Promise.all(names.map((n) => fetch(`./content/${n}.md`).then((r) => { if (!r.ok) throw new Error(n + '.md was not found'); return r.text(); })));
  units = src.map((x, i) => parseUnit(x, i + 1)); drawTop(); addEventListener('hashchange', route); await document.fonts?.ready; route(); window.__units = units;
} catch (e) { console.error(e); main.append(h('p.err', 'The notes could not load: ' + e.message + '. Check that the server is still running, then reload.')); }
