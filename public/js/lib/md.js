import { h, texHTML } from './ui.js';
const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
export function inline(t) {
  const keep = []; const hold = (x) => `\u0001${keep.push(x) - 1}\u0002`;
  t = t.replace(/`([^`]+)`/g, (_, c) => hold(`<code>${esc(c)}</code>`)).replace(/\$([^$]+)\$/g, (_, m) => hold(texHTML(m)));
  t = esc(t).replace(/==(.+?)==/g, '<mark>$1</mark>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/(^|[\s(“])\*([^*\s][^*]*)\*/g, '$1<em>$2</em>').replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2">$1</a>');
  return t.replace(/\u0001(\d+)\u0002/g, (_, i) => keep[i]);
}
const BOX = { idea: 'Simple idea', like: 'Think of it like this', exam: 'Write this in the exam', trap: 'Common mistake', fix: 'Check your notes', extra: 'Added, not in your files', work: 'Worked example' };
/** Renders the notes format to elements. mountLab(id, el) is called for every {{lab:id}}. */
export function render(src, mountLab) {
  const out = h('div.prose'), L = src.replace(/\r/g, '').split('\n'); let i = 0;
  const add = (html) => out.insertAdjacentHTML('beforeend', html);
  while (i < L.length) {
    const l = L[i]; let m;
    if (!l.trim()) { i++; continue; }
    if (l.startsWith('```')) { const b = []; const lang = l.slice(3).trim(); i++; while (i < L.length && !L[i].startsWith('```')) b.push(L[i++]); i++; add(`<pre tabindex="0" data-lang="${lang}"><code>${esc(b.join('\n'))}</code></pre>`); continue; }
    if (l.startsWith('$$')) { let b = l.slice(2); while (!b.trimEnd().endsWith('$$')) b += '\n' + L[++i]; i++; add(`<div class="eq" tabindex="0">${texHTML(b.trimEnd().slice(0, -2), true)}</div>`); continue; }
    if ((m = l.match(/^:::(\w+)\s*(.*)/))) { const b = []; let d = 1; i++; while (i < L.length) { if (/^:::\w/.test(L[i])) d++; else if (L[i].trim() === ':::' && !--d) break; b.push(L[i++]); } i++; const k = m[1], t = m[2] || BOX[k] || ''; const inner = render(b.join('\n'), mountLab); inner.className = 'box-in'; out.append(k === 'answer' ? h('details.answer', h('summary', { html: inline(m[2] || 'Show the answer') }), inner) : h('aside.box.' + k, h('p.box-t', { html: inline(t) }), inner)); continue; }
    if ((m = l.match(/^\{\{lab:([\w-]+)\s*(.*?)\}\}/))) { const el = h('div.lab-slot'); out.append(el); mountLab?.(m[1], el, m[2]); i++; continue; }
    if ((m = l.match(/^\{\{flow:(.*)\}\}/))) { out.append(h('ol.flow', { tabindex: 0 }, m[1].split('|').map((x) => { const [a, b] = x.split('~'); return h('li', h('span', { html: inline(a.trim()) }), b ? h('small', { html: inline(b.trim()) }) : null); }))); i++; continue; }
    if ((m = l.match(/^(#{3,4})\s+(.*)/))) { const n = m[1].length - 1; add(`<h${n} id="${m[2].toLowerCase().replace(/\$[^$]*\$/g, '').replace(/[^a-z0-9]+/g, '-')}">${inline(m[2])}</h${n}>`); i++; continue; }
    if (l.startsWith('|')) { const r = []; while (i < L.length && L[i].startsWith('|')) r.push(L[i++]); const cells = (x) => x.trim().slice(1, -1).split('|').map((c) => inline(c.trim())); const [hd, , ...bd] = r; add(`<div class="tw" tabindex="0"><table><thead><tr>${cells(hd).map((c) => `<th>${c}</th>`).join('')}</tr></thead><tbody>${bd.map((x) => `<tr>${cells(x).map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`); continue; }
    if (/^(\s*)([-*]|\d+\.)\s/.test(l)) {
      const read = (ind) => { const ord = /^\s*\d+\./.test(L[i]); let o = ord ? '<ol>' : '<ul>'; while (i < L.length) { const q = L[i].match(/^(\s*)([-*]|\d+\.)\s+(.*)/); if (!q || q[1].length < ind) break; if (q[1].length > ind) { o = o.replace(/<\/li>$/, '') + read(q[1].length) + '</li>'; continue; } o += `<li>${inline(q[3])}</li>`; i++; } return o + (ord ? '</ol>' : '</ul>'); };
      add(read(l.match(/^\s*/)[0].length)); continue;
    }
    const p = []; while (i < L.length && L[i].trim() && !/^(```|\$\$|:::|\{\{|#{3,4}\s|\||\s*([-*]|\d+\.)\s)/.test(L[i])) p.push(L[i++]); if (!p.length) p.push(L[i++]); add(`<p>${inline(p.join(' '))}</p>`);
  }
  return out;
}
export function parseUnit(src, n) {
  const [head, ...parts] = src.replace(/\r/g, '').split(/^## /m); const u = { n, title: head.match(/^# (.*)/m)[1], intro: head.replace(/^# .*/m, '').trim(), topics: [] };
  for (const p of parts) {
    const nl = p.indexOf('\n'), [id, title] = p.slice(0, nl).split('|').map((x) => x.trim()); let body = p.slice(nl + 1); const t = { id, title, unit: n, source: '', cards: [], quiz: [] };
    body = body.replace(/^@source (.*)$/m, (_, x) => { t.source = x; return ''; });
    const q = body.split(/^@quiz\s*$/m); let c = q[0].split(/^@cards\s*$/m); t.body = c[0].trim();
    (c[1] || '').split('\n').forEach((x) => { const k = x.indexOf('::'); if (k > 0) t.cards.push({ q: x.slice(0, k).trim(), a: x.slice(k + 2).trim(), t }); });
    let cur; (q[1] || '').split('\n').forEach((x) => { if (x.startsWith('? ')) t.quiz.push((cur = { q: x.slice(2), o: [], why: '', t })); else if (/^[+-] /.test(x)) cur.o.push([x.slice(2), x[0] === '+']); else if (x.startsWith('> ')) cur.why = x.slice(2); });
    u.topics.push(t);
  }
  return u;
}
