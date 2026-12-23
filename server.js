// Small static server. No framework needed: run `npm start` and open the printed link.
import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const mounts = [
  ['/vendor/three/', path.join(root, 'node_modules/three/')],
  ['/vendor/katex/', path.join(root, 'node_modules/katex/dist/')],
  ['/vendor/recursive/', path.join(root, 'node_modules/@fontsource-variable/recursive/')],
  ['/vendor/atkinson/', path.join(root, 'node_modules/@fontsource/atkinson-hyperlegible/')],
  ['/', path.join(root, 'public/')],
];
const types = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.md': 'text/markdown; charset=utf-8', '.json': 'application/json',
  '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.png': 'image/png',
};

const server = http.createServer(async (req, res) => {
  try {
    let url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (url === '/') url = '/index.html';
    const [prefix, dir] = mounts.find(([p]) => url.startsWith(p));
    const file = path.join(dir, url.slice(prefix.length));
    if (!file.startsWith(dir)) { res.writeHead(403).end('Forbidden'); return; }
    if (!(await stat(file)).isFile()) throw new Error('not a file');
    res.writeHead(200, {
      'Content-Type': types[path.extname(file)] ?? 'application/octet-stream',
      'Cache-Control': prefix === '/' ? 'no-cache' : 'max-age=86400',
    });
    res.end(await readFile(file));
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found');
  }
});

let port = Number(process.env.PORT) || 3000;
server.on('error', (e) => {
  if (e.code === 'EADDRINUSE' && port < 3020) server.listen(++port, '127.0.0.1');
  else throw e;
});
server.on('listening', () => console.log(`\n  Deep Learning notes are open at  http://localhost:${port}\n  Press Ctrl+C to stop.\n`));
server.listen(port, '127.0.0.1');
