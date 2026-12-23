// Makes dist/: a complete static copy of the site that any web host can serve. Run `npm run build`.
import { cp, rm, mkdir, copyFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url)), out = path.join(root, 'dist'), nm = (p) => path.join(root, 'node_modules', p);
await rm(out, { recursive: true, force: true });
await cp(path.join(root, 'public'), out, { recursive: true });
const file = async (from, to) => { const t = path.join(out, 'vendor', to); await mkdir(path.dirname(t), { recursive: true }); await copyFile(nm(from), t); };
const latin = { recursive: true, filter: (s) => !/\.woff2?$/.test(s) || /latin/.test(path.basename(s)) };

await file('three/build/three.module.js', 'three/build/three.module.js');
await file('three/examples/jsm/controls/OrbitControls.js', 'three/examples/jsm/controls/OrbitControls.js');
await file('three/LICENSE', 'three/LICENSE');
await file('katex/dist/katex.mjs', 'katex/katex.mjs');
await file('katex/dist/katex.min.css', 'katex/katex.min.css');
await file('katex/LICENSE', 'katex/LICENSE');
await cp(nm('katex/dist/fonts'), path.join(out, 'vendor/katex/fonts'), { recursive: true });
await file('@fontsource-variable/recursive/full.css', 'recursive/full.css');
await file('@fontsource-variable/recursive/LICENSE', 'recursive/LICENSE');
await cp(nm('@fontsource-variable/recursive/files'), path.join(out, 'vendor/recursive/files'), { ...latin, filter: (s) => !/\.woff2?$/.test(s) || /full/.test(path.basename(s)) });
for (const f of ['400.css', '700.css', '400-italic.css', 'LICENSE']) await file('@fontsource/atkinson-hyperlegible/' + f, 'atkinson/' + f);
await cp(nm('@fontsource/atkinson-hyperlegible/files'), path.join(out, 'vendor/atkinson/files'), latin);
await writeFile(path.join(out, '.nojekyll'), ''); // tells GitHub Pages to serve the files as they are
console.log('Done. Upload the folder: ' + out);
