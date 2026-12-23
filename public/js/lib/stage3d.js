import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { h, viridis, calm } from './ui.js';
export { THREE };

export const C3 = { fwd: 0x4da3ff, bwd: 0xff4f93, pos: 0x4da3ff, neg: 0xff6b6b, mark: 0xfde725, teal: 0x21918c, green: 0x5ec962, grey: 0x8b7a9e, bg: 0x1b0b2b, white: 0xffffff, violet: 0x9a6bd1 };

/** One 3D stage with orbit controls. Drag to turn, scroll or pinch to zoom. */
export function stage3d(L, { height = 420, cam = [6, 5, 8], target = [0, 0, 0], aria = '3D view', zoom = true, spin = false, bg = C3.bg } = {}) {
  const box = h('div.stage3d', { style: { height: height + 'px' }, role: 'img', 'aria-label': aria });
  let ren;
  try { ren = new THREE.WebGLRenderer({ antialias: true, alpha: bg == null }); } catch { box.append(h('p.no3d', 'This browser could not start 3D graphics. Turn on hardware acceleration in the browser settings, then reload. The numbers and 2D charts still work.')); }
  const scene = new THREE.Scene(); if (bg != null) scene.background = new THREE.Color(bg);
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200); camera.position.set(...cam);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x553377, 2.1)); const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(5, 9, 6); scene.add(sun);
  const S = { el: box, scene, camera, THREE, ticks: [], group: new THREE.Group() }; scene.add(S.group);
  if (!ren) { S.onTick = () => {}; S.onPick = () => {}; S.controls = { target: new THREE.Vector3() }; return S; }
  ren.setPixelRatio(Math.min(2, devicePixelRatio)); box.append(ren.domElement);
  const ctl = new OrbitControls(camera, ren.domElement); ctl.target.set(...target); ctl.enableDamping = true; ctl.enableZoom = false; ctl.enablePan = false; ctl.minDistance = 2; ctl.maxDistance = 60;
  if (zoom) { // wheel zoom only after the student has clicked into the view, so the page still scrolls
    L.on(ren.domElement, 'pointerdown', () => { ctl.enableZoom = true; }); L.on(ren.domElement, 'pointerleave', () => { ctl.enableZoom = false; });
    box.append(h('div.zoom', h('button', { type: 'button', 'aria-label': 'Zoom in', onclick: () => dolly(0.85) }, '+'), h('button', { type: 'button', 'aria-label': 'Zoom out', onclick: () => dolly(1.18) }, '−'), h('button', { type: 'button', 'aria-label': 'Reset view', onclick: () => { camera.position.set(...S.home); ctl.target.set(...target); } }, '⟲')));
  }
  S.home = cam; ctl.autoRotate = spin && !calm(); ctl.autoRotateSpeed = 0.7; L.on(ren.domElement, 'pointerdown', () => { ctl.autoRotate = false; });
  const dolly = (k) => camera.position.sub(ctl.target).multiplyScalar(k).add(ctl.target);
  const fit = () => { const w = box.clientWidth, H = box.clientHeight; if (!w) return; ren.setSize(w, H, false); camera.aspect = w / H; camera.fov = Math.min(78, Math.max(42, (360 / Math.PI) * Math.atan(0.537 / (w / H)))); // keep the full width visible on narrow screens
    camera.updateProjectionMatrix(); };
  const ro = new ResizeObserver(fit); ro.observe(box);
  L.raf((dt, t) => { S.ticks.forEach((f) => f(dt, t)); ctl.update(); ren.render(scene, camera); });
  L.add(() => { ro.disconnect(); ctl.dispose(); clear(scene); ren.dispose(); ren.forceContextLoss(); });
  S.controls = ctl; S.onTick = (f) => S.ticks.push(f);
  const ray = new THREE.Raycaster(); let dn;
  S.onPick = (list, cb) => { L.on(ren.domElement, 'pointerdown', (e) => { dn = [e.clientX, e.clientY]; }); L.on(ren.domElement, 'pointerup', (e) => { if (!dn || Math.hypot(e.clientX - dn[0], e.clientY - dn[1]) > 5) return; const r = ren.domElement.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera); const hit = ray.intersectObjects(list(), false)[0]; if (hit) cb(hit); }); };
  return S;
}
export function clear(g) { g.traverse((o) => { if (o === g) return; o.geometry?.dispose(); (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m?.map?.dispose(); m?.dispose?.(); }); }); g.clear(); }

export function label(text, { size = 0.34, color = '#fff', bold = true } = {}) {
  const cv = document.createElement('canvas'), g = cv.getContext('2d'), F = `${bold ? 700 : 400} 44px "Atkinson Hyperlegible", sans-serif`, lines = String(text).split('\n');
  g.font = F; cv.width = Math.ceil(Math.max(...lines.map((t) => g.measureText(t).width))) + 16; cv.height = 54 * lines.length + 6;
  g.font = F; g.fillStyle = color; g.textBaseline = 'middle'; g.textAlign = 'center'; g.lineJoin = 'round'; g.lineWidth = 9; g.strokeStyle = 'rgba(27,11,43,.8)'; lines.forEach((t, i) => { g.strokeText(t, cv.width / 2, 29 + i * 54); g.fillText(t, cv.width / 2, 29 + i * 54); });
  const tx = new THREE.CanvasTexture(cv); tx.colorSpace = THREE.SRGBColorSpace; const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tx, depthTest: false, transparent: true })); sp.renderOrder = 5;
  sp.scale.set((size * cv.width) / 54, (size * cv.height) / 54, 1); return sp;
}
const UP = new THREE.Vector3(0, 1, 0);
export function rod(a, b, r = 0.03, color = 0xffffff, opacity = 1) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), d = B.clone().sub(A), m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 8), new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity, roughness: 0.6 }));
  m.position.copy(A).addScaledVector(d, 0.5); m.quaternion.setFromUnitVectors(UP, d.normalize()); return m;
}
export const ball = (r, color, o = {}) => new THREE.Mesh(new THREE.SphereGeometry(r, 28, 20), new THREE.MeshStandardMaterial({ color, roughness: 0.35, ...o }));
export function block(w, hh, d, color, opacity = 1) {
  const m = new THREE.Mesh(new THREE.BoxGeometry(w, hh, d), new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity, roughness: 0.55 }));
  m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }))); return m;
}
/** Loss landscape: height and colour both show the loss (viridis: purple low, yellow high). */
export function surface(f, [x0, x1], [y0, y1], toY, { n = 90, size = 6, tone } = {}) {
  const geo = new THREE.PlaneGeometry(size, size, n, n); geo.rotateX(-Math.PI / 2); const p = geo.attributes.position, col = new Float32Array(p.count * 3), c = new THREE.Color();
  for (let i = 0; i < p.count; i++) { const v = f(x0 + (p.getX(i) / size + 0.5) * (x1 - x0), y0 + (0.5 - p.getZ(i) / size) * (y1 - y0)), t = toY(v); p.setY(i, t); const q = viridis(tone(v)); c.setRGB(q[0] / 255, q[1] / 255, q[2] / 255, THREE.SRGBColorSpace); col.set([c.r, c.g, c.b], i * 3); }
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.computeVertexNormals();
  const g = new THREE.Group(); g.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide, roughness: 0.6, metalness: 0.05 })));
  const pts = []; const m = 24; const P = (i, j) => { const u = i / m, v = j / m, x = x0 + u * (x1 - x0), y = y0 + v * (y1 - y0); return [(u - 0.5) * size, toY(f(x, y)) + 0.012, (0.5 - v) * size]; };
  for (let i = 0; i <= m; i++) for (let j = 0; j < m; j++) pts.push(...P(i, j), ...P(i, j + 1), ...P(j, i), ...P(j + 1, i));
  const lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3)); g.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.13 })));
  g.mesh = g.children[0]; return g;
}
export function trail(max, color, r = 0.035) { // thick path drawn with small spheres + line
  const g = new THREE.Group(), geo = new THREE.BufferGeometry(), pos = new Float32Array(max * 3); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setDrawRange(0, 0);
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ color })); line.frustumCulled = false; const dots = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 8, 6), new THREE.MeshBasicMaterial({ color }), max); dots.count = 0; dots.frustumCulled = false; g.add(line, dots);
  const M = new THREE.Matrix4(); g.put = (pts) => { const n = Math.min(max, pts.length); for (let i = 0; i < n; i++) { pos.set(pts[i], i * 3); dots.setMatrixAt(i, M.makeTranslation(...pts[i])); } geo.setDrawRange(0, n); geo.attributes.position.needsUpdate = true; dots.count = n; dots.instanceMatrix.needsUpdate = true; }; return g;
}
