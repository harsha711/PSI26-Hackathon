import * as THREE from './vendor/three.module.min.js';
import { loadRealMesh, createRealMeshView } from './real-mesh.js';

const $ = s => document.querySelector(s);
const N = 512;

// ---------- data ----------
const samples = (await fetch('assets/samples.json').then(r => r.json())).samples.filter(s => s.kind === 'mesh');
const cache = new Map();
let current = null;          // { sample, labels, polyt, dapi, mesh, pngColor }
let selectedMgx = 0;

function img(src) { const el = new Image(); el.src = src; return el.decode().then(() => el); }
function pixels(image) {
  const c = document.createElement('canvas'); c.width = c.height = N;
  const cx = c.getContext('2d', { willReadFrequently: true }); cx.drawImage(image, 0, 0, N, N);
  return cx.getImageData(0, 0, N, N).data;
}
// Stable, soft color per 3D cell id (golden-angle hues).
function cellRGB(id) {
  if (!id) return [0, 0, 0];
  const h = (id * 137.508) % 360, s = .42, l = .68;
  const k = n => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = n => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0), f(8), f(4)].map(v => Math.round(v * 255));
}

async function load(sample) {
  if (cache.has(sample.id)) return cache.get(sample.id);
  const [m, p, d, mesh] = await Promise.all([img(sample.assets.mask), img(sample.assets.polyt), img(sample.assets.dapi),
    loadRealMesh(sample.id).catch(() => null)]);
  const mp = pixels(m), labels = new Uint8Array(N * N);
  for (let i = 0; i < labels.length; i++) labels[i] = mp[i * 4];
  const toMgx = id => (mesh ? mesh.meta.pngToMgx[id] || 0 : id);
  const pngColor = Array.from({ length: 256 }, (_, id) => cellRGB(toMgx(id)));
  const pp = pixels(p), dp = pixels(d), polyt = new Float32Array(N * N), dapi = new Float32Array(N * N);
  for (let i = 0; i < polyt.length; i++) { polyt[i] = Math.min(1, 1.3 * Math.pow(pp[i * 4] / 255, .6)); dapi[i] = Math.min(1, 1.3 * Math.pow(dp[i * 4] / 255, .6)); }
  const value = { sample, labels, polyt, dapi, mesh, toMgx, pngColor };
  cache.set(sample.id, value);
  return value;
}

function isEdge(labels, i) {
  const x = i % N, l = labels[i];
  return (x < N - 1 && labels[i + 1] !== l) || (i + N < labels.length && labels[i + N] !== l);
}

// ---------- 2D drawing ----------
const maskCtx = $('#maskCanvas').getContext('2d');
const viewCtx = $('#viewCanvas').getContext('2d');
const bg = () => getComputedStyle(document.documentElement).getPropertyValue('--surface').trim();
function hexRGB(h) { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = h; const v = c.fillStyle; return [1, 3, 5].map(i => parseInt(v.slice(i, i + 2), 16)); }

function drawMask() {
  if (!current) return;
  const { labels, pngColor, toMgx } = current, out = maskCtx.createImageData(N, N), d = out.data, base = hexRGB(bg());
  for (let i = 0; i < labels.length; i++) {
    const l = labels[i], o = i * 4;
    let c = l ? pngColor[l] : base;
    if (l && selectedMgx && toMgx(l) !== selectedMgx) c = c.map((v, k) => v * .35 + base[k] * .65);
    if (l && isEdge(labels, i)) c = c.map(v => v * .55);
    d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
  }
  maskCtx.putImageData(out, 0, 0);
  scene?.setMask($('#maskCanvas'));
  const n = new Set(labels).size - 1;
  $('#maskCaption').textContent = selectedMgx
    ? (() => { const parts = new Set(); for (const l of labels) if (l && toMgx(l) === selectedMgx) parts.add(l);
      return parts.size > 1 ? `This cell is curved, so the cut crosses it ${parts.size} times.` : 'The highlighted cell, as it appears in the mask.'; })()
    : `The resulting mask: ${n} cells, one color each`;
}

const POLYT = [240, 188, 110], DAPI = [120, 150, 255];
let view = 'polyt';
const captions = {
  polyt: 'PolyT marks the cytoplasm of each cell.',
  dapi: 'DAPI marks the nuclei.',
  both: 'Both channels together, as the model sees them.',
  outline: 'The mask outlines on top: the label the model learns from.',
};
function drawView() {
  if (!current) return;
  const { polyt, dapi, labels } = current, out = viewCtx.createImageData(N, N), d = out.data;
  for (let i = 0; i < polyt.length; i++) {
    const p = view === 'dapi' ? 0 : polyt[i], q = view === 'polyt' ? 0 : dapi[i], o = i * 4;
    let r = POLYT[0] * p + DAPI[0] * q, g = POLYT[1] * p + DAPI[1] * q, b = POLYT[2] * p + DAPI[2] * q;
    if (view === 'outline' && labels[i] && isEdge(labels, i)) { r = 255; g = 255; b = 255; }
    d[o] = Math.min(255, r); d[o + 1] = Math.min(255, g); d[o + 2] = Math.min(255, b); d[o + 3] = 255;
  }
  viewCtx.putImageData(out, 0, 0);
  $('#viewCaption').textContent = captions[view];
}

function select(mgx) { selectedMgx = selectedMgx === mgx ? 0 : mgx; scene?.select(selectedMgx); drawMask(); }

$('#maskCanvas').addEventListener('click', e => {
  if (!current) return;
  const r = e.currentTarget.getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) / r.width * N), y = Math.floor((e.clientY - r.top) / r.height * N);
  const l = current.labels[y * N + x];
  select(l ? current.toMgx(l) : 0);
});

$('#channelSeg').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  view = b.dataset.view;
  for (const x of $('#channelSeg').children) x.setAttribute('aria-selected', x === b);
  drawView();
});

// ---------- picker ----------
const picker = $('#picker');
samples.forEach((s, i) => {
  const b = document.createElement('button');
  b.setAttribute('role', 'radio');
  b.innerHTML = `<img src="${s.assets.polyt}" alt=""><span>Section ${i + 1}</span>`;
  b.addEventListener('click', () => show(i));
  picker.append(b);
});

async function show(i) {
  [...picker.children].forEach((b, k) => b.setAttribute('aria-checked', k === i));
  current = await load(samples[i]);
  selectedMgx = 0;
  scene?.showMesh(current);
  drawMask(); drawView();
}

// ---------- 3D ----------
let scene = null;
function makeScene() {
  const canvas = $('#canvas3d');
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true }); } catch { $('#stage3d').classList.add('no3d'); return null; }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  const sc = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, .1, 100);
  camera.position.set(0, .2, 7.4);
  sc.add(new THREE.HemisphereLight(0xffffff, 0x8a8a80, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 2.2); key.position.set(-3, 5, 5); sc.add(key);
  const world = new THREE.Group(); sc.add(world);
  const holder = new THREE.Group(); holder.scale.setScalar(1.35); holder.rotation.x = -.62; world.add(holder);
  let meshView = null, yaw = -.5, pitch = .25, auto = true, visible = false, dirty = true;

  const resize = () => {
    const { width, height } = canvas.getBoundingClientRect();
    renderer.setSize(width, height, false); camera.aspect = width / height; camera.updateProjectionMatrix(); dirty = true;
  };
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);

  let down = null, moved = false;
  canvas.addEventListener('pointerdown', e => { down = { x: e.clientX, y: e.clientY }; moved = false; auto = false; canvas.setPointerCapture(e.pointerId); $('.hint').style.opacity = 0; });
  canvas.addEventListener('pointermove', e => {
    if (!down) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    yaw += dx * .008; pitch = Math.max(-1.1, Math.min(1.1, pitch + dy * .008)); down = { x: e.clientX, y: e.clientY }; dirty = true;
  });
  canvas.addEventListener('pointerup', e => {
    const wasClick = down && !moved; down = null;
    if (!wasClick || !meshView) return;
    const r = canvas.getBoundingClientRect();
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1), camera);
    const hit = meshView.pick(ray);
    if (!hit) return select(0);
    if (hit.mgx) return select(hit.mgx);
    const l = current.labels[hit.png[1] * N + hit.png[0]];
    select(l ? current.toMgx(l) : 0);
  });

  (function loop() {
    requestAnimationFrame(loop);
    if (!visible || !meshView) return;
    if (auto) { yaw += .0025; dirty = true; }
    if (!dirty) return;
    world.rotation.set(pitch, yaw, 0);
    meshView.updateClipping();
    renderer.render(sc, camera);
    dirty = false;
  })();

  const linear = new THREE.Color();
  return {
    showMesh(data) {
      if (meshView) { holder.remove(meshView.group); meshView.dispose(); meshView = null; }
      if (!data.mesh) { $('#stage3d').classList.add('no3d'); return; }
      meshView = createRealMeshView(data.mesh, mgx => {
        const [r, g, b] = cellRGB(mgx); linear.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace); return [linear.r, linear.g, linear.b];
      });
      holder.add(meshView.group); dirty = true;
    },
    setMask(canvas2d) { meshView?.setMask(canvas2d); dirty = true; },
    select(mgx) { meshView?.select(mgx); dirty = true; },
  };
}
scene = makeScene();
show(1);

// ---------- results ----------
const results = [
  { name: 'Stock Cellpose-SAM', v: .179 },
  { name: 'Real crops only', v: .402 },
  { name: 'Synthetic → real', v: .420, ours: true },
];
$('#bars').innerHTML = results.map(r => `
  <div class="bar-row${r.ours ? ' ours' : ''}"><span>${r.name}</span>
  <div class="track"><div class="fill" data-v="${r.v}"></div></div><span class="v">${r.v.toFixed(2)}</span></div>`).join('');

// Five paired seeds: real-only vs synthetic → real (two-pass AP@0.5, validation).
const seeds = [[.4118, .4498], [.3948, .4260], [.4152, .4185], [.3770, .3967], [.4105, .4085]];
(function slope() {
  const svg = $('#slope'), lo = .37, hi = .455, y = v => 190 - (v - lo) / (hi - lo) * 160, xa = 90, xb = 270;
  let s = `<text x="${xa}" y="214" text-anchor="middle">Real only</text><text x="${xb}" y="214" text-anchor="middle">Synthetic → real</text>`;
  s += `<line x1="${xa}" y1="22" x2="${xa}" y2="192" stroke="var(--line)"/><line x1="${xb}" y1="22" x2="${xb}" y2="192" stroke="var(--line)"/>`;
  for (const [a, b] of seeds) {
    const c = b >= a ? 'up' : 'down';
    s += `<line class="${c}" x1="${xa}" y1="${y(a)}" x2="${xb}" y2="${y(b)}" stroke-width="2" stroke-linecap="round"/>`;
    s += `<circle class="${c}" cx="${xa}" cy="${y(a)}" r="3.5" fill="var(--bg)" stroke-width="2"/><circle class="${c}" cx="${xb}" cy="${y(b)}" r="3.5" fill="var(--bg)" stroke-width="2"/>`;
  }
  s += `<text x="${xa - 14}" y="${y(.45) + 4}" text-anchor="end">0.45</text><text x="${xa - 14}" y="${y(.38) + 4}" text-anchor="end">0.38</text>`;
  svg.innerHTML = s;
})();

// ---------- scroll: reveal, nav dots, bars ----------
const chapters = [...document.querySelectorAll('.chapter, .hero')];
chapters.forEach(c => c.classList.add('reveal'));
const io = new IntersectionObserver(entries => {
  for (const e of entries) if (e.isIntersecting) {
    e.target.classList.add('in');
    if (e.target.id === 'result') document.querySelectorAll('.fill').forEach(f => { f.style.width = `${f.dataset.v / .5 * 100}%`; });
  }
}, { threshold: .15 });
chapters.forEach(c => io.observe(c));

const dots = [...document.querySelectorAll('.dots a')];
const spy = new IntersectionObserver(entries => {
  for (const e of entries) if (e.isIntersecting) dots.forEach(d => d.classList.toggle('on', d.dataset.step === e.target.id));
}, { rootMargin: '-45% 0px -50% 0px' });
document.querySelectorAll('.chapter[id]').forEach(c => spy.observe(c));
addEventListener('scroll', () => $('.bar').classList.toggle('scrolled', scrollY > 8), { passive: true });
