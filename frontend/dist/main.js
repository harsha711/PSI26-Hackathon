import * as THREE from './vendor/three.module.min.js';
import { makeLinkedVolume, cutLinkedVolume } from './linked-volume.js';
import { createLinkedScene } from './linked-scene.js';
import { loadRealMesh, createRealMeshView } from './real-mesh.js';

const STAGES = [
  {
    eyebrow: 'FIRST, THE GEOMETRY', title: 'Cells before pixels.',
    description: 'This linked demonstration builds a labeled 3D synthetic tissue. Each visible cell has a persistent ID. The image at right is a cut through those exact cells, so clicking a 3D cell can find its matching 2D label.',
    imageTitle: 'A map of individual cells', view: 'mask', caption: 'Each color is one cell identity—not fluorescence.',
  },
  {
    eyebrow: 'NEXT, AN EXACT CUT', title: 'Cut this same tissue.',
    description: 'The plane intersects the labeled 3D cells. The right panel shows the resulting 2D cell boundaries. Each cut position uses the same 3D volume and retains its cell IDs.',
    imageTitle: 'Boundaries at this plane', view: 'contour', caption: 'These contours come from the 3D cells shown at left, at this exact plane.',
  },
  {
    eyebrow: 'FROM GEOMETRY TO DATA', title: 'Read the label mask.',
    description: 'The cut polygons are rasterized into an integer label mask. Zero means background; each positive number is the same 3D cell ID. Click either view to inspect the same cell.',
    imageTitle: 'A label for every cell pixel', view: 'mask', caption: 'Each colored region has the same ID as its 3D source cell.',
  },
  {
    eyebrow: 'THIS IS WHERE MICROSCOPY BEGINS', title: 'Paint two aligned channels.',
    description: 'A browser preview paints PolyT-like and DAPI-like channels from this exact cut mask, so the cell boundaries stay aligned. It illustrates the relationship; the next step shows a saved pair from the calibrated training renderer.',
    imageTitle: 'From these labels to fluorescence', view: 'overlay', caption: 'Illustrative browser rendering from this mask; not a calibrated training image.',
  },
  {
    eyebrow: 'FROM DEMO TO TRAINING DATA', title: 'Train with calibrated pairs.',
    description: 'The interactive 3D cut in step 4 was an explanatory example. This is a different saved pair from the calibrated synthetic dataset actually used to pretrain Cellpose-SAM. The model then learned from 87 annotated real DEV crops.',
    imageTitle: 'One of 600 synthetic training pairs', view: 'overlay', caption: 'This saved pair was used in pretraining; display contrast is lifted for viewing.',
  },
  {
    eyebrow: 'REAL-IMAGE VALIDATION', title: 'Check predictions on real cells.',
    description: 'On real validation samples 1 and 2, stock Cellpose-SAM scores 0.179. Fine-tuning on real crops lifts it to about 0.40; compare models trained with and without the full 600-pair synthetic pretraining set. Both receive the same real fine-tuning exposure. The score belongs to the complete recipe, not the selected image; total training steps were not matched.',
    imageTitle: 'Real-image validation', view: 'overlay', caption: 'Real validation images are scored by the pipeline and are not embedded in this public demo.',
  },
];

const q = selector => document.querySelector(selector);
const qa = selector => [...document.querySelectorAll(selector)];
const state = { stage: 0, kind: 'mesh', index: { mesh: 2, procedural: 0, saved: 0 }, view: 'mask', selectedCell: 0 };
const cache = new Map();
const linkedVolume = makeLinkedVolume();
const linkedCuts = linkedVolume.planes.map((_, index) => cutLinkedVolume(linkedVolume, index));
const linkedDataCache = new Map();
let samples = { mesh: [], procedural: [], saved: [] };
let currentData = null;
let sceneControls = null;
let sampleRequest = 0;

function buildScene() {
  const canvas = q('#threeCanvas');
  const holder = q('#threeWrap');
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
  } catch (error) {
    holder.classList.add('webgl-unavailable');
    q('#sceneNoteText').textContent = '3D preview unavailable on this device';
    return { setKind() {}, setDepth() {}, setStage() {}, selectCell() {}, clearSelection() {}, showReal() {}, hasReal() { return true; }, setRealMask() {}, selectRealPng() {} };
  }
  renderer.setClearColor(0x071a1b, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0b2020, 0.045);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0, 0.25, 7.6);
  scene.add(new THREE.AmbientLight(0xaad8c4, 1.35));
  const key = new THREE.DirectionalLight(0xd8ffe2, 2.6); key.position.set(-3, 5, 5); scene.add(key);
  const rim = new THREE.DirectionalLight(0x67b6a5, 1.3); rim.position.set(4, -1, -4); scene.add(rim);
  const world = new THREE.Group(); scene.add(world);
  const meshGroup = new THREE.Group(); world.add(meshGroup);
  const clip = new THREE.Plane(new THREE.Vector3(0, 0, -1), linkedVolume.planes[0]);
  let cutDepth = linkedVolume.planes[0];
  const linked = createLinkedScene(linkedVolume, clip);
  meshGroup.add(linked.group);
  const cut = new THREE.Group(); meshGroup.add(cut);
  const planeFill = new THREE.Mesh(new THREE.PlaneGeometry(4.2, 4.5), new THREE.MeshBasicMaterial({ color: 0xb5eac2, transparent: true, opacity: .11, side: THREE.DoubleSide, depthWrite: false }));
  const planeEdge = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(4.2, 4.5)), new THREE.LineBasicMaterial({ color: 0xc4f1c0, transparent: true, opacity: .65 }));
  cut.add(planeFill, planeEdge);
  cut.position.z = cutDepth;
  const realGroup = new THREE.Group(); realGroup.scale.setScalar(1.95); realGroup.rotation.x = -.62; world.add(realGroup);
  let real = null, realData = null;

  let held = false, moved = false, previous = { x: 0, y: 0 }, yaw = -.42, pitch = .15, zoom = 7.6, highlighted = null;
  function clearSelection() {
    highlighted = null;
    linked.clear();
    real?.select(0);
    q('#sceneSelection').hidden = true;
    state.selectedCell = 0; state.selectedPng = null;
    if (currentData && (linkedNow() || realNow())) {
      q('#cellReadout').textContent = 'SELECT A CELL ↗';
      drawImageView();
    }
    q('#sceneNoteText').textContent = realNow() && realData ? realNote() : 'Click a cell · drag to rotate · scroll to zoom';
  }
  function realNote() { return `${realData.meta.cells.length} real 3D cells behind this crop · click a cell · drag to rotate`; }
  function selectRealMgx(mgx) {
    if (!real || !mgx) return clearSelection();
    highlighted = mgx;
    real.select(mgx);
    state.selectedPng = realData.mgxToPng.get(mgx) || [];
    state.selectedCell = state.selectedPng[0] || 0;
    const regions = state.selectedPng.length;
    const area = state.selectedPng.reduce((sum, id) => sum + (currentData?.areas[id] || 0), 0);
    q('#sceneSelectionTitle').textContent = `Mesh cell ${mgx} selected`;
    q('#sceneSelectionDetail').textContent = regions > 1 ? `The cut crosses this 3D cell twice, so it appears as ${regions} regions in the training mask.` : 'Its cross-section at this plane is the highlighted region in the training mask.';
    q('#sceneSelection').hidden = false;
    q('#cellReadout').textContent = `MASK ${state.selectedPng.map(id => String(id).padStart(3, '0')).join(' + ')} · MESH CELL ${mgx} · ${area.toLocaleString()} PX²`;
    q('#sceneNoteText').textContent = 'Selected 3D cell linked to the training mask';
    drawImageView();
  }
  function selectCell(cell) {
    if (!cell) return clearSelection();
    highlighted = cell;
    linked.select(cell);
    q('#sceneSelectionTitle').textContent = `Cell ${cell.id} selected`;
    q('#sceneSelectionDetail').textContent = `The same ID appears in cut ${cell.layer + 1} and its 2D mask.`;
    q('#sceneSelection').hidden = false;
    q('#sceneNoteText').textContent = 'Selected cell linked to the 2D mask';
  }
  q('#clearSceneSelection').addEventListener('click', clearSelection);
  canvas.addEventListener('pointerdown', event => { held = true; moved = false; previous = { x: event.clientX, y: event.clientY }; canvas.setPointerCapture(event.pointerId); });
  canvas.addEventListener('pointermove', event => {
    if (!held) return;
    const dx = event.clientX - previous.x, dy = event.clientY - previous.y;
    if (Math.abs(dx) + Math.abs(dy) > 6) moved = true;
    yaw += dx * .006; pitch = Math.max(-.7, Math.min(.7, pitch + dy * .006));
    previous = { x: event.clientX, y: event.clientY };
  });
  canvas.addEventListener('pointerup', event => {
    held = false;
    if (moved || !(state.kind === 'mesh' || realNow())) return;
    const rect = canvas.getBoundingClientRect();
    const mouse = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -(event.clientY - rect.top) / rect.height * 2 + 1);
    scene.updateMatrixWorld(true);
    const ray = new THREE.Raycaster(); ray.setFromCamera(mouse, camera);
    if (realNow()) {
      const pick = real?.pick(ray);
      if (!pick) { q('#sceneNoteText').textContent = 'Click a cell on the cut face or the block sides'; return; }
      selectRealMgx(pick.mgx ?? realData.meta.pngToMgx[currentData?.labels[pick.png[1] * 512 + pick.png[0]] || 0]);
      return;
    }
    const hit = ray.intersectObject(linked.mesh).find(item => {
      const cell = linked.cellFromFace(item.faceIndex);
      return cell && (state.stage === 0 || cell.layer <= state.index.mesh);
    });
    if (!hit) { q('#sceneNoteText').textContent = 'Click a visible green cell to inspect it'; return; }
    const cell = linked.cellFromFace(hit.faceIndex);
    selectCell(cell);
    state.index.mesh = cell.layer;
    changeSample(cell.id);
  });
  canvas.addEventListener('wheel', event => { event.preventDefault(); zoom = Math.max(5.4, Math.min(10.8, zoom + event.deltaY * .005)); }, { passive: false });

  function resize() {
    const w = holder.clientWidth, h = holder.clientHeight;
    if (!w || !h) return;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(holder); resize();
  function animate() {
    requestAnimationFrame(animate);
    if (!held && state.stage === 0 && !highlighted) yaw += .0008;
    world.rotation.y = yaw; world.rotation.x = pitch;
    if (state.kind === 'mesh' && state.stage >= 1 && state.stage < 4) {
      const rotation = new THREE.Quaternion().setFromEuler(world.rotation);
      clip.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 0, -1).applyQuaternion(rotation), new THREE.Vector3(0, 0, cutDepth).applyQuaternion(rotation));
    }
    if (real && realGroup.visible) real.updateClipping();
    camera.position.z += (zoom - camera.position.z) * .08;
    renderer.render(scene, camera);
  }
  animate();

  return {
    setKind(kind) { if (kind !== 'mesh' && typeof highlighted === 'object' && highlighted) clearSelection(); meshGroup.visible = kind === 'mesh'; realGroup.visible = realNow() && !!real; },
    showReal(data, maskCanvas) {
      if (real) { realGroup.remove(real.group); real.dispose(); }
      realData = data; highlighted = null;
      const linear = new THREE.Color();
      real = createRealMeshView(data, mgx => { const [r, g, b] = cellColor(data.mgxToPng.get(mgx)?.[0] || 0); linear.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace); return [linear.r, linear.g, linear.b]; });
      real.setMask(maskCanvas);
      realGroup.add(real.group);
      realGroup.visible = realNow();
      q('#sceneSelection').hidden = true;
      q('#sceneNoteText').textContent = realNote();
    },
    hasReal(id) { return realData?.meta.id === id; },
    setRealMask(canvas) { real?.setMask(canvas); },
    selectRealPng(id) { selectRealMgx(realData?.meta.pngToMgx[id] || 0); },
    setStage(stage) { const slicing = state.kind === 'mesh' && stage >= 1 && stage < 4; cut.visible = slicing; linked.setCut(slicing); },
    setDepth(layer) { cutDepth = linkedVolume.planes[layer]; cut.position.z = cutDepth; clip.constant = cutDepth; },
    selectCell(id) { selectCell(linkedVolume.cells[id - 1]); },
    clearSelection,
  };
}

function img(src) { const el = new Image(); el.src = src; return el.decode().then(() => el); }
function makeCanvas() { const c = document.createElement('canvas'); c.width = 512; c.height = 512; return c; }
function tint(image, color) {
  const c = makeCanvas(), cx = c.getContext('2d', { willReadFrequently: true });
  cx.drawImage(image, 0, 0, 512, 512);
  const pixels = cx.getImageData(0, 0, 512, 512), d = pixels.data;
  for (let i = 0; i < d.length; i += 4) {
    // Display-only tone curve: raises dim structure without changing the saved TIFFs or model input.
    const v = Math.pow(d[i] / 255, .68);
    d[i] = color[0] * v; d[i + 1] = color[1] * v; d[i + 2] = color[2] * v; d[i + 3] = 255;
  }
  cx.putImageData(pixels, 0, 0); return c;
}
function cellColor(id) {
  const hue = (id * 73 + 145) % 360;
  const c = new THREE.Color().setHSL(hue / 360, .31, .31 + ((id * 17) % 5) * .045);
  return [Math.round(c.r * 255), Math.round(c.g * 255), Math.round(c.b * 255)];
}
function selectedIds() { return new Set(state.selectedPng?.length ? state.selectedPng : state.selectedCell ? [state.selectedCell] : []); }
function buildMaskCanvas(labels, selected = new Set()) {
  const c = makeCanvas(), cx = c.getContext('2d'), image = cx.createImageData(512, 512), d = image.data;
  const palette = Array.from({ length: 1024 }, (_, i) => cellColor(i));
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i], off = i * 4;
    const boundary = id > 0 && (i % 512 < 511 && labels[i + 1] !== id || i < labels.length - 512 && labels[i + 512] !== id);
    const color = id === 0 ? [8, 26, 29] : selected.has(id) ? [225, 250, 178] : boundary ? [179, 230, 184] : palette[id];
    d[off] = color[0]; d[off + 1] = color[1]; d[off + 2] = color[2]; d[off + 3] = 255;
  }
  cx.putImageData(image, 0, 0); return c;
}
function linkedData(cut) {
  if (linkedDataCache.has(cut.layer)) return linkedDataCache.get(cut.layer);
  const { labels, areas } = cut;
  const sumX = new Float64Array(areas.length), sumY = new Float64Array(areas.length);
  for (let i = 0; i < labels.length; i++) { const id = labels[i]; if (id) { sumX[id] += i % 512; sumY[id] += Math.floor(i / 512); } }
  const nx = new Float32Array(areas.length), ny = new Float32Array(areas.length);
  for (let id = 1; id < areas.length; id++) if (areas[id]) { nx[id] = sumX[id] / areas[id] + ((id * 29) % 11 - 5); ny[id] = sumY[id] / areas[id] + ((id * 17) % 11 - 5); }
  const pc = makeCanvas(), dc = makeCanvas();
  const pctx = pc.getContext('2d'), dctx = dc.getContext('2d');
  const pi = pctx.createImageData(512, 512), di = dctx.createImageData(512, 512);
  for (let i = 0; i < labels.length; i++) {
    const x = i % 512, y = Math.floor(i / 512), id = labels[i], off = i * 4;
    const noise = ((Math.imul(x + 17, 73856093) ^ Math.imul(y + 23, 19349663) ^ Math.imul(cut.layer + 1, 83492791)) >>> 0) % 31;
    const edge = id && ((x < 511 && labels[i + 1] !== id) || (y < 511 && labels[i + 512] !== id));
    const wall = edge ? 112 : 0;
    const tissue = id ? 32 + ((id * 19) % 23) + 10 * Math.sin(x * .095 + id) * Math.cos(y * .083) : 8;
    const p = Math.max(0, Math.min(255, tissue + wall + noise - 15));
    pi.data[off] = p; pi.data[off + 1] = p * .82; pi.data[off + 2] = p * .50; pi.data[off + 3] = 255;
    const dx = x - nx[id], dy = y - ny[id];
    const nucleus = id ? 165 * Math.exp(-(dx * dx + dy * dy) / (2 * (7 + id % 4) ** 2)) : 0;
    const d = Math.max(0, Math.min(255, (id ? 13 : 5) + nucleus + noise * .65));
    di.data[off] = d * .62; di.data[off + 1] = d * .74; di.data[off + 2] = d; di.data[off + 3] = 255;
  }
  pctx.putImageData(pi, 0, 0); dctx.putImageData(di, 0, 0);
  const data = { labels, areas, polyt: pc, dapi: dc, mask: buildMaskCanvas(labels), linked: true };
  linkedDataCache.set(cut.layer, data);
  return data;
}
async function loadSample(sample) {
  if (cache.has(sample.id)) return cache.get(sample.id);
  const [mask, polyt, dapi] = await Promise.all([img(sample.assets.mask), img(sample.assets.polyt), img(sample.assets.dapi)]);
  const mc = makeCanvas(), mctx = mc.getContext('2d', { willReadFrequently: true });
  mctx.drawImage(mask, 0, 0, 512, 512);
  const pixels = mctx.getImageData(0, 0, 512, 512).data;
  const labels = new Uint8Array(512 * 512), areas = new Uint32Array(256);
  for (let i = 0; i < labels.length; i++) { const id = pixels[i * 4]; labels[i] = id; areas[id]++; }
  const value = { labels, areas, polyt: tint(polyt, [240, 200, 124]), dapi: tint(dapi, [145, 167, 255]), mask: buildMaskCanvas(labels) };
  cache.set(sample.id, value); return value;
}

const imageCanvas = q('#imageCanvas'), ctx = imageCanvas.getContext('2d');
const flatCanvas = q('#flatCanvas'), flatCtx = flatCanvas.getContext('2d');
function drawImageView() {
  if (!currentData) return;
  const { polyt, dapi, mask, labels } = currentData;
  const selected = selectedIds();
  const maskView = selected.size ? buildMaskCanvas(labels, selected) : mask;
  if (state.kind === 'procedural') flatCtx.drawImage(maskView, 0, 0);
  if (realNow()) sceneControls.setRealMask(maskView);
  ctx.clearRect(0, 0, 512, 512);
  ctx.fillStyle = '#081a1c'; ctx.fillRect(0, 0, 512, 512);
  if (state.view === 'contour') {
    const image = ctx.getImageData(0, 0, 512, 512), d = image.data;
    for (let i = 0; i < labels.length; i++) {
      const id = labels[i];
      const edge = id > 0 && (i % 512 < 511 && labels[i + 1] !== id || i < labels.length - 512 && labels[i + 512] !== id);
      if (!edge) continue;
      const k = i * 4;
      if (selected.has(id)) { d[k] = 255; d[k + 1] = 225; d[k + 2] = 139; }
      else { d[k] = 162; d[k + 1] = 233; d[k + 2] = 180; }
    }
    ctx.putImageData(image, 0, 0); return;
  }
  if (state.view === 'mask') ctx.drawImage(maskView, 0, 0);
  if (state.view === 'polyt' || state.view === 'overlay') ctx.drawImage(polyt, 0, 0);
  if (state.view === 'dapi' || state.view === 'overlay') {
    ctx.globalCompositeOperation = state.view === 'overlay' ? 'screen' : 'source-over';
    ctx.drawImage(dapi, 0, 0); ctx.globalCompositeOperation = 'source-over';
  }
  if (state.view !== 'mask') {
    const p = ctx.getImageData(0, 0, 512, 512), d = p.data;
    for (let i = 0; i < labels.length; i++) {
      const id = labels[i];
      if (!id) continue;
      const edge = i % 512 < 511 && labels[i + 1] !== id || i < labels.length - 512 && labels[i + 512] !== id;
      if (edge && state.view === 'overlay') {
        const k = i * 4; d[k] = Math.max(d[k], 111); d[k + 1] = Math.max(d[k + 1], 206); d[k + 2] = Math.max(d[k + 2], 145);
      }
      if (selected.has(id)) { const k = i * 4; d[k] = Math.min(255, d[k] + 60); d[k + 1] = Math.min(255, d[k + 1] + 80); }
    }
    ctx.putImageData(p, 0, 0);
  }
}

function linkedNow() { return state.kind === 'mesh' && state.stage < 4; }
function realNow() { return state.kind === 'saved' && state.stage < 4 && samples.saved[state.index.saved]?.kind === 'mesh'; }
function sampleNow() { return state.kind === 'saved' ? samples.saved[state.index.saved] : samples[state.kind]?.[Math.min(state.index[state.kind], 3)]; }
async function changeSample(selectedId = 0) {
  const request = ++sampleRequest;
  state.selectedCell = selectedId; state.selectedPng = null;
  q('#cellReadout').textContent = selectedId ? `CELL ${String(selectedId).padStart(3, '0')} · LINKED 3D ID` : 'SELECT A CELL ↗';
  const total = linkedNow() ? linkedCuts.length : state.kind === 'saved' ? samples.saved.length : 4;
  q('#sliceControlValue').textContent = `${String(state.index[state.kind] + 1).padStart(2, '0')} / ${String(total).padStart(2, '0')}`;
  q('#sliceSlider').max = total - 1;
  q('#sliceSlider').value = state.index[state.kind];
  q('.slider-labels span:first-child').textContent = linkedNow() ? 'CUT 01' : state.kind === 'saved' ? 'IMAGE 01' : 'EXAMPLE 01';
  q('.slider-labels span:last-child').textContent = linkedNow() ? `CUT ${String(total).padStart(2, '0')}` : state.kind === 'saved' ? `IMAGE ${String(total).padStart(2, '0')}` : 'EXAMPLE 04';
  if (linkedNow()) {
    const cut = linkedCuts[state.index.mesh];
    sceneControls.setDepth(cut.layer);
    currentData = linkedData(cut);
    q('#sampleProvenance').textContent = `ONE SYNTHETIC 3D VOLUME · CUT ${String(cut.layer + 1).padStart(2, '0')} · ${cut.polygons.length} CELLS`;
    if (selectedId) q('#cellReadout').textContent = `CELL ${String(selectedId).padStart(3, '0')} · ${cut.areas[selectedId].toLocaleString()} PX²`;
    drawImageView(); updateStageText(); return;
  }
  const sample = sampleNow(); if (!sample) return;
  q('#sampleProvenance').textContent = state.stage === 5 ? 'REAL VALIDATION · SAMPLES 1 + 2' : `${state.kind === 'saved' ? `YOUR GALLERY IMAGE · ${sample.title.toUpperCase()}` : state.kind === 'mesh' ? 'SAVED MESH SECTION' : 'PROCEDURAL TISSUE'} · ${sample.source.toUpperCase()} · ${sample.cellCount} CELLS`;
  q('#savedOriginTitle').textContent = `${sample.kind === 'mesh' ? 'Mesh section' : 'Procedural tissue'} · ${sample.title}`;
  q('#savedOriginDetail').textContent = 'This saved mask, PolyT crop and DAPI crop form one aligned pair from the calibrated synthetic pretraining dataset.';
  q('#savedOriginRoute').textContent = sample.kind === 'mesh' ? 'MESH SECTION' : 'PROCEDURAL';
  q('#savedOriginCells').textContent = String(sample.cellCount);
  q('#savedOriginRenderer').textContent = sample.renderer.replace('render_', '');
  q('#savedOriginNote').textContent = sample.kind === 'mesh'
    ? 'The original source mesh is not loaded in this browser. The saved 2D mask and channels are the exact paired artifact.'
    : 'This mask was grown directly in 2D; there is no source mesh. The saved mask and channels are the exact paired artifact.';
  q('#imageCaption').textContent = 'Loading aligned crop…';
  currentData = null;
  ctx.clearRect(0, 0, 512, 512);
  try {
    const data = await loadSample(sample);
    if (request !== sampleRequest) return;
    currentData = data;
    drawImageView();
    updateStageText();
    if (state.kind === 'saved' && sample.kind === 'mesh' && !sceneControls.hasReal(sample.id)) {
      q('#sceneNoteText').textContent = 'Loading the real 3D cells…';
      const mesh = await loadRealMesh(sample.id).catch(error => { console.error(error); return null; });
      if (request !== sampleRequest) return;
      if (!mesh) { q('#sceneNoteText').textContent = 'The real 3D cells could not be loaded'; return; }
      sceneControls.showReal(mesh, data.mask);
      drawImageView();
      updateStageText();
    }
  } catch (error) {
    if (request !== sampleRequest) return;
    q('#imageCaption').textContent = 'This saved crop could not be loaded.';
    console.error(error);
  }
}
function setView(view, sync = true) {
  state.view = view;
  qa('.view-tab').forEach(el => { el.classList.toggle('active', el.dataset.view === view); el.setAttribute('aria-pressed', el.dataset.view === view); });
  if (sync) drawImageView();
}
function updateStageText() {
  const s = STAGES[state.stage];
  const savedMaskStage = !linkedNow() && (state.stage === 1 || state.stage === 2);
  q('#stageCounter').textContent = String(state.stage + 1).padStart(2, '0');
  q('#stageEyebrow').textContent = savedMaskStage && state.stage === 1 ? 'NEXT, THE BOUNDARIES' : s.eyebrow;
  q('#stageTitle').textContent = savedMaskStage && state.stage === 1 ? 'Trace every cell wall.' : s.title;
  const proceduralDescriptions = [
    'This route never builds a 3D object. Cells are grown directly in 2D by repeated division, so the saved mask at left is already the 2D result. Click a cell on either side to inspect it.',
    'This route has no 3D cut. The right panel previews boundaries extracted from a saved procedural mask.',
    'The saved procedural mask assigns an integer ID to each cell. Click a region to inspect its saved label and area.',
    'This saved mask was rendered by the calibrated training pipeline into aligned PolyT and DAPI crops. Toggle the channels to inspect the pair.',
  ];
  const savedDescriptions = [
    'This is the gallery image you picked: one of the 600 training pairs (a PolyT + DAPI image and its cell mask). This procedural mask was grown in 2D; its details are recorded at left.',
    'The saved mask contains the section produced offline. These boundary lines are extracted from that mask for viewing; this page does not recut its original source mesh.',
    'This is the exact integer mask paired with the selected PolyT and DAPI crops. Click a cell to inspect its saved label and area.',
    'These are your gallery image’s actual calibrated PolyT and DAPI crops. Toggle the channels; their cell labels come from the same saved mask.',
  ];
  const realDescriptions = [
    'This is the gallery image you picked: one of the 600 training pairs, cut from the real 3D callus mesh. At left are the mesh cells behind this crop, cut at the recorded plane; the cut face carries the saved mask. Click a cell on either side.',
    'The plane at left is the exact cut that produced this mask. These boundary lines are extracted from the saved mask at that plane.',
    'Each region in the saved mask is the cross-section of one 3D mesh cell. Click a region or a 3D cell to see the link; a curved cell can be cut into two regions.',
  ];
  q('#stageDescription').textContent = realNow() && state.stage < 3 ? realDescriptions[state.stage]
    : state.kind === 'saved' && state.stage < 4 ? savedDescriptions[state.stage]
    : state.kind === 'saved' && state.stage === 4 ? 'Your gallery image was one of 600 calibrated synthetic pairs used in pretraining. The model then fine-tuned on 87 real DEV crops. Its validation score reflects the whole recipe, not this image alone.'
    : state.kind === 'procedural' && state.stage < 4 ? proceduralDescriptions[state.stage]
    : state.kind === 'procedural' && state.stage === 4 ? 'These procedural examples already come from the calibrated training dataset. Cellpose-SAM pretrained on 600 saved synthetic pairs, then fine-tuned on 87 annotated real DEV crops.'
    : s.description;
  q('#imageTitle').textContent = savedMaskStage && state.stage === 1 ? 'Boundaries in the saved mask' : s.imageTitle;
  q('#imageCaption').textContent = state.stage === 4 ? state.kind === 'mesh' ? 'Different mask from step 4; this saved calibrated pair was used in pretraining.' : 'This selected calibrated pair was used in pretraining.'
    : (state.kind === 'procedural' || state.kind === 'saved') && state.stage === 3 ? 'Saved calibrated PolyT and DAPI from this selected mask; display contrast is lifted.'
    : savedMaskStage ? state.stage === 1 ? 'Boundary lines extracted from the saved integer mask.' : 'Each colored region is one integer label in the saved mask.'
    : s.caption;
  q('#nextStage').textContent = state.stage === STAGES.length - 1 ? '↶' : '→';
  q('#nextStage').setAttribute('aria-label', state.stage === STAGES.length - 1 ? 'Restart workflow' : 'Next workflow stage');
  const validation = state.stage === 5;
  q('#validationPanel').hidden = !validation;
  q('#imageStage').hidden = validation;
  q('.view-tabs').hidden = state.stage < 3 || validation;
  q('#cellReadout').hidden = validation || state.stage === 1;
  q('#imageStage').classList.toggle('no-select', state.stage === 1);
  const lateStage = state.stage >= 4;
  q('#dataHandoff').hidden = !(state.stage === 4 && state.kind === 'mesh');
  q('#threeWrap').hidden = lateStage || !(state.kind === 'mesh' || realNow());
  q('#flatOrigin').hidden = lateStage || state.kind !== 'procedural';
  q('#savedOrigin').hidden = lateStage || state.kind !== 'saved' || realNow();
  q('#processPanel').hidden = !lateStage;
  q('#trainingFlow').hidden = state.stage !== 4;
  q('#validationFlow').hidden = state.stage !== 5;
  q('.source-tabs').hidden = q('.source-hint').hidden = lateStage;
  q('.slice-control').hidden = lateStage;
  q('#sceneDisclaimer').hidden = lateStage || (state.kind === 'saved' && !realNow());
  q('#sceneKicker').textContent = lateStage ? 'WHAT THE MODEL SEES' : realNow() ? 'REAL CALLUS MESH · RECORDED CUT' : state.kind === 'saved' ? 'PAIR PROVENANCE' : state.kind === 'mesh' ? 'LINKED SYNTHETIC 3D CELLS' : 'SAVED MASK · GROWN IN 2D';
  q('#imageKicker').textContent = state.stage === 5 ? 'RECORDED REAL VALIDATION SCORE' : state.stage === 4 ? 'SAVED TRAINING PAIR' : state.kind === 'saved' ? 'SELECTED GENERATED ARTIFACT' : linkedNow() ? state.stage === 3 ? 'ILLUSTRATIVE CHANNELS · EXACT MASK' : 'EXACT CUT · SAME CELL IDS' : 'SAVED SYNTHETIC ARTIFACT';
  q('#geometryTitle').textContent = state.stage === 4 ? 'Two-stage training' : state.stage === 5 ? 'Real-image validation' : realNow() ? 'The 3D cells behind this crop' : state.kind === 'saved' ? 'Where this pair came from' : state.kind === 'mesh' ? 'One 3D tissue, six cuts' : 'A tissue grown in 2D';
  q('#representationBridge').textContent = state.stage === 5
    ? 'The selected image was part of synthetic pretraining. These recorded scores compare full model recipes on real VAL 1 + 2, not individual images.'
    : state.stage === 4
      ? state.kind === 'mesh' ? 'The linked demo ends here. This view switches to an actual saved calibrated image–mask pair from the training dataset.' : state.kind === 'saved' ? 'Left: the offline training recipe · Right: your selected image, one of the 600 pretraining pairs.' : 'Left: the offline training recipe · Right: one saved synthetic training image.'
      : realNow()
        ? 'Left: the real 3D callus cells behind this training crop, cut at the recorded plane · Right: the saved mask and channels from that cut.'
      : state.kind === 'saved'
        ? 'Your gallery image stays in view through its mask, channels, and training step. Validation measures the full training recipe.'
      : state.kind === 'mesh'
        ? 'Left and right use the same labeled synthetic cells. Select a 3D cell to locate its matching region in this exact 2D cut.'
        : 'No 3D-to-2D cut on this route: the mask is grown in 2D. Left and right show the same saved training mask.';
  if (currentData) q('#sampleProvenance').textContent = state.stage === 5 ? 'REAL VALIDATION · SAMPLES 1 + 2' : linkedNow() ? `ONE SYNTHETIC 3D VOLUME · CUT ${String(state.index.mesh + 1).padStart(2, '0')} · ${linkedCuts[state.index.mesh].polygons.length} CELLS` : `${state.stage === 4 ? 'ACTUAL TRAINING PAIR' : state.kind === 'saved' ? `YOUR GALLERY IMAGE · ${sampleNow().title.toUpperCase()}` : state.kind === 'mesh' ? 'SAVED MESH SECTION' : 'PROCEDURAL TISSUE'} · ${sampleNow().source.toUpperCase()} · ${sampleNow().cellCount} CELLS`;
  if (!realNow()) q('#sceneNoteText').textContent = 'Click a cell · drag to rotate · scroll to zoom';
  q('#sliceControlLabel').textContent = linkedNow() ? 'CUT DEPTH · SAME VOLUME' : state.kind === 'saved' ? 'SWITCH GALLERY IMAGE' : 'SAVED EXAMPLE';
  q('#sceneDisclaimer').textContent = realNow()
    ? 'Real cells from the MorphoGraphX callus mesh, simplified for the browser. Re-cutting the full-resolution cells at this plane reproduces the saved mask on over 99.99% of cell pixels.'
    : state.kind === 'mesh'
    ? 'This synthetic 3D volume and the 2D mask share geometry and IDs. The browser fluorescence is an illustrative preview; the saved training image appears at step 5.'
    : 'Procedural tissue is grown by repeated cell division directly in 2D, so nothing is sliced. Both panels show the same saved training mask.';
  sceneControls.setKind(state.kind); sceneControls.setStage(state.stage);
}
function setStage(index) {
  const wasLinked = linkedNow();
  state.stage = index;
  qa('.step-button').forEach(el => { el.classList.toggle('active', Number(el.dataset.stage) === index); el.setAttribute('aria-current', Number(el.dataset.stage) === index ? 'step' : 'false'); });
  setView(STAGES[index].view, true);
  updateStageText();
  if (wasLinked !== linkedNow()) { sceneControls.clearSelection(); changeSample(); }
}

qa('.step-button').forEach(el => el.addEventListener('click', () => setStage(Number(el.dataset.stage))));
function refreshGallerySelection() {
  qa('.sample-card').forEach((card, index) => {
    const active = state.kind === 'saved' && state.index.saved === index;
    card.classList.toggle('active', active);
    card.setAttribute('aria-pressed', String(active));
  });
}
function chooseSavedPair(index) {
  state.kind = 'saved'; state.index.saved = index; state.picked = true;
  qa('.source-tab').forEach(tab => { const active = tab.dataset.kind === 'saved'; tab.classList.toggle('active', active); tab.setAttribute('aria-pressed', String(active)); });
  sceneControls.clearSelection();
  setStage(0); changeSample(); refreshGallerySelection();
  q('#explorer').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
function renderSampleGallery() {
  const holder = q('#sampleGallery'); holder.replaceChildren();
  samples.saved.forEach((sample, index) => {
    const card = document.createElement('button'); card.type = 'button'; card.className = 'sample-card';
    card.setAttribute('aria-label', `Follow ${sample.kind === 'mesh' ? 'mesh section' : 'procedural tissue'} ${sample.title}, ${sample.cellCount} cells`);
    const preview = document.createElement('canvas'); preview.width = preview.height = 128;
    const kicker = document.createElement('span'); kicker.className = 'sample-card-kicker'; kicker.textContent = sample.kind === 'mesh' ? 'MESH SECTION' : 'PROCEDURAL TISSUE';
    const title = document.createElement('strong'); title.textContent = sample.title;
    const detail = document.createElement('small'); detail.textContent = `${sample.cellCount} cells · calibrated pair`;
    card.append(preview, kicker, title, detail); card.addEventListener('click', () => chooseSavedPair(index)); holder.append(card);
    loadSample(sample).then(data => {
      const ctx = preview.getContext('2d'); ctx.drawImage(data.polyt, 0, 0, 128, 128);
      ctx.globalCompositeOperation = 'screen'; ctx.drawImage(data.dapi, 0, 0, 128, 128); ctx.globalCompositeOperation = 'source-over';
    }).catch(() => { detail.textContent = 'Preview unavailable'; });
  });
  refreshGallerySelection();
}
qa('.source-tab').forEach(el => el.addEventListener('click', () => {
  if (el.dataset.kind === 'saved' && !state.picked) { q('#examples').scrollIntoView({ behavior: 'smooth', block: 'start' }); return; }
  state.kind = el.dataset.kind;
  qa('.source-tab').forEach(tab => { tab.classList.toggle('active', tab === el); tab.setAttribute('aria-pressed', tab === el); });
  updateStageText(); changeSample(); refreshGallerySelection();
}));
qa('.view-tab').forEach(el => el.addEventListener('click', () => setView(el.dataset.view)));
q('#sliceSlider').addEventListener('input', event => { sceneControls.clearSelection(); state.index[state.kind] = Number(event.target.value); changeSample(); refreshGallerySelection(); });
q('#nextStage').addEventListener('click', () => setStage((state.stage + 1) % STAGES.length));
function pickCell(canvas, event) {
  if (!currentData || state.stage === 1 || state.stage === 5) return;
  const rect = canvas.getBoundingClientRect();
  const x = Math.min(511, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * 512)));
  const y = Math.min(511, Math.max(0, Math.floor((event.clientY - rect.top) / rect.height * 512)));
  const id = currentData.labels[y * 512 + x];
  if (realNow()) { if (id) sceneControls.selectRealPng(id); else { sceneControls.clearSelection(); q('#cellReadout').textContent = 'UNASSIGNED BACKGROUND'; } return; }
  state.selectedCell = id; state.selectedPng = null;
  if (currentData.linked) sceneControls.selectCell(id);
  q('#cellReadout').textContent = id ? `CELL ${String(id).padStart(3, '0')} · ${currentData.areas[id].toLocaleString()} PX²` : 'UNASSIGNED BACKGROUND';
  drawImageView();
}
imageCanvas.addEventListener('click', event => pickCell(imageCanvas, event));
flatCanvas.addEventListener('click', event => pickCell(flatCanvas, event));

sceneControls = buildScene();
fetch('./assets/samples.json').then(response => { if (!response.ok) throw new Error(`Sample list: ${response.status}`); return response.json(); }).then(data => {
  samples.mesh = data.samples.filter(x => x.kind === 'mesh');
  samples.procedural = data.samples.filter(x => x.kind === 'procedural');
  if (samples.mesh.length !== 4 || samples.procedural.length !== 4) throw new Error('Expected four examples per source');
  samples.saved = data.samples;
  renderSampleGallery();
  const requestedStage = Number(new URLSearchParams(location.search).get('stage'));
  if (requestedStage >= 1 && requestedStage <= STAGES.length) setStage(requestedStage - 1);
  else updateStageText();
  changeSample();
}).catch(error => { q('#sampleProvenance').textContent = 'ARTIFACTS UNAVAILABLE'; q('#imageCaption').textContent = 'Could not load saved examples.'; console.error(error); });
