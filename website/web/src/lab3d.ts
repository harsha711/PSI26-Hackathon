/** 3D rendering lab (web/lab3d.html, dev only): the same callus data, the same camera, different ways to build and
 *  draw it. Geometry from web/scripts/mesh_lab.py. Not imported by the app.
 *
 *  ?v=1  current app view (78-triangle cells, 8 % shrink, cut cells coloured)
 *  ?v=2  painted surface: the tissue's real outer skin, one continuous surface, each cell's patch coloured
 *  ?v=3  painted surface, cut open, the cut face capped with the real section (walls as lines)
 *  ?v=4  every cell as a full-detail solid, no shrink, cut open, capped with the same real section
 *  ?v=5  painted surface, smoothed (Taubin; how far points moved is in lab.json)   ?v=6  smoothed + cut open
 *  &ao=0 turns ambient occlusion (GTAO) off · &edges=0 turns cell-boundary lines off · &view=close zooms in */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js'
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'

const q = new URLSearchParams(location.search)
const V = q.get('v') ?? '2'
const AO = q.get('ao') !== '0'
const EDGES = q.get('edges') !== '0' && V !== '1'
const VIEW = q.get('view') ?? 'overview'
const D = '/data/mesh-lab/'
const NAMES: Record<string, string> = {
  '1': 'Current app view', '2': 'Painted surface', '3': 'Painted surface, cut open', '4': 'Full-detail cells, cut open',
  '5': 'Painted surface, smoothed', '6': 'Painted surface, smoothed, cut open',
}
const CUT = ['1', '3', '4', '6'].includes(V)
const CAPPED = ['3', '4', '6'].includes(V)

type Buf = { file: string; dtype: string; shape: number[] }
type Part = { position: Buf; normal: Buf; id: Buf; index: Buf; triangles: number; cells: number }
type Lab = { normal: number[]; offset: number; lut: number[][]; cap: { file: string; corners: Record<'tl' | 'tr' | 'bl' | 'br', number[]> }
  skin: Part; skin_s: Part; solid: Part; smoothing: { shift_um: { median: number; p95: number; max: number }; voxel_um: number } }

async function load(b: Buf) {
  const buf = await (await fetch(D + b.file)).arrayBuffer()
  const T = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array }[b.dtype as 'float32' | 'uint16' | 'uint32']
  return new T(buf)
}

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.setSize(innerWidth, innerHeight)
renderer.toneMapping = THREE.ACESFilmicToneMapping
renderer.toneMappingExposure = 1.05
document.body.appendChild(renderer.domElement)

const scene = new THREE.Scene()
scene.background = new THREE.Color('#0d1412')
const camera = new THREE.PerspectiveCamera(34, innerWidth / innerHeight, 1, 6000)
const target = new THREE.Vector3(0, 0, -25)
camera.position.set(470, -415, 570)
if (VIEW === 'close') { target.set(40, -30, 0); camera.position.set(190, -150, 230) }
if (VIEW === 'side') { target.set(10, 0, -10); camera.position.set(560, -520, 230) }
camera.lookAt(target)
const controls = new OrbitControls(camera, renderer.domElement)
controls.target.copy(target)
controls.enableDamping = true

scene.add(new THREE.HemisphereLight('#ffffff', '#24302c', 0.75))
const key = new THREE.DirectionalLight('#ffffff', 2.1)
key.position.set(260, -120, 600)
scene.add(key)
const rim = new THREE.DirectionalLight('#cfe6ff', 0.45)
rim.position.set(-400, 300, -100)
scene.add(rim)

const hud = document.getElementById('hud')!
const status = (s: string) => { hud.innerHTML = `<b>${V}. ${NAMES[V]}</b>${s}` }

/** cell id (uint16 per vertex) → flat colour per cell; back faces drawn unlit in the cell colour (a cut cell looks solid) */
function cellMaterial(flatBack: boolean) {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0, side: THREE.DoubleSide })
  if (flatBack) m.onBeforeCompile = (s) => {
    s.fragmentShader = s.fragmentShader.replace('#include <opaque_fragment>',
      '#include <opaque_fragment>\nif (!gl_FrontFacing) gl_FragColor = vec4(vColor.rgb * 0.82, 1.0);')
  }
  return m
}

function geometry(lab: Lab, pos: Float32Array, nrm: Float32Array, id: Uint16Array, idx: Uint32Array) {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  g.setAttribute('normal', new THREE.BufferAttribute(nrm, 3))
  g.setAttribute('cid', new THREE.BufferAttribute(id, 1))
  const lin = lab.lut.map(([r, gg, b]) => new THREE.Color().setRGB(r / 255, gg / 255, b / 255, THREE.SRGBColorSpace))
  const col = new Float32Array(id.length * 3)
  for (let i = 0; i < id.length; i++) { const c = lin[id[i]]; col[3 * i] = c.r; col[3 * i + 1] = c.g; col[3 * i + 2] = c.b }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3))
  g.setIndex(new THREE.BufferAttribute(idx, 1))
  return g
}

// cell-id pass for boundary lines: ids rendered to a texture, lines drawn where neighbouring pixels differ
const idMaterial = new THREE.ShaderMaterial({
  clipping: true, side: THREE.DoubleSide,
  vertexShader: `attribute float cid; varying float vId;
    #include <clipping_planes_pars_vertex>
    void main() { vId = cid; vec4 mvPosition = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mvPosition;
    #include <clipping_planes_vertex>
    }`,
  fragmentShader: `varying float vId;
    #include <clipping_planes_pars_fragment>
    void main() {
    #include <clipping_planes_fragment>
    float id = floor(vId + 0.5); gl_FragColor = vec4(mod(id, 256.0) / 255.0, floor(id / 256.0) / 255.0, 1.0, 1.0); }`,
})
const idTarget = new THREE.WebGLRenderTarget(1, 1, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })
const edgePass = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, tId: { value: idTarget.texture }, px: { value: new THREE.Vector2() },
    line: { value: new THREE.Color('#eef5f1') }, strength: { value: 0.72 } },
  vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `uniform sampler2D tDiffuse; uniform sampler2D tId; uniform vec2 px; uniform vec3 line; uniform float strength; varying vec2 vUv;
    void main() {
      vec4 c = texture2D(tDiffuse, vUv);
      // soft, antialiased boundary: share of the 8 neighbours that belong to another cell
      vec3 a = texture2D(tId, vUv).rgb; float k = 0.0;
      for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        if (i == 0 && j == 0) continue;
        vec3 o = texture2D(tId, vUv + vec2(float(i), float(j)) * px).rgb;
        if ((a.b > 0.5 || o.b > 0.5) && distance(a, o) > 0.001) k += 1.0;
      }
      gl_FragColor = vec4(mix(c.rgb, line, strength * smoothstep(0.0, 4.0, k)), c.a);
    }`,
})

// the cap (the real section on the cut face) is drawn last, over the shaded tissue: it faces the camera and nothing
// kept by the cut lies in front of it, so no depth test is needed and the AO / boundary passes never see it
const capScene = new THREE.Scene()
const capPass = new RenderPass(capScene, camera)
capPass.clear = false
capPass.clearDepth = true

const w = innerWidth, h = innerHeight, pr = renderer.getPixelRatio()
const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(w * pr, h * pr, { type: THREE.HalfFloatType, samples: 4 }))
composer.addPass(new RenderPass(scene, camera))
const gtao = new GTAOPass(scene, camera, w, h)
gtao.updateGtaoMaterial({ radius: 9, distanceExponent: 1.6, thickness: 4, scale: 1.25, samples: 16 })
gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 })
if (AO) composer.addPass(gtao)
if (EDGES) composer.addPass(edgePass)
composer.addPass(capPass)
composer.addPass(new OutputPass())
idTarget.setSize(w * pr, h * pr)
edgePass.uniforms.px.value.set(1 / (w * pr), 1 / (h * pr))
edgePass.uniforms.tId.value = idTarget.texture        // ShaderPass clones uniforms and drops render-target textures

let idObjects: THREE.Object3D[] = []
const hidden: THREE.Object3D[] = []

async function build() {
  status('<br>loading…')
  const lab: Lab = await (await fetch(D + 'lab.json')).json()
  const n = new THREE.Vector3(...lab.normal)
  const cut = new THREE.Plane(n.clone().negate(), lab.offset)          // keeps the side below the cut
  if (CUT) renderer.clippingPlanes = [cut]

  if (V === '1') {
    const gltf = await new GLTFLoader().loadAsync('/data/mesh/callus.glb')
    const on = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.78, metalness: 0, side: THREE.DoubleSide })
    const off = new THREE.MeshStandardMaterial({ color: '#5b6763', roughness: 0.92, metalness: 0, side: THREE.DoubleSide })
    const v = new THREE.Vector3()
    gltf.scene.updateMatrixWorld(true)
    gltf.scene.traverse((o) => {
      const m = o as THREE.Mesh
      if (!m.isMesh) return
      if (!m.geometry.attributes.normal) m.geometry.computeVertexNormals()
      const p = m.geometry.attributes.position
      let lo = Infinity, hi = -Infinity
      for (let i = 0; i < p.count; i++) { const d = v.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld).dot(n); lo = Math.min(lo, d); hi = Math.max(hi, d) }
      m.material = lab.offset >= lo && lab.offset <= hi ? on : off
    })
    scene.add(gltf.scene)
    status(`<br>78 triangles per cell, cells shrunk 8 %, cut cells coloured, others grey`)
    return
  }
  const part = V === '4' ? lab.solid : V === '5' || V === '6' ? lab.skin_s : lab.skin
  const [pos, nrm, id, idx] = await Promise.all([load(part.position), load(part.normal), load(part.id), load(part.index)])
  const mesh = new THREE.Mesh(geometry(lab, pos as Float32Array, nrm as Float32Array, id as Uint16Array, idx as Uint32Array), cellMaterial(V === '4'))
  scene.add(mesh)
  idObjects = [mesh]
  if (CAPPED) {
    const tex = await new THREE.TextureLoader().loadAsync(D + lab.cap.file)
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = 8
    const c = lab.cap.corners, lift = n.clone().multiplyScalar(-0.05)
    const P = (k: 'tl' | 'tr' | 'bl' | 'br') => new THREE.Vector3(...c[k]).add(lift)
    const g = new THREE.BufferGeometry().setFromPoints([P('tl'), P('tr'), P('bl'), P('br')])
    g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0], 2))
    g.setIndex([0, 2, 1, 2, 3, 1])
    const capMesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: tex, transparent: true, alphaTest: 0.5, side: THREE.DoubleSide, depthTest: false }))
    capScene.add(capMesh)
  }
  const geo = V === '5' || V === '6'
    ? `smoothed: points moved ${lab.smoothing.shift_um.median} µm median, max ${lab.smoothing.shift_um.max} µm (voxel ${lab.smoothing.voxel_um} µm)`
    : 'original geometry, not smoothed'
  status(`<br>${part.triangles.toLocaleString()} triangles · ${part.cells.toLocaleString()} cells · ${geo}` +
    `<br>${AO ? 'ambient occlusion on' : 'ambient occlusion off'} · ${EDGES ? 'cell boundaries on' : 'cell boundaries off'}`)
}

let frames = 0, t0 = 0
function tick() {
  controls.update()
  if (EDGES && idObjects.length) {
    const bg = scene.background; scene.background = null
    hidden.forEach((o) => (o.visible = false))
    scene.overrideMaterial = idMaterial
    renderer.setRenderTarget(idTarget); renderer.setClearColor(0x000000, 0); renderer.clear(); renderer.render(scene, camera)
    scene.overrideMaterial = null; renderer.setRenderTarget(null)
    hidden.forEach((o) => (o.visible = true)); scene.background = bg
  }
  composer.render()
  frames++
  if (frames === 30) t0 = performance.now()
  if (frames === 150) (window as unknown as { __fps: number }).__fps = Math.round(120000 / (performance.now() - t0))
  if (frames === 40) (window as unknown as { __ready: boolean }).__ready = true
  requestAnimationFrame(tick)
}

build().then(() => requestAnimationFrame(tick)).catch((e) => status(`<br>failed: ${e}`))
