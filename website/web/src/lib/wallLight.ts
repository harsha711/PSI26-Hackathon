/** The 3D tissue view's renderer (Make data → Source). Geometry from web/scripts/tissue3d_assets.py.
 *  Every cell is a closed shell. Four passes per frame:
 *    1. ID pass:    which cell is under each pixel, and whether it's the cut face
 *    2. colour pass: the cells lit like the rest of the app (standard material, hemisphere + key + rim light);
 *                    the cut face is the exact cross-section of every cell, filled flat
 *    3. GTAO:       ambient occlusion for depth (not on the cut face)
 *    4. composite:  AO, then wall lines wherever the cell under the pixel changes (constant width on screen), ACES
 *  The cut keeps the side n·p ≤ offset (n points toward the viewer), the same convention as the recorded cuts. */
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js'

export type CellStat = { label: number; volume: number; diameter: number; elongation: number; depth: number; neighbours: number; outer: boolean; color: number[] }
export type TissueData = { meta: { lo: number[]; hi: number[]; cells: number; stats: CellStat[] }; pos: Float32Array; idx: Uint32Array; cell: Uint16Array }
export type ColorMode = 'size' | 'elongation' | 'depth' | 'neighbours'
export type CapLook = 'cells' | 'membrane'

/** the app's size colours: viridis from 1.0 (small, light) down to 0.18 (large, dark), as in export_assets.py */
export const RAMP = ['#fde724', '#92d741', '#38b976', '#1f928c', '#2f6a8d', '#423d84']
export const MODES: Record<ColorMode, { label: string; title: string; unit: string; digits: number }> = {
  size: { label: 'Size', title: 'Cell size', unit: 'µm', digits: 0 },
  elongation: { label: 'Elongation', title: 'Elongation (long ÷ short axis)', unit: '', digits: 1 },
  depth: { label: 'Depth', title: 'Depth below the tissue surface', unit: 'µm', digits: 0 },
  neighbours: { label: 'Neighbors', title: 'Touching neighbors', unit: '', digits: 0 },
}
const STILL = location.search.includes('still')       // ?still: no slice-in animation (screenshots)
const KEY: Record<ColorMode, keyof CellStat> = { size: 'diameter', elongation: 'elongation', depth: 'depth', neighbours: 'neighbours' }

export async function loadTissue(base: string, name: string): Promise<TissueData> {
  const meta = await (await fetch(`${base}${name}.json`)).json()
  const bin = async (k: string) => (await fetch(base + meta.files[k])).arrayBuffer()
  const [p, i, c] = await Promise.all([bin('pos'), bin('idx'), bin('cell')])
  const q = new Uint16Array(p), pos = new Float32Array(q.length)
  for (let k = 0; k < q.length; k++) { const a = k % 3; pos[k] = meta.lo[a] + (q[k] / 65535) * (meta.hi[a] - meta.lo[a]) }
  return { meta, pos, idx: new Uint32Array(i), cell: new Uint16Array(c) }
}

// colours are used as stored, like the app's vertex-coloured model did, so the 3D view keeps its look
const raw = (hex: string) => { const c = new THREE.Color(); c.setHex(parseInt(hex.slice(1), 16), THREE.LinearSRGBColorSpace); return c }
const RAMP_C = RAMP.map(raw)
function ramp(t: number) {
  t = Math.min(1, Math.max(0, t)) * (RAMP_C.length - 1)
  const i = Math.min(RAMP_C.length - 2, Math.floor(t))
  return RAMP_C[i].clone().lerp(RAMP_C[i + 1], t - i)
}
const pct = (v: number[], p: number) => { const s = [...v].sort((a, b) => a - b); return s[Math.floor(p * (s.length - 1))] }

const ACES = /* glsl */ `
  vec3 rrtOdt(vec3 v) { vec3 a = v * (v + 0.0245786) - 0.000090537; vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081; return a / b; }
  vec3 aces(vec3 c, float exposure) {
    const mat3 I = mat3(vec3(0.59719, 0.07600, 0.02840), vec3(0.35458, 0.90834, 0.13383), vec3(0.04823, 0.01566, 0.83777));
    const mat3 O = mat3(vec3(1.60475, -0.10208, -0.00327), vec3(-0.53108, 1.10813, -0.07276), vec3(-0.07367, -0.00605, 1.07602));
    return clamp(O * rrtOdt(I * (c * exposure / 0.6)), 0.0, 1.0);
  }
  vec3 toSRGB(vec3 c) { return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, 12.92 * c, step(c, vec3(0.0031308))); }`

export class WallLight {
  readonly range: Record<ColorMode, [number, number]>
  onHover: (cell: CellStat | null, x: number, y: number) => void = () => {}
  private renderer: THREE.WebGLRenderer
  private scene = new THREE.Scene()
  private quadScene = new THREE.Scene()
  private quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1)
  private camera: THREE.PerspectiveCamera
  private controls: OrbitControls
  private mesh: THREE.Mesh
  private capMesh: THREE.Mesh
  private capGeom = new THREE.BufferGeometry()
  private colorMat: THREE.MeshStandardMaterial
  private idMat: THREE.ShaderMaterial
  private capIdMat: THREE.ShaderMaterial
  private capColorMat: THREE.ShaderMaterial
  private comp: THREE.ShaderMaterial
  private rtID: THREE.WebGLRenderTarget
  private rtColor: THREE.WebGLRenderTarget
  private gtao: GTAOPass
  private colorData: Float32Array
  private colorTex: THREE.DataTexture
  private shared: Record<string, THREE.IUniform>
  private plane = new THREE.Plane()
  private cut: { n: THREE.Vector3; target: number; shown: number } | null = null
  private capKey = ''
  private dist = new Float32Array(0)
  private dirty = true
  private raf = 0
  private last = performance.now()
  private hoverXY: [number, number] | null = null
  private hoverMoved = false
  private selected = -1
  private idBuf = new Uint8Array(4)
  private ro: ResizeObserver
  private stats: CellStat[]

  constructor(private canvas: HTMLCanvasElement, private data: TissueData) {
    this.stats = data.meta.stats
    const N = this.stats.length
    this.range = Object.fromEntries((Object.keys(KEY) as ColorMode[]).map((m) => {
      const v = this.stats.map((s) => s[KEY[m]] as number)
      return [m, [pct(v, 0.02), pct(v, 0.98)]]
    })) as Record<ColorMode, [number, number]>

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    this.renderer.setClearColor(0x000000, 0)

    const geom = new THREE.BufferGeometry()
    geom.setAttribute('position', new THREE.BufferAttribute(data.pos, 3))
    geom.setAttribute('cell', new THREE.BufferAttribute(data.cell, 1))
    geom.setIndex(new THREE.BufferAttribute(data.idx, 1))
    geom.computeVertexNormals()
    geom.computeBoundingSphere()
    const R = geom.boundingSphere!.radius

    this.camera = new THREE.PerspectiveCamera(34, 1, 1, 6000)
    this.camera.position.set(470, -415, 570)
    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.target.set(0, 0, -25)
    this.controls.enableDamping = true
    this.controls.enablePan = false
    this.controls.minDistance = 200
    this.controls.maxDistance = Math.max(1400, R * 6)
    this.controls.addEventListener('change', () => { this.dirty = true })

    this.colorData = new Float32Array(N * 4)
    this.colorTex = new THREE.DataTexture(this.colorData, N, 1, THREE.RGBAFormat, THREE.FloatType)
    this.shared = {
      tColors: { value: this.colorTex }, selected: { value: -1 }, capSignal: { value: 0 },
      capColor: { value: raw('#0f1a16') }, accent: { value: raw('#ffb454') },
    }

    // the app's material and lights; the colour comes from a per-cell texture, so the colour modes can change it
    this.colorMat = new THREE.MeshStandardMaterial({ roughness: 0.62, metalness: 0 })
    this.colorMat.onBeforeCompile = (s) => {
      Object.assign(s.uniforms, this.shared)
      s.vertexShader = s.vertexShader
        .replace('#include <common>', '#include <common>\nattribute float cell;\nflat varying int vCell;')
        .replace('#include <begin_vertex>', '#include <begin_vertex>\nvCell = int(cell + 0.5);')
      s.fragmentShader = s.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform sampler2D tColors;\nuniform int selected;\nuniform vec3 accent;\nflat varying int vCell;')
        .replace('#include <color_fragment>', 'diffuseColor.rgb = vCell == selected ? accent : texelFetch(tColors, ivec2(vCell, 0), 0).rgb;')
        .replace('#include <opaque_fragment>', `#include <opaque_fragment>
          if (selected >= 0 && vCell != selected) { float l = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722)); gl_FragColor.rgb = mix(gl_FragColor.rgb, vec3(l), 0.75) * 0.42; }`)
    }
    this.scene.add(new THREE.HemisphereLight('#ffffff', '#24302c', 0.75))
    const key = new THREE.DirectionalLight('#ffffff', 2.1); key.position.set(260, -120, 600); this.scene.add(key)
    const rim = new THREE.DirectionalLight('#cfe6ff', 0.45); rim.position.set(-400, 300, -100); this.scene.add(rim)

    const vert = /* glsl */ `
      attribute float cell;
      flat varying int vCell;
      #include <clipping_planes_pars_vertex>
      void main() {
        vCell = int(cell + 0.5);
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        #include <clipping_planes_vertex>
      }`
    const idFrag = /* glsl */ `
      uniform float isCap;
      flat varying int vCell;
      #include <clipping_planes_pars_fragment>
      void main() {
        #include <clipping_planes_fragment>
        float id = float(vCell + 1);
        gl_FragColor = vec4(mod(id, 256.0) / 255.0, floor(id / 256.0) / 255.0, isCap, 1.0);
      }`
    const capFrag = /* glsl */ `
      uniform sampler2D tColors;
      uniform int selected;
      uniform float capSignal;
      uniform vec3 capColor, accent;
      flat varying int vCell;
      void main() {
        bool sel = vCell == selected;
        // the cut face shows the colours decoded as sRGB, exactly as the 2D cell map beside it shows them
        vec3 c = texelFetch(tColors, ivec2(vCell, 0), 0).rgb;
        vec3 base = sel ? accent : mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
        vec3 col = capSignal > 0.5 && !sel ? capColor : base;
        if (selected >= 0 && !sel) { float l = dot(col, vec3(0.2126, 0.7152, 0.0722)); col = mix(col, vec3(l), 0.75) * 0.42; }
        gl_FragColor = vec4(col, 1.0);
      }`
    const mk = (frag: string, cap: boolean) => new THREE.ShaderMaterial({
      uniforms: { ...this.shared, isCap: { value: cap ? 1 : 0 } }, vertexShader: vert, fragmentShader: frag,
      side: cap ? THREE.DoubleSide : THREE.FrontSide, clipping: !cap,
    })
    this.idMat = mk(idFrag, false)
    this.capIdMat = mk(idFrag, true)
    this.capColorMat = mk(capFrag, true)

    this.mesh = new THREE.Mesh(geom, this.colorMat)
    this.capMesh = new THREE.Mesh(this.capGeom, this.capColorMat)
    this.capMesh.frustumCulled = false
    this.capMesh.visible = false
    this.scene.add(this.mesh, this.capMesh)

    this.rtID = new THREE.WebGLRenderTarget(1, 1, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthTexture: new THREE.DepthTexture(1, 1) })
    this.rtColor = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 })
    this.gtao = new GTAOPass(this.scene, this.camera, 1, 1)
    this.gtao.output = GTAOPass.OUTPUT.Off
    this.gtao.updateGtaoMaterial({ radius: 9, distanceExponent: 1.6, thickness: 4, scale: 1.25, samples: 16 })
    this.gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 })

    this.comp = new THREE.ShaderMaterial({
      uniforms: {
        tColor: { value: this.rtColor.texture }, tID: { value: this.rtID.texture }, tDepth: { value: this.rtID.depthTexture },
        tAO: { value: this.gtao.pdRenderTarget.texture }, texel: { value: new THREE.Vector2() }, px: { value: 1 },
        near: { value: 1 }, far: { value: 6000 }, fade: { value: new THREE.Vector2(0, 1) }, selId: { value: 0 },
        wall: { value: raw('#eef5f1') }, accent: this.shared.accent, exposure: { value: 1.05 },
      },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: /* glsl */ `
        uniform sampler2D tColor, tID, tDepth, tAO;
        uniform vec2 texel, fade;
        uniform float px, near, far, selId, exposure;
        uniform vec3 wall, accent;
        varying vec2 vUv;
        ${ACES}
        float idOf(vec4 t) { return floor(t.r * 255.0 + 0.5) + 256.0 * floor(t.g * 255.0 + 0.5); }
        float linZ(float d) { float z = d * 2.0 - 1.0; return 2.0 * near * far / (far + near - z * (far - near)); }
        void main() {
          vec4 c0 = texture2D(tID, vUv);
          float id0 = idOf(c0);
          vec4 src = texture2D(tColor, vUv);
          vec3 col = src.rgb;
          if (id0 > 0.0 && c0.b < 0.5) col *= mix(1.0, texture2D(tAO, vUv).r, 0.9);

          // walls: neighbours (ring 1 = crisp core, ring 2.5 = soft halo) that belong to a different cell
          const vec2 D[8] = vec2[8](vec2(1,0), vec2(-1,0), vec2(0,1), vec2(0,-1), vec2(.707,.707), vec2(-.707,.707), vec2(.707,-.707), vec2(-.707,-.707));
          float core = 0.0, halo = 0.0, cap = c0.b, sil = 0.0, sel = 0.0;
          for (int i = 0; i < 8; i++) {
            vec4 a = texture2D(tID, vUv + D[i] * texel * px);
            vec4 b = texture2D(tID, vUv + D[i] * texel * px * 2.5);
            float ia = idOf(a), ib = idOf(b);
            float da = step(0.5, abs(ia - id0));
            core += da; halo += step(0.5, abs(ib - id0));
            cap = max(cap, a.b * step(0.5, ia));
            sil += da * (1.0 - step(0.5, min(ia, id0)));
            sel = max(sel, da * float(ia == selId || id0 == selId) * step(0.5, selId));
          }
          core /= 8.0; halo /= 8.0;
          float line = clamp(core * 2.7, 0.0, 1.0);
          float z = linZ(texture2D(tDepth, vUv).r);
          float depthFade = 1.0 - 0.35 * clamp((z - fade.x) / (fade.y - fade.x), 0.0, 1.0);
          bool onCap = cap > 0.5;
          float a = line * (sil > 0.5 ? 0.4 : (onCap ? 0.92 : 0.72)) * depthFade;
          float alpha = max(src.a, a);
          col = mix(col, wall * alpha, a / max(alpha, 1e-4));            // colours here are premultiplied by alpha
          col += wall * halo * (onCap ? 0.14 : 0.04) * depthFade * src.a;
          if (sel > 0.5) col = mix(col, accent * alpha, clamp(core * 3.0, 0.0, 1.0));
          col = toSRGB(aces(col / max(alpha, 1e-4), exposure)) * alpha;
          gl_FragColor = vec4(col, alpha);
        }`,
      depthTest: false, depthWrite: false, transparent: true, premultipliedAlpha: true,
    })
    this.quadScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.comp))

    canvas.addEventListener('pointermove', this.onMove)
    canvas.addEventListener('pointerleave', this.onLeave)
    canvas.addEventListener('pointerdown', this.onDown)
    canvas.addEventListener('pointerup', this.onUp)
    this.ro = new ResizeObserver(() => this.resize())
    this.ro.observe(canvas)
    this.resize()
    this.setMode('size')
    this.raf = requestAnimationFrame(this.frame)
  }

  /** n: unit normal toward the viewer (null = no cut); offset: µm along n from the mesh centre */
  setCut(n: number[] | null, offset: number) {
    if (!n) { this.cut = null; this.dirty = true; return }
    const v = new THREE.Vector3(...n).normalize()
    if (!this.cut || !this.cut.n.equals(v)) {
      // a new direction slides in from outside the tissue
      const p = this.data.pos
      let hi = -Infinity
      for (let i = 0; i < p.length; i += 3) hi = Math.max(hi, v.x * p[i] + v.y * p[i + 1] + v.z * p[i + 2])
      this.cut = { n: v, target: offset, shown: STILL ? offset : hi + 1 }
    } else this.cut.target = offset
    this.dirty = true
  }

  setMode(mode: ColorMode) {
    const [lo, hi] = this.range[mode]
    this.stats.forEach((s, i) => {
      const c = mode === 'size' ? new THREE.Color(...(s.color as [number, number, number]))
        : ramp((((s[KEY[mode]] as number) - lo) / (hi - lo)))
      this.colorData.set([c.r, c.g, c.b, 1], i * 4)
    })
    this.colorTex.needsUpdate = true
    this.dirty = true
  }

  setCapLook(look: CapLook) { this.shared.capSignal.value = look === 'membrane' ? 1 : 0; this.dirty = true }

  dispose() {
    cancelAnimationFrame(this.raf)
    this.ro.disconnect()
    this.canvas.removeEventListener('pointermove', this.onMove)
    this.canvas.removeEventListener('pointerleave', this.onLeave)
    this.canvas.removeEventListener('pointerdown', this.onDown)
    this.canvas.removeEventListener('pointerup', this.onUp)
    this.controls.dispose()
    this.mesh.geometry.dispose(); this.capGeom.dispose()
    for (const m of [this.colorMat, this.idMat, this.capIdMat, this.capColorMat, this.comp]) m.dispose()
    this.rtID.dispose(); this.rtColor.dispose(); this.gtao.dispose(); this.colorTex.dispose()
    this.renderer.dispose()
  }

  // ---------- cut face: exact cross-section of every cell, filled flat ----------
  // Each closed shell crosses the plane in loops. Every crossing point lies on a mesh edge shared by exactly two
  // crossing triangles, so following segments edge to edge walks each loop; earcut fills it.
  private buildCap(n: THREE.Vector3, at: number) {
    const V = this.data.pos, I = this.data.idx, C = this.data.cell, NV = V.length / 3
    if (this.dist.length !== NV) this.dist = new Float32Array(NV)
    const d = this.dist
    for (let i = 0; i < NV; i++) d[i] = n.x * V[3 * i] + n.y * V[3 * i + 1] + n.z * V[3 * i + 2] - at
    const u = new THREE.Vector3().crossVectors(n, Math.abs(n.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0)).normalize()
    const w = new THREE.Vector3().crossVectors(n, u)
    const key2pt = new Map<number, number>()
    const P: number[] = [], cellOf: number[] = [], n1: number[] = [], n2: number[] = []
    const point = (i: number, j: number) => {
      const k = i < j ? i * NV + j : j * NV + i
      let p = key2pt.get(k)
      if (p === undefined) {
        const t = d[i] / (d[i] - d[j])
        p = cellOf.length
        for (let a = 0; a < 3; a++) P.push(V[3 * i + a] + t * (V[3 * j + a] - V[3 * i + a]))
        cellOf.push(C[i]); n1.push(-1); n2.push(-1)
        key2pt.set(k, p)
      }
      return p
    }
    const link = (p: number, q: number) => { if (n1[p] < 0) n1[p] = q; else n2[p] = q }
    for (let t = 0; t < I.length; t += 3) {
      const i0 = I[t], i1 = I[t + 1], i2 = I[t + 2]
      const s0 = d[i0] >= 0, s1 = d[i1] >= 0, s2 = d[i2] >= 0
      if (s0 === s1 && s1 === s2) continue
      const e: number[] = []
      if (s0 !== s1) e.push(point(i0, i1))
      if (s1 !== s2) e.push(point(i1, i2))
      if (s2 !== s0) e.push(point(i2, i0))
      link(e[0], e[1]); link(e[1], e[0])
    }
    const out: number[] = [], cells: number[] = []
    const seen = new Uint8Array(cellOf.length)
    const lift = -0.05                                  // a hair inside the kept half, so it isn't clipped itself
    // open chains first, from their ends (a few shells have small holes), then closed loops
    const starts: number[] = []
    for (let k = 0; k < cellOf.length; k++) if (n2[k] < 0) starts.push(k)
    for (let k = 0; k < cellOf.length; k++) if (n2[k] >= 0) starts.push(k)
    const q = new THREE.Vector3()
    for (const s of starts) {
      if (seen[s]) continue
      const loop: number[] = []
      let prev = -1, cur = s
      while (cur >= 0 && !seen[cur]) {
        seen[cur] = 1; loop.push(cur)
        const nx = n1[cur] !== prev ? n1[cur] : n2[cur]
        prev = cur; cur = nx
      }
      const e = loop[loop.length - 1]
      const gap = Math.hypot(P[3 * e] - P[3 * s], P[3 * e + 1] - P[3 * s + 1], P[3 * e + 2] - P[3 * s + 2])
      if (!(cur === s || gap < 2.0) || loop.length < 3) continue
      const contour = loop.map((k) => { q.set(P[3 * k], P[3 * k + 1], P[3 * k + 2]); return new THREE.Vector2(q.dot(u), q.dot(w)) })
      for (const tri of THREE.ShapeUtils.triangulateShape(contour, [])) {
        for (const k of tri) {
          const pk = loop[k]
          out.push(P[3 * pk] + lift * n.x, P[3 * pk + 1] + lift * n.y, P[3 * pk + 2] + lift * n.z)
          cells.push(cellOf[s])
        }
      }
    }
    this.capGeom.setAttribute('position', new THREE.Float32BufferAttribute(out, 3))
    this.capGeom.setAttribute('cell', new THREE.Float32BufferAttribute(cells, 1))
    const nrm = new Float32Array(out.length)
    for (let i = 0; i < nrm.length; i += 3) { nrm[i] = n.x; nrm[i + 1] = n.y; nrm[i + 2] = n.z }
    this.capGeom.setAttribute('normal', new THREE.BufferAttribute(nrm, 3))
  }

  private updateCut(dt: number) {
    const c = this.cut
    if (!c) { this.renderer.clippingPlanes = []; this.capMesh.visible = false; this.capKey = ''; return }
    if (Math.abs(c.shown - c.target) > 1e-3) {
      c.shown += (c.target - c.shown) * (1 - Math.exp(-dt * 6))
      if (Math.abs(c.shown - c.target) < 0.05) c.shown = c.target
      this.dirty = true
    }
    this.plane.normal.copy(c.n).negate()
    this.plane.constant = c.shown                     // keeps n·p ≤ shown
    this.renderer.clippingPlanes = [this.plane]
    const k = `${c.n.x},${c.n.y},${c.n.z},${c.shown.toFixed(2)}`
    if (k !== this.capKey) { this.buildCap(c.n, c.shown); this.capKey = k }
    this.capMesh.visible = true
  }

  // ---------- interaction ----------
  private down: [number, number] | null = null
  private onMove = (e: PointerEvent) => { const r = this.canvas.getBoundingClientRect(); this.hoverXY = [e.clientX - r.left, e.clientY - r.top]; this.hoverMoved = true }
  private onLeave = () => { this.hoverXY = null; this.onHover(null, 0, 0) }
  private onDown = (e: PointerEvent) => { this.down = [e.clientX, e.clientY] }
  private onUp = (e: PointerEvent) => {
    if (!this.down || Math.hypot(e.clientX - this.down[0], e.clientY - this.down[1]) > 4 || !this.hoverXY) return
    const i = this.pick(...this.hoverXY)
    this.selected = i === this.selected ? -1 : i
    this.shared.selected.value = this.selected
    this.comp.uniforms.selId.value = this.selected + 1
    this.dirty = true
  }
  private pick(x: number, y: number) {
    const pr = this.renderer.getPixelRatio()
    this.renderer.readRenderTargetPixels(this.rtID, Math.floor(x * pr), Math.floor(this.rtID.height - y * pr), 1, 1, this.idBuf)
    return this.idBuf[0] + 256 * this.idBuf[1] - 1
  }

  private resize() {
    const w = Math.max(1, this.canvas.clientWidth), h = Math.max(1, this.canvas.clientHeight), pr = this.renderer.getPixelRatio()
    this.renderer.setSize(w, h, false)
    const W = Math.floor(w * pr), H = Math.floor(h * pr)
    this.rtID.setSize(W, H); this.rtColor.setSize(W, H); this.gtao.setSize(W, H)
    this.comp.uniforms.texel.value.set(1 / W, 1 / H)
    this.comp.uniforms.px.value = Math.max(1, pr * 0.75)
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix()
    this.dirty = true
  }

  private render() {
    const r = this.renderer, d = this.camera.position.distanceTo(this.controls.target), R = this.mesh.geometry.boundingSphere!.radius
    this.comp.uniforms.fade.value.set(d - R * 0.8, d + R * 0.8)
    this.mesh.material = this.idMat; this.capMesh.material = this.capIdMat
    r.setRenderTarget(this.rtID); r.clear(); r.render(this.scene, this.camera)
    this.mesh.material = this.colorMat; this.capMesh.material = this.capColorMat
    r.setRenderTarget(this.rtColor); r.clear(); r.render(this.scene, this.camera)
    const none = null as unknown as THREE.WebGLRenderTarget             // output Off: only its AO target is used
    this.gtao.render(r, none, none, 0, false)
    r.setRenderTarget(null)
    const planes = r.clippingPlanes; r.clippingPlanes = []
    r.clear(); r.render(this.quadScene, this.quadCam)
    r.clippingPlanes = planes
  }

  private frame = (now: number) => {
    const dt = Math.min(0.05, (now - this.last) / 1000); this.last = now
    this.updateCut(dt)
    this.controls.update(dt)
    if (this.dirty) { this.render(); this.dirty = false; this.hoverMoved = true }
    if (this.hoverMoved && this.hoverXY) {
      const i = this.pick(...this.hoverXY)
      this.onHover(i >= 0 ? this.stats[i] : null, ...this.hoverXY)
      this.hoverMoved = false
    }
    this.raf = requestAnimationFrame(this.frame)
  }
}
