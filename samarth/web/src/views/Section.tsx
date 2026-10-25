import { Suspense, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Canvas, useFrame, type ThreeEvent } from '@react-three/fiber'
import { Edges, Line, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { Glass } from '../glass/Glass'
import { useJSON, ap } from '../lib/data'
import { cancelRun, post, useLive, type SectionCell, type SectionRes } from '../lib/api'
import { Center } from './Segment'
import { CountUp } from '../design/Motion'

/** One section in 2D and 3D: upload an image (or pick a built-in run), get its cell labels, outlines and stains
 *  repainted from the labels, with the same cell selected on both sides (after Harsha's linked explainer). */
export const SECTION_STEPS = ['Your image', 'Outlines', 'Labels', 'Generated stains']
type Mode = 'image' | 'outlines' | 'labels' | 'generated'
const MODES: Mode[] = ['image', 'outlines', 'labels', 'generated']
type Entry = { id: string; title: string; sub: string; thumb: string; cells: number }
type Chan = { polyt: boolean; dapi: boolean; expert: boolean }
type Imgs = { w: number; h: number; el: Partial<Record<keyof SectionRes['images'], HTMLImageElement>>; ids: Int32Array }

const S = '/data/section/'
const POLYT = '#FF4FD8', DAPI = '#4C8DFF'           // = --polyt / --dapi (the canvas can't read CSS variables)
const NAMES: Record<string, string> = { stock: 'Stock Cellpose', adit_v3_mac: 'Adit v3', adit_v3: 'Adit v3' }
const ACCEPT = '.tif,.tiff,.png,.jpg,.jpeg,.webp'

export function Section({ step, go }: { step: number; go: (s: number) => void }) {
  const [index, setIndex] = useState<Entry[] | Error | null>(null)
  const live = useLive()
  const [pick, setPick] = useState(() => new URLSearchParams(location.search).get('run') || 'demo')   // ?run=…&cell=… opens one run and cell
  const recorded = useJSON<SectionRes>(S + pick + '.json')
  const [res, setRes] = useState<SectionRes | null>(null)
  const [files, setFiles] = useState<{ image?: File; dapi?: File; mask?: File }>({})
  const [model, setModel] = useState('stock')
  const bestId = live.live ? [...live.models].filter((m) => m.ready && m.val_ap != null).sort((x, y) => (y.val_ap ?? 0) - (x.val_ap ?? 0))[0]?.id : undefined
  useEffect(() => { if (bestId) setModel(bestId) }, [bestId])   // start on the best model this laptop has
  const [scale, setScale] = useState(0)
  const [running, setRunning] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [chan, setChan] = useState<Chan>({ polyt: true, dapi: true, expert: false })
  const [sel, setSel] = useState(0)
  const [saved, setSaved] = useState<{ run: string; id?: string; error?: string; title: string }>({ run: '', title: '' })
  const ctl = useRef<AbortController | null>(null)
  const [spin, setSpin] = useState(true)           // the 3D view turns slowly until someone grabs it (Harsha's idle drift)
  const idle = useRef(0)

  useEffect(() => {          // not cached: a run recorded from this page has to show up
    fetch(S + 'index.json', { cache: 'no-store' })
      .then((r) => { if (!r.ok) throw new Error(`index.json: ${r.status}`); return r.json() })
      .then(setIndex, setIndex)
  }, [])

  const data = res ?? (recorded && !(recorded instanceof Error) ? recorded : null)
  const imgs = useImages(data)
  const mode = MODES[step] ?? 'image'
  const composed = useMemo(() => (imgs ? compose(imgs, mode, chan) : null), [imgs, mode, chan])
  const cell = data?.cells.find((c) => c.id === sel)
  useEffect(() => setSel(res ? 0 : Number(new URLSearchParams(location.search).get('cell')) || 0), [data])

  useEffect(() => {          // elapsed-seconds counter while the GPU works
    if (running === null) return
    const id = setInterval(() => setRunning((r) => (r === null ? r : r + 1)), 1000)
    return () => clearInterval(id)
  }, [running === null])

  if (index instanceof Error) return <Center>Couldn't load the recorded sections ({index.message}). Run web/scripts/record_section.py, then reload.</Center>
  if (!index) return <Center>Loading the recorded sections…</Center>

  const keep = async () => {
    if (!res?.run_id) return
    try {
      const r = await post<{ id: string; index: Entry[] }>('/api/section/record', { run_id: res.run_id, title: saved.title || defaultTitle(res) })
      setIndex(r.index)
      setSaved({ ...saved, run: res.run_id, id: r.id, error: undefined })
    } catch (e) { setSaved({ ...saved, run: res.run_id, id: undefined, error: (e as Error).message }) }
  }

  const run = async () => {
    if (!files.image) return setError('Add an image first.')
    const fd = new FormData()
    fd.set('image', files.image)
    if (files.dapi) fd.set('dapi', files.dapi)
    if (files.mask) fd.set('mask', files.mask)
    fd.set('model', model)
    fd.set('scale', String(scale))
    ctl.current?.abort()
    ctl.current = new AbortController()
    setError(''); setRunning(0)
    try {
      setRes(await post<SectionRes>('/api/section', fd, ctl.current.signal))
      go(1)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    } finally { setRunning(null) }
  }

  const models = live.live ? live.models.filter((m) => m.ready) : []
  const um = data ? data.um_per_px : 0.324
  const outlineColor = !data?.model ? 'var(--expert)' : data.model === 'stock' ? 'var(--stock)' : 'var(--ours)'
  const outlineName = !data?.model ? 'Known labels' : NAMES[data.model] ?? data.model

  return (
    <div className="canvas">
      <div className="panes">
        <div className="pane pane--3d">
          {imgs && data ? (
            <Canvas camera={{ position: [-230, -440, 290], fov: 40, near: 1, far: 4000, up: [0, 0, 1] }} gl={{ antialias: true, alpha: true }} dpr={[1, 2]}>
              <fogExp2 attach="fog" args={['#0b2020', 0.0009]} />
              <ambientLight color="#aad8c4" intensity={1.35} />
              <directionalLight color="#d8ffe2" position={[-260, -320, 520]} intensity={2.6} />
              <directionalLight color="#67b6a5" position={[420, 300, -160]} intensity={1.3} />
              <Suspense fallback={null}>
                <Section3D m={imgs} cells={data.cells} face={composed} sel={sel} onPick={setSel} />
              </Suspense>
              <OrbitControls makeDefault enablePan={false} minDistance={140} maxDistance={900} autoRotate={spin && !sel} autoRotateSpeed={0.55}
                enableDamping dampingFactor={0.08} onStart={() => { clearTimeout(idle.current); setSpin(false) }}
                onEnd={() => { clearTimeout(idle.current); idle.current = window.setTimeout(() => setSpin(true), 12000) }} />
            </Canvas>
          ) : <p className="muted pane__wait">Loading…</p>}
          <div className="crosshair" aria-hidden="true" />
          <div className="pane__head">
            <div><span className="kicker">Linked 3D cross-section</span><h3>{data ? `${data.cells_n} cells, one cut` : 'One cut through the tissue'}</h3></div>
            <span className="pane__sym" aria-hidden="true">⌁</span>
          </div>
          {cell && <div className="scene-pick" key={cell.id} role="status">
            <span className="kicker kicker--mint">Linked 3D cell</span>
            <strong><i style={{ background: cell.col }} />Cell {cell.id}</strong>
            <p>The same ID is outlined in the image on the right.</p>
            <button type="button" className="chip" onClick={() => setSel(0)}>Clear selection</button>
          </div>}
          <p className="scene-note" title="Depth is illustrative: one 2D section can't tell how deep a cell goes, so each cell is extruded by its size.">
            <b>◎</b>{cell ? 'Selected cell linked to the image' : 'Click a cell · drag to rotate · scroll to zoom'}
          </p>
          <span className="scene-axis" aria-hidden="true">Y<i />X</span>
        </div>
        <div className="pane">
          {imgs && composed && data ? <Viewer m={imgs} composed={composed} cells={data.cells} sel={sel} onPick={setSel} um={um} pixelated={mode === 'labels'} />
            : <p className="muted pane__wait">Loading…</p>}
          <div className="pane__head">
            <div><span className="kicker">Image viewer · linked by cell ID</span><h3 key={step} className="swap">{NARR[step].title}</h3></div>
            <div className="viewtabs" role="group" aria-label="What the image shows">
              {SECTION_STEPS.map((t, i) => <button key={t} type="button" aria-pressed={step === i} onClick={() => go(i)}>{TABS[i]}</button>)}
            </div>
          </div>
          <div className="readout">
            <span>{cell ? `${outlineName} · cell ${cell.id}` : NARR[step].caption}</span>
            <b>{cell ? `CELL ${String(cell.id).padStart(3, '0')} · ${Math.round(cell.area * um * um).toLocaleString()} µM²` : 'SELECT A CELL ↗'}</b>
          </div>
        </div>
        {running !== null && <div className="busy" role="status">
          <div className="busy__ring" aria-hidden="true" />
          <span className="kicker kicker--mint">{live.live && live.device === 'mps' ? 'Laptop GPU' : live.live ? live.device : 'Server'} · {running} s</span>
          <b>Outlining every cell…</b>
          <span>{model === 'stock' ? 'Stock Cellpose takes 20–40 s for a 2,000 px crop on this laptop.' : 'Adit v3 looks at the image at four sizes, twice each: about 2–3 min for a 2,000 px crop on this laptop.'}</span>
          <button type="button" className="chip" style={{ justifySelf: 'center', marginTop: 6 }} onClick={() => cancelRun(ctl.current)}>Cancel</button>
        </div>}
      </div>

      <Glass className="panel panel--left">
        <span className="kicker kicker--mint">Your section</span>
        <h2>Bring an image. Meet its cells.</h2>
        <p className="lede">We outline every cell, give each an ID, and repaint PolyT and DAPI from those outlines alone.</p>
        {live.live ? <>
          <FileSlot label="Drop an image" hint="PolyT .tif (2-channel = PolyT + DAPI), or .png / .jpg" file={files.image} set={(f) => setFiles({ ...files, image: f })} big />
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <FileSlot label="DAPI" hint="Optional" file={files.dapi} set={(f) => setFiles({ ...files, dapi: f })} />
            <FileSlot label="Expert mask" hint="Optional, to score" file={files.mask} set={(f) => setFiles({ ...files, mask: f })} />
          </div>
          <h3>Pixel size</h3>
          <div className="chips">
            {[[0, 'Auto'], [3, 'Full-res MERSCOPE (3×)'], [1, 'Already reduced (1×)']].map(([v, l]) => (
              <button key={v} type="button" className="chip" aria-pressed={scale === v} onClick={() => setScale(v as number)}
                title={v === 0 ? 'TIFF → 3×, PNG / JPEG → 1×' : undefined}>{l}</button>
            ))}
          </div>
          {models.length > 1 && <>
            <h3>Model</h3>
            {models.map((m) => (
              <button key={m.id} type="button" className="choice" aria-pressed={model === m.id} onClick={() => setModel(m.id)} title={m.describe}>
                <b>{NAMES[m.id] ?? m.id}</b><span>{m.owner} · scores {m.val_ap != null ? ap(m.val_ap) : 'n/a'} on held-out callus</span>
              </button>
            ))}
          </>}
          <button type="button" className="btn" style={{ marginTop: 14, width: '100%' }} disabled={running !== null || !files.image} onClick={run}>Outline my image →</button>
          {error && <p className="drop drop--error" role="alert" style={{ textAlign: 'left' }}>{error}</p>}
        </> : (
          <div className="drop">
            <strong>Upload your own image</strong>Start the Wallflower server on this laptop to outline your own images. Until then, pick a recorded run below.
          </div>
        )}
        <h3>Recorded runs</h3>
        <div className="gallery">
          {index.map((e) => (
            <button key={e.id} type="button" aria-pressed={!res && pick === e.id} title={`${e.title} · ${e.sub}`}
              onClick={() => { setRes(null); setPick(e.id) }}>
              <img src={e.thumb} alt="" /><span>{e.title}</span>
            </button>
          ))}
        </div>
        {res && <button type="button" className="chip" style={{ marginTop: 8 }} onClick={() => setRes(null)}>Back to recorded runs</button>}
      </Glass>

      <Glass className="panel panel--right" aria-live="polite">
        {!data ? <p className="muted">{recorded instanceof Error ? `Couldn't load this run (${recorded.message}).` : 'Loading…'}</p> : <>
          <span className="kicker kicker--mint">
            {data.source === 'live' ? `Live · ${data.seconds} s on ${data.device}` : data.source === 'recorded' ? `Recorded run · ${data.recorded ?? ''}` : 'Synthetic training pair · Harsha'}
          </span>
          <h2 key={data.title + (data.run_id ?? '')} className="swap">{data.title}</h2>
          <p className="lede">{data.labels_from}</p>
          <div className="stat">
            <div><div className="stat__n num"><CountUp value={data.cells_n} /></div><div className="stat__l"><i style={{ background: outlineColor }} />cells found</div></div>
            <div><div className="stat__n num" style={{ fontSize: 30 }}><CountUp value={Math.round(data.size[1] * um)} /> µm</div><div className="stat__l">wide · {um.toFixed(2)} µm/px</div></div>
          </div>
          {data.score && <>
            <h3><span className="term" title="Strict AP@0.5 = correct ÷ (correct + false alarms + misses), this crop only">Drawn correctly, out of 100</span></h3>
            <div className="score-hero">
              <div className="ring" style={{ '--p': Math.round(data.score.ap_strict * 100), '--c': outlineColor } as React.CSSProperties}>
                <span className="num"><CountUp value={Math.round(data.score.ap_strict * 100)} /></span>
              </div>
              <div>
                <div className="stat__n num" style={{ fontSize: 28 }}><CountUp value={data.score.tp} /> / {data.score.expert_cells}</div>
                <div className="stat__l">expert cells matched · {data.score.fp} false alarms</div>
              </div>
            </div>
            <p className="src">{data.score.note}</p>
          </>}

          <div className="narr swap" key={step}>
            <span className="kicker">{String(step + 1).padStart(2, '0')} / 04 · {NARR[step].kicker}</span>
            <strong>{NARR[step].title}</strong>
            <p>
              {step === 0 && 'PolyT (magenta) lights up RNA in each cell; DAPI (blue) marks DNA. Cell walls aren\'t stained, which is why plant cells are hard to outline.'}
              {step === 1 && <>{outlineName} outlines in <b style={{ color: outlineColor }}>this colour</b>.{data.images.expert ? ' Switch on the expert outlines to compare.' : ''}</>}
              {step === 2 && 'Each colour is one cell ID, not fluorescence. The 3D view uses the same IDs: click a cell on either side.'}
              {step === 3 && <>Our painter repainted both stains from the labels alone{data.paint_ms != null ? ` in ${(data.paint_ms / 1000).toFixed(1)} s` : ''}. This is how we make synthetic training pairs: the outlines are correct by construction.</>}
            </p>
          </div>

          {(step !== 2 || data.images.expert) && <h3>Show</h3>}
          <div className="chips">
            {step !== 2 && <Toggle on={chan.polyt} set={(v) => setChan({ ...chan, polyt: v })} color="var(--polyt)">PolyT</Toggle>}
            {step !== 2 && (data.images.dapi || step === 3) && <Toggle on={chan.dapi} set={(v) => setChan({ ...chan, dapi: v })} color="var(--dapi)">DAPI</Toggle>}
            {data.images.expert && step !== 3 && <Toggle on={chan.expert} set={(v) => setChan({ ...chan, expert: v })} color="var(--expert)">Expert outlines</Toggle>}
          </div>

          {data.source === 'live' && data.run_id && <>
            <h3>Keep this run</h3>
            {saved.run === data.run_id && saved.id
              ? <p className="muted" style={{ fontSize: 14 }}>Saved as a recorded run. It now plays with the server off (first in the list on the left).</p>
              : <>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input className="field" value={saved.title} placeholder={defaultTitle(data)} maxLength={60} aria-label="Name for the recorded run"
                    onChange={(e) => setSaved({ ...saved, title: e.target.value })} />
                  <button type="button" className="chip" onClick={keep}>Save</button>
                </div>
                {saved.run === data.run_id && saved.error && <p className="drop drop--error" role="alert" style={{ textAlign: 'left' }}>{saved.error}</p>}
              </>}
          </>}

          <h3>Selected cell</h3>
          {cell ? <CellCard key={cell.id} c={cell} um={um} clear={() => setSel(0)} /> : <p className="muted" style={{ fontSize: 14 }}>Click a cell in either view.</p>}
        </>}
      </Glass>
    </div>
  )
}

const TABS = ['Image', 'Outlines', 'Labels', 'Generated']
const NARR = [
  { kicker: 'First, the signal', title: 'Two stains, no walls.', caption: 'PolyT and DAPI as the microscope saw them.' },
  { kicker: 'The model’s guess', title: 'Every cell, outlined.', caption: 'Outlines drawn by the model over the stains.' },
  { kicker: 'From pixels to identities', title: 'One ID per cell.', caption: 'Each colour is one cell identity, not fluorescence.' },
  { kicker: 'Back to pixels', title: 'Stains, repainted.', caption: 'PolyT and DAPI painted from the labels alone.' },
]

const defaultTitle = (r: SectionRes) => `${r.title.replace(/\.[a-z]+$/i, '')} · ${NAMES[r.model ?? ''] ?? r.model}`

function CellCard({ c, um, clear }: { c: SectionCell; um: number; clear: () => void }) {
  const area = c.area * um * um
  return (
    <div className="cellcard">
      <i style={{ background: c.col }} />
      <div><b className="num">Cell {c.id}</b><span className="num">{Math.round(area).toLocaleString()} µm² · ⌀ {(2 * Math.sqrt(area / Math.PI)).toFixed(0)} µm</span></div>
      <button type="button" className="chip" onClick={clear}>Clear</button>
    </div>
  )
}

/* ---------------------------------------------------------------- 2D: zoomable image with linked picking */

function Viewer({ m, composed, cells, sel, onPick, um, pixelated }: {
  m: Imgs; composed: HTMLCanvasElement; cells: SectionCell[]; sel: number; onPick: (id: number) => void; um: number; pixelated: boolean
}) {
  const pane = useRef<HTMLDivElement>(null)
  const cv = useRef<HTMLCanvasElement>(null)
  const [fit, setFit] = useState({ s: 1, ox: 0, oy: 0 })
  const [z, setZ] = useState({ k: 1, x: 0, y: 0 })
  const [hover, setHover] = useState<{ id: number; x: number; y: number } | null>(null)
  const drag = useRef<{ x: number; y: number; moved: boolean } | null>(null)

  useEffect(() => {
    const c = cv.current
    if (!c) return
    c.width = m.w; c.height = m.h
    c.getContext('2d')!.drawImage(composed, 0, 0)
  }, [composed, m])

  useEffect(() => {
    const el = pane.current
    if (!el) return
    const ro = new ResizeObserver(() => {
      const W = el.clientWidth, H = el.clientHeight, s = Math.min(W / m.w, H / m.h)
      setFit({ s, ox: (W - m.w * s) / 2, oy: (H - m.h * s) / 2 })
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [m])
  useEffect(() => setZ({ k: 1, x: 0, y: 0 }), [m])

  const idAt = (cx: number, cy: number) => {
    const r = cv.current!.getBoundingClientRect()
    const x = Math.floor(((cx - r.left) / r.width) * m.w), y = Math.floor(((cy - r.top) / r.height) * m.h)
    return x < 0 || y < 0 || x >= m.w || y >= m.h ? 0 : m.ids[y * m.w + x]
  }
  const local = (e: React.PointerEvent | React.WheelEvent) => {
    const r = pane.current!.getBoundingClientRect()
    return { x: e.clientX - r.left, y: e.clientY - r.top }
  }
  const wheel = (e: React.WheelEvent) => {
    const p = local(e), k = Math.min(12, Math.max(1, z.k * Math.exp(-e.deltaY * 0.0015)))
    const cx = p.x - fit.ox, cy = p.y - fit.oy
    setZ({ k, x: k === 1 ? 0 : cx - (cx - z.x) * (k / z.k), y: k === 1 ? 0 : cy - (cy - z.y) * (k / z.k) })
  }
  const sc = cells.find((c) => c.id === sel)
  const bar = [5, 10, 20, 50, 100, 200].find((b) => (b / um) * fit.s * z.k >= 60) ?? 200

  return (
    <div ref={pane} className="viewer"
      onWheel={wheel}
      onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY, moved: false }; (e.target as Element).setPointerCapture?.(e.pointerId) }}
      onPointerMove={(e) => {
        const d = drag.current
        if (d) {
          const dx = e.clientX - d.x, dy = e.clientY - d.y
          if (d.moved || Math.hypot(dx, dy) > 3) {
            d.moved = true; d.x = e.clientX; d.y = e.clientY
            if (z.k > 1) setZ({ ...z, x: z.x + dx, y: z.y + dy })
          }
          return
        }
        const p = local(e), id = idAt(e.clientX, e.clientY)
        setHover(id ? { id, ...p } : null)
      }}
      onPointerUp={(e) => { if (drag.current && !drag.current.moved) onPick(idAt(e.clientX, e.clientY)); drag.current = null }}
      onPointerLeave={() => setHover(null)}
      onDoubleClick={() => setZ({ k: 1, x: 0, y: 0 })}>
      <div className="viewer__img" style={{ left: fit.ox, top: fit.oy, width: m.w * fit.s, height: m.h * fit.s, transform: `translate(${z.x}px, ${z.y}px) scale(${z.k})` }}>
        <canvas ref={cv} style={{ imageRendering: pixelated || z.k > 3 ? 'pixelated' : 'auto' }} aria-label="Selected section; click a cell to select it in 3D too" />
        <svg viewBox={`0 0 ${m.w} ${m.h}`} aria-hidden="true">
          {sc && <polygon points={sc.p.map((q) => q.join(',')).join(' ')} fill="#FFE5A0" fillOpacity={0.28} stroke="#FFEDA8" strokeWidth={2} vectorEffect="non-scaling-stroke" />}
        </svg>
      </div>
      <div className="image-grid" aria-hidden="true" />
      <span className="corner" style={{ top: 10, left: 10 }}>A1</span>
      <span className="corner num" style={{ bottom: 10, right: 10 }}>{m.w} × {m.h} PX{z.k > 1 ? ` · ${z.k.toFixed(1)}× · double-click to reset` : ''}</span>
      {hover && <span className="hovertag num" style={{ left: hover.x + 14, top: hover.y + 10 }}>Cell {hover.id}</span>}
      <div className="scalebar"><i style={{ width: (bar / um) * fit.s * z.k }} />{bar} µm</div>
    </div>
  )
}

/* ---------------------------------------------------------------- 3D: cells under the cut face (Harsha's scene) */

const INTRO_MS = 1900

function Section3D({ m, cells, face, sel, onPick }: { m: Imgs; cells: SectionCell[]; face: HTMLCanvasElement | null; sel: number; onPick: (id: number) => void }) {
  const s = 300 / Math.max(m.w, m.h)
  const W = m.w * s, H = m.h * s
  const { merged, edges, shapes } = useMemo(() => buildCells(cells, m.w, m.h, s), [cells, m.w, m.h, s])
  useEffect(() => () => { merged?.dispose(); edges?.dispose() }, [merged, edges])
  const texture = useMemo(() => {
    if (!face) return null
    const t = new THREE.CanvasTexture(face)
    t.colorSpace = THREE.SRGBColorSpace
    t.anisotropy = 8
    return t
  }, [face])
  useEffect(() => () => texture?.dispose(), [texture])
  const hi = shapes.get(sel)
  const hiGeo = useMemo(() => hi && new THREE.ExtrudeGeometry(hi.shape, { depth: hi.depth + 0.4, bevelEnabled: false, curveSegments: 1 }).translate(0, 0, -hi.depth - 0.2), [hi])
  useEffect(() => () => hiGeo?.dispose(), [hiGeo])

  // intro, replayed for every new run: the cut plane sweeps down through the tissue, the part above fades away,
  // the cells grow down from the cut and the section appears on the cut face
  const grow = useRef<THREE.Group>(null), cut = useRef<THREE.Group>(null)
  const faceMat = useRef<THREE.MeshBasicMaterial>(null), ghostMat = useRef<THREE.MeshBasicMaterial>(null)
  const cutFill = useRef<THREE.MeshBasicMaterial>(null), hiMat = useRef<THREE.MeshStandardMaterial>(null)
  const t0 = useRef(0)
  useEffect(() => { t0.current = performance.now() }, [merged])
  useFrame(({ clock }) => {
    const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches
    const k = reduce ? 1 : Math.min(1, (performance.now() - t0.current) / INTRO_MS), e = 1 - Math.pow(1 - k, 3)
    if (grow.current) grow.current.scale.z = 0.02 + 0.98 * e
    if (cut.current) cut.current.position.z = 0.35 + 90 * (1 - e)
    if (cutFill.current) cutFill.current.opacity = 0.05 + 0.1 * (1 - e)
    if (faceMat.current) faceMat.current.opacity = 0.95 * Math.min(1, Math.max(0, (k - 0.3) / 0.6))
    if (ghostMat.current) ghostMat.current.opacity = 0.03 + 0.14 * (1 - e)
    if (hiMat.current) hiMat.current.emissiveIntensity = 0.55 + 0.45 * Math.sin(clock.elapsedTime * 4)
  })

  const clickCells = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 4 || !e.face) return
    e.stopPropagation()
    onPick((e.object as THREE.Mesh).geometry.getAttribute('cell').getX(e.face.a))
  }
  const clickFace = (e: ThreeEvent<MouseEvent>) => {
    if (e.delta > 4 || !e.uv) return
    e.stopPropagation()
    const x = Math.min(m.w - 1, Math.floor(e.uv.x * m.w)), y = Math.min(m.h - 1, Math.floor((1 - e.uv.y) * m.h))
    onPick(m.ids[y * m.w + x])
  }

  return (
    <group>
      {merged && <>
        <group ref={grow}>
          <mesh geometry={merged} onClick={clickCells}>
            <meshStandardMaterial vertexColors roughness={0.76} metalness={0.02} flatShading side={THREE.DoubleSide} />
          </mesh>
          {edges && <lineSegments geometry={edges} raycast={() => null}>
            <lineBasicMaterial color="#95c2a6" transparent opacity={0.38} depthWrite={false} />
          </lineSegments>}
        </group>
        <mesh geometry={merged} scale={[1, 1, -1]} raycast={() => null}>
          <meshBasicMaterial ref={ghostMat} color="#7fb894" transparent opacity={0.03} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      </>}
      <mesh position={[0, 0, 0.15]} onClick={clickFace}>
        <planeGeometry args={[W, H]} />
        <meshBasicMaterial ref={faceMat} map={texture ?? undefined} color={texture ? '#ffffff' : '#000000'} toneMapped={false} transparent opacity={0} side={THREE.DoubleSide} />
        <Edges color="#c4f1c0" />
      </mesh>
      <group ref={cut}>
        <mesh raycast={() => null}>
          <planeGeometry args={[W + 34, H + 34]} />
          <meshBasicMaterial ref={cutFill} color="#b5eac2" transparent opacity={0.15} side={THREE.DoubleSide} depthWrite={false} />
          <Edges color="#c4f1c0" />
        </mesh>
      </group>
      {hiGeo && hi && <>
        <mesh geometry={hiGeo} raycast={() => null}>
          <meshStandardMaterial ref={hiMat} color="#ffe5a0" emissive="#8a6a1c" roughness={0.6} />
        </mesh>
        <Line points={[...hi.ring, hi.ring[0]]} color="#ffeda8" lineWidth={2.5} />
      </>}
    </group>
  )
}

function buildCells(cells: SectionCell[], w: number, h: number, s: number) {
  const parts: THREE.BufferGeometry[] = []
  const shapes = new Map<number, { shape: THREE.Shape; depth: number; ring: [number, number, number][] }>()
  const col = new THREE.Color()
  for (const c of cells) {
    const [cx, cy] = c.c
    const pts = c.p.map(([x, y]) => new THREE.Vector2((cx + (x - cx) * 0.94 - w / 2) * s, -(cy + (y - cy) * 0.94 - h / 2) * s))
    const shape = new THREE.Shape(pts)
    const depth = Math.max(4, Math.min(80, Math.sqrt(c.area) * s * (0.9 + 0.6 * ((c.id * 0.618) % 1))))
    const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 1 }).translate(0, 0, -depth)
    const n = g.getAttribute('position').count
    col.set(c.col)
    g.setAttribute('color', new THREE.Float32BufferAttribute(Array.from({ length: n * 3 }, (_, i) => [col.r, col.g, col.b][i % 3]), 3))
    g.setAttribute('cell', new THREE.Float32BufferAttribute(new Array(n).fill(c.id), 1))
    parts.push(g)
    shapes.set(c.id, { shape, depth, ring: pts.map((p) => [p.x, p.y, 0.5]) })
  }
  const merged = parts.length ? mergeGeometries(parts) : null
  parts.forEach((p) => p.dispose())
  return { merged, edges: merged ? new THREE.EdgesGeometry(merged, 28) : null, shapes }
}

/* ---------------------------------------------------------------- images */

function useImages(data: SectionRes | null): Imgs | null {
  const [v, setV] = useState<{ data: SectionRes; imgs: Imgs } | null>(null)
  useEffect(() => {
    if (!data) return
    let alive = true
    const keys = Object.keys(data.images) as (keyof SectionRes['images'])[]
    Promise.all(keys.map((k) => load(data.images[k]!))).then((els) => {
      if (!alive) return
      const el = Object.fromEntries(keys.map((k, i) => [k, els[i]])) as Imgs['el']
      const [h, w] = data.size
      const g = blank(w, h).getContext('2d', { willReadFrequently: true })!
      g.drawImage(el.ids!, 0, 0)
      const px = g.getImageData(0, 0, w, h).data, ids = new Int32Array(w * h)
      for (let i = 0; i < ids.length; i++) ids[i] = px[i * 4] | (px[i * 4 + 1] << 8) | (px[i * 4 + 2] << 16)
      setV({ data, imgs: { w, h, el, ids } })
    })
    return () => { alive = false }
  }, [data])
  return v && v.data === data ? v.imgs : null          // never another run's pixels under this run's cells
}

const load = (src: string) => new Promise<HTMLImageElement>((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src })

function blank(w: number, h: number) {
  const c = document.createElement('canvas')
  c.width = w; c.height = h
  return c
}

/** The picture both views show: tinted stains added like a fluorescence overlay, then outlines on top. */
function compose({ w, h, el }: Imgs, mode: Mode, chan: Chan) {
  const c = blank(w, h), g = c.getContext('2d')!
  g.fillStyle = '#000'
  g.fillRect(0, 0, w, h)
  const tint = (img: HTMLImageElement | undefined, color: string, alpha = 1) => {
    if (!img) return
    const t = blank(w, h), tg = t.getContext('2d')!
    tg.drawImage(img, 0, 0, w, h)
    tg.globalCompositeOperation = 'multiply'
    tg.fillStyle = color
    tg.fillRect(0, 0, w, h)
    g.globalCompositeOperation = 'lighter'
    g.globalAlpha = alpha
    g.drawImage(t, 0, 0)
    g.globalAlpha = 1
    g.globalCompositeOperation = 'source-over'
  }
  if (mode === 'labels') g.drawImage(el.labels!, 0, 0, w, h)
  else if (mode === 'generated') {
    if (chan.polyt) tint(el.polyt_gen, POLYT)
    if (chan.dapi) tint(el.dapi_gen, DAPI)
  } else {
    const a = mode === 'outlines' ? 0.7 : 1
    if (chan.polyt) tint(el.polyt, POLYT, a)
    if (chan.dapi) tint(el.dapi, DAPI, a)
    if (mode === 'outlines') g.drawImage(el.outlines!, 0, 0, w, h)
  }
  if (chan.expert && el.expert && mode !== 'generated') g.drawImage(el.expert, 0, 0, w, h)
  return c
}

/* ---------------------------------------------------------------- small controls */

function FileSlot({ label, hint, file, set, big = false }: { label: string; hint: string; file?: File; set: (f?: File) => void; big?: boolean }) {
  return (
    <div className="drop" style={big ? undefined : { padding: 10, marginTop: 6 }}>
      <strong>{file ? file.name : label}</strong>{file ? `${(file.size / 1e6).toFixed(1)} MB · click to replace` : hint}
      <input type="file" accept={ACCEPT} aria-label={label} onChange={(e) => set(e.target.files?.[0])} />
    </div>
  )
}

function Toggle({ on, set, color, children }: { on: boolean; set: (v: boolean) => void; color?: string; children: ReactNode }) {
  return <button type="button" className="chip" aria-pressed={on} onClick={() => set(!on)}>{color && <i style={{ background: color }} />}{children}</button>
}
