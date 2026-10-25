import { Suspense, useEffect, useMemo, useState } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, useGLTF, Edges } from '@react-three/drei'
import * as THREE from 'three'
import { Glass } from '../glass/Glass'
import { useJSON, ap } from '../lib/data'
import { post, useLive, type SliceRes } from '../lib/api'
import { Center } from './Segment'
import R from '../data/results.json'

export const MAKE_STEPS = ['Cut the tissue', 'Paint the stains', 'Train (replay)']

type Sweep = {
  normal: [number, number, number]; um_per_px: number
  frames: { i: number; offset_um: number; cells: number; w: number; h: number; slice_seconds: number }[]
}
const S = '/data/sweep/'
const pad = (i: number) => String(i).padStart(2, '0')

const MESHES = [
  { id: 'root', name: 'Root', sub: '1,847 cells · on this laptop' },
  { id: 'callus', name: 'Callus', sub: 'On the cluster (1.7 GB)' },
  { id: 'leaf', name: 'Leaf', sub: '4 meshes · on the cluster' },
  { id: 'im', name: 'Inflorescence meristem', sub: '19 meshes · on the cluster' },
]

// psi/render.py LAYERS, each with what it copies from real callus
const LAYERS: [string, string, string][] = [
  ['tissue_field', 'Tissue brightness field', 'Neighbouring cells look alike (r ≈ 0.8)'],
  ['per_cell_var', 'Per-cell brightness', 'Each cell has its own RNA level'],
  ['cytoplasm_rim', 'Cytoplasm rim', 'RNA hugs the wall in big vacuolated cells'],
  ['texture', 'Soft texture', 'Blotchy RNA inside cells'],
  ['inclusions', 'Dark inclusions', 'Small dark bodies in the cytoplasm'],
  ['nuclei', 'Rare nuclei', 'Only 4–7 % of cells show one in a 10 µm section'],
  ['wall_af', 'Wall glow', 'Faint DAPI autofluorescence at cell walls'],
  ['gap_fill', 'Gap fill', 'Real tissue shows no dark gaps between cells'],
  ['debris', 'Debris', 'Unlabelled clutter the model must learn to ignore'],
  ['blur', 'Lens blur', 'The microscope’s point spread'],
  ['camera', 'Camera noise', 'Offset, shot and read noise'],
  ['regime', 'Intensity regime', 'Raw camera offset vs background-subtracted'],
]
const ALL_ON = Object.fromEntries(LAYERS.map(([k]) => [k, true])) as Record<string, boolean>

export function MakeData({ step, planeGlass }: { step: number; go: (s: number) => void; planeGlass: boolean }) {
  const sweep = useJSON<Sweep>(S + 'sweep.json')
  const live = useLive()
  const [off, setOff] = useState(-2.7)
  const [layers, setLayers] = useState(ALL_ON)
  const [cut, setCut] = useState<SliceRes | null>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [last, setLast] = useState('cytoplasm_rim')

  const frames = sweep && !(sweep instanceof Error) ? sweep.frames : []
  const lo = frames[0]?.offset_um ?? -70, hi = frames[frames.length - 1]?.offset_um ?? 60
  // live slicing needs the root mesh on this machine; without it the server is up but the view replays the recorded cuts
  const canSlice = live.live && live.meshes.some((m) => m.id === 'root' && m.ready)
  const stepUm = canSlice ? 0.5 : (hi - lo) / Math.max(1, frames.length - 1)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input')) return
      if (e.key === 'ArrowUp') { e.preventDefault(); setOff((x) => Math.min(x + stepUm, hi)) }
      if (e.key === 'ArrowDown') { e.preventDefault(); setOff((x) => Math.max(x - stepUm, lo)) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [stepUm, lo, hi])

  // live: re-slice and re-paint (debounced) whenever the cut or a layer changes
  useEffect(() => {
    if (!canSlice || !sweep || sweep instanceof Error) { setCut(null); return }
    const ctl = new AbortController()
    const t = setTimeout(() => {
      setBusy(true)
      post<SliceRes>('/api/slice', { mesh: 'root', offset_um: off, normal: sweep.normal, layers }, ctl.signal)
        .then((r) => { setCut(r); setErr('') })
        .catch((e) => { if (e.name !== 'AbortError') setErr(e.message) })
        .finally(() => setBusy(false))
    }, 120)
    return () => { clearTimeout(t); ctl.abort() }
  }, [canSlice, off, layers, sweep])

  if (sweep instanceof Error) return <Center>Couldn't load the recorded cuts ({sweep.message}).</Center>
  if (!sweep) return <Center>Loading the 3D tissue…</Center>

  const near = frames.reduce((b, f) => (Math.abs(f.offset_um - off) < Math.abs(b.offset_um - off) ? f : b), frames[0])
  const shownOff = cut ? off : near.offset_um
  const img = {
    mask: cut?.mask ?? `${S}mask_${pad(near.i)}.png`,
    polyt: cut?.polyt ?? `${S}polyt_${pad(near.i)}.jpg`,
    dapi: cut?.dapi ?? `${S}dapi_${pad(near.i)}.jpg`,
  }
  const cells = cut && !cut.empty ? cut.cells : near.cells
  const widthUm = (cut?.w ?? near.w) * sweep.um_per_px
  const n = new THREE.Vector3(...sweep.normal)

  return (
    <div className="canvas">
      <div style={{ position: 'absolute', inset: 0 }}>
        <Canvas camera={{ position: [260, 170, 320], fov: 38, near: 1, far: 3000 }} gl={{ localClippingEnabled: true, antialias: true }} dpr={[1, 2]}>
          <hemisphereLight args={['#ffffff', '#30403a', 1.4]} />
          <directionalLight position={[200, 300, 200]} intensity={1.6} />
          <Suspense fallback={null}>
            <Tissue normal={n} offset={shownOff} />
          </Suspense>
          <CutPlane normal={n} offset={shownOff} glass={planeGlass} />
          <OrbitControls makeDefault enablePan={false} minDistance={150} maxDistance={900} />
        </Canvas>
      </div>

      <Glass className="panel panel--left">
        {step === 0 && <>
          <h2>Cut the tissue</h2>
          <p className="lede">This is a real 3D model of a plant root in which every cell has its own label. Move the cut and our slicer turns it into a 2D map of cell outlines that's correct by construction.</p>
          <h3>Move the cut</h3>
          <input className="range" type="range" min={lo} max={hi} step={stepUm} value={off} onChange={(e) => setOff(+e.target.value)} aria-label="Cut depth in micrometres" />
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }} className="muted">
            <span>{shownOff > 0 ? '+' : ''}{shownOff.toFixed(1)} µm from the centre</span><span>↑ ↓ keys</span>
          </div>
          <p className="src">{canSlice ? 'Live: every position is sliced on this laptop.' : live.live ? 'Recorded: the cut snaps to 30 saved positions (the root mesh isn\'t on this laptop, so live slicing is off).' : 'Recorded: the cut snaps to 30 saved positions. Start the server for any position.'}</p>
          <h3>Tissue</h3>
          {MESHES.map((m) => {
            const ready = m.id === 'root' || (live.live && live.meshes.some((x) => x.id === m.id && x.ready))
            return (
              <button key={m.id} type="button" className="choice" aria-pressed={m.id === 'root'} disabled={!ready} title={ready ? '' : 'Copy this mesh from the cluster to enable it'}>
                <b>{m.name}</b><span>{m.sub}</span>
              </button>
            )
          })}
        </>}
        {step === 1 && <>
          <h2>Paint the stains</h2>
          <p className="lede">Each layer copies something we measured in real callus images. {canSlice ? 'Switch one off and the image repaints.' : 'Live repainting needs the server and the root mesh on this laptop.'}</p>
          <div className="chips" style={{ marginTop: 12 }}>
            {LAYERS.map(([k, a, b]) => (
              <button key={k} type="button" className="chip" aria-pressed={layers[k]} disabled={!canSlice} title={b}
                style={{ textDecoration: layers[k] ? 'none' : 'line-through' }}
                onClick={() => { setLayers({ ...layers, [k]: !layers[k] }); setLast(k) }}>{a}</button>
            ))}
          </div>
          {(() => { const L = LAYERS.find(([k]) => k === last); return L && (
            <p className="muted" style={{ fontSize: 14, marginTop: 12 }}><b style={{ color: 'var(--text)' }}>{L[1]} {layers[L[0]] ? 'on' : 'off'}.</b> {L[2]}.</p>
          ) })()}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 10 }}>
            <p className="src" style={{ margin: 0 }}>No single layer moved the score beyond noise (E11).</p>
            <button type="button" className="chip" onClick={() => setLayers(ALL_ON)} disabled={!canSlice}>Reset</button>
          </div>
        </>}
        {step === 2 && <>
          <h2>Train on it</h2>
          <p className="lede">What a full run takes on one cluster GPU. This is a replay, not live.</p>
          <ol className="timeline">
            {R.timeline.map((t, i) => <li key={t.step}><b>{i + 1}</b><span>{t.step}</span><span className="muted num">{t.time}</span></li>)}
          </ol>
        </>}
      </Glass>

      <Glass className="panel panel--right" aria-live="polite" aria-busy={busy}>
        {err && <p className="drop drop--error" style={{ marginTop: 0, marginBottom: 12 }}>{err}</p>}
        {step === 0 && <>
          <h2 className="num">{cut?.empty ? 'No tissue here' : `${cells} cells in this cut`}</h2>
          <p className="lede">{cut?.empty ? cut.message
            : cut ? `Sliced live in ${cut.slice_ms} ms${busy ? ' · updating…' : ''}. The same cell keeps its colour in 3D and 2D.`
              : `Sliced in ${(near.slice_seconds * 1000).toFixed(0)} ms (recorded). The same cell keeps its colour in 3D and 2D.`}</p>
          <img src={img.mask} alt="Cell outlines from this cut, one colour per cell" style={{ width: '100%', borderRadius: 10, marginTop: 12, background: '#000', imageRendering: 'pixelated', opacity: busy ? 0.7 : 1 }} />
          <div className="scalebar" style={{ position: 'static', marginTop: 8 }}><i style={{ width: `${(50 / widthUm) * 100}%` }} />50 µm</div>
        </>}
        {step === 1 && <>
          <h2>Outlines in, microscope image out</h2>
          {cut?.render_ms != null && <p className="lede">Painted live in {cut.render_ms} ms{busy ? ' · updating…' : ''}.</p>}
          <div className="cutstrip" style={{ marginTop: 12, opacity: busy ? 0.7 : 1 }}>
            <figure><img src={img.mask} alt="Outlines" style={{ imageRendering: 'pixelated' }} /><figcaption>Outlines</figcaption></figure>
            <figure><Tinted src={img.polyt} color="var(--polyt)" /><figcaption>Fake PolyT</figcaption></figure>
            <figure><Tinted src={img.dapi} color="var(--dapi)" /><figcaption>Fake DAPI</figcaption></figure>
          </div>
          <h3>Next to real callus</h3>
          <div className="cutstrip" style={{ gridTemplateColumns: '1fr 1fr' }}>
            <figure><Tinted src={img.polyt} color="var(--polyt)" /><figcaption>Painted from the root</figcaption></figure>
            <figure><Tinted src="/data/segment/polyt.png" color="var(--polyt)" /><figcaption>Real callus 1</figcaption></figure>
          </div>
          <p className="src">Root cells are small and boxy; callus cells are big and stretched. Training cuts are rescaled and stretched to callus shapes, which this view doesn't show yet.</p>
        </>}
        {step === 2 && <>
          <h2>Does realism matter?</h2>
          <p className="lede">Same cell shapes, two painters, trained on fake images only and scored on real callus:</p>
          {R.realism.map((r) => (
            <div key={r.label} style={{ marginTop: 10 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 14 }}><span>{r.label}</span><span className="num">{ap(r.ap)}</span></div>
              <div className="bar"><i style={{ width: `${(r.ap / 0.45) * 100}%`, background: r.who === 'stock' ? 'var(--stock)' : r.who === 'real' ? 'var(--muted)' : 'var(--ours)' }} /></div>
            </div>
          ))}
          <p className="src">E06 · the learned painter studied real training images, so it's "real style, new shapes".</p>
        </>}
      </Glass>
    </div>
  )
}

function Tinted({ src, color }: { src: string; color: string }) {
  return (
    <div style={{ position: 'relative', aspectRatio: '1', borderRadius: 8, overflow: 'hidden', background: '#000' }}>
      <div className="chan" style={{ '--c': color } as React.CSSProperties}><img src={src} alt="" style={{ objectFit: 'cover' }} /></div>
    </div>
  )
}

function Tissue({ normal, offset }: { normal: THREE.Vector3; offset: number }) {
  const { scene } = useGLTF('/data/mesh/root.glb')
  const plane = useMemo(() => new THREE.Plane(), [])
  plane.set(normal.clone().negate(), offset)
  useMemo(() => {
    scene.traverse((o) => {
      const m = o as THREE.Mesh
      if (m.isMesh) {
        m.material = new THREE.MeshStandardMaterial({
          vertexColors: true, roughness: 0.65, metalness: 0, side: THREE.DoubleSide, clippingPlanes: [plane], clipShadows: true,
        })
      }
    })
  }, [scene, plane])
  return <primitive object={scene} />
}

function CutPlane({ normal, offset, glass }: { normal: THREE.Vector3; offset: number; glass: boolean }) {
  const q = useMemo(() => new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), normal), [normal])
  const pos = normal.clone().multiplyScalar(offset)
  return (
    <mesh position={pos} quaternion={q}>
      <planeGeometry args={[330, 230]} />
      {glass
        ? <meshPhysicalMaterial transmission={1} roughness={0.12} thickness={4} ior={1.3} transparent opacity={0.9} side={THREE.DoubleSide} />
        : <meshBasicMaterial color="#dff7ee" transparent opacity={0.07} side={THREE.DoubleSide} depthWrite={false} />}
      <Edges color="#e8fff6" />
    </mesh>
  )
}
