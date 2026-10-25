import { useEffect, useRef, useState, type ReactNode } from 'react'
import { ReactCompareSlider } from 'react-compare-slider'
import { Glass } from '../glass/Glass'
import { useJSON, ap } from '../lib/data'
import { post, useLive, type SliceRes } from '../lib/api'
import { Stain } from '../lib/Stain'
import { ALL_MODES, CAPTIONS, ChannelLayers, ChannelSwitch, modeName, useEdges, type ChannelMode } from '../lib/Channels'
import { Center } from './Segment'
import R from '../data/results.json'
import { TissueView } from './TissueView'
import { MODES, type CapLook, type ColorMode } from '../lib/wallLight'

/** Generate: for people who build segmentation models. Labelled tissue (a 3D mesh, or a 2D mask) → realistic PolyT/DAPI
 *  image + mask pairs to train on, checked against a real image of the same cells. Recorded examples come from
 *  web/scripts/export_assets.py (30 callus cuts per section direction; mesh from web/scripts/callus_mesh.py),
 *  web/scripts/tissue3d_assets.py (the 3D view's geometry) and web/scripts/record_generate.py (real vs fake, sample zip). */
export const MAKE_STEPS = ['Source', 'Paint', 'Real vs fake', 'Download']

type Sweep = {
  mesh?: string; glb?: string; cells?: number; info?: { um_per_voxel?: number; dropped_edge_cells?: number; source?: string; size_um?: number[] }
  legend?: { lo: number; hi: number; median: number; stops: string[] }
  normal: [number, number, number]; um_per_px: number
  frames: { i: number; offset_um: number; cells: number; w: number; h: number; slice_seconds: number }[]
}
type Hist = { real: number[]; fake: number[]; edges: number[]; real_median: number; fake_median: number }
type Cmp = { title: string; cells: number; w: number; um_per_px: number; render_ms: number; draws: { seed: number; hist: Hist }[]; note: string }
type PaintRes = { cells: number; w: number; h: number; render_ms: number; um_per_px: number; mask: string; polyt: string; dapi: string; real?: string; hist?: Hist }
type Source = { kind: 'builtin' } | { kind: 'mesh'; id: string; name: string; cells: number; size: number } | { kind: 'mask'; file: File }

const G = '/data/generate/'
// section directions: each has its own 30 recorded cuts (export_assets.py --axes); the normal is in its sweep.json
type Axis = 'tilted' | 'x' | 'y' | 'top'
const AXES: { id: Axis; label: string; dir: string }[] = [
  { id: 'tilted', label: 'Tilted', dir: '/data/sweep/' }, { id: 'x', label: 'X', dir: '/data/sweep_x/' },
  { id: 'y', label: 'Y', dir: '/data/sweep_y/' }, { id: 'top', label: 'Top', dir: '/data/sweep_top/' },
]
const pad = (i: number) => String(i).padStart(2, '0')

// psi/render.py's 12 layers in four groups a person can reason about
const GROUPS: { key: string; label: string; why: string; layers: string[] }[] = [
  { key: 'cells', label: 'Inside the cells', why: 'Each cell its own RNA level, RNA hugging the wall, blotchy texture, dark inclusions, rare nuclei', layers: ['tissue_field', 'per_cell_var', 'cytoplasm_rim', 'texture', 'inclusions', 'nuclei'] },
  { key: 'walls', label: 'Walls and gaps', why: 'Faint wall glow in DAPI; no dark gaps between cells, as in real callus', layers: ['wall_af', 'gap_fill'] },
  { key: 'debris', label: 'Debris', why: 'Unlabelled clutter the model must learn to ignore', layers: ['debris'] },
  { key: 'optics', label: 'Microscope and camera', why: 'Lens blur, camera offset, shot and read noise', layers: ['blur', 'camera', 'regime'] },
]
const layersOf = (on: Record<string, boolean>) =>
  Object.fromEntries(GROUPS.flatMap((g) => g.layers.map((l) => [l, on[g.key]]))) as Record<string, boolean>
const ALL_ON = Object.fromEntries(GROUPS.map((g) => [g.key, true])) as Record<string, boolean>

export function MakeData({ step, planeGlass }: { step: number; go: (s: number) => void; planeGlass: boolean }) {
  // ?axis=x|y|top opens on that cut direction (handy for slides)
  const [axis, setAxis] = useState<Axis>(() => AXES.find((a) => location.search.includes(`axis=${a.id}`))?.id ?? 'tilted')
  const sweeps = { tilted: useJSON<Sweep>(AXES[0].dir + 'sweep.json'), x: useJSON<Sweep>(AXES[1].dir + 'sweep.json'),
    y: useJSON<Sweep>(AXES[2].dir + 'sweep.json'), top: useJSON<Sweep>(AXES[3].dir + 'sweep.json') }
  const S = AXES.find((a) => a.id === axis)!.dir
  const sweep = sweeps[axis]
  const [colorBy, setColorBy] = useState<ColorMode>('size')
  const [capLook, setCapLook] = useState<CapLook>('cells')
  const cmp = useJSON<Cmp>(G + 'compare.json')
  const live = useLive()
  const [src, setSrc] = useState<Source>({ kind: 'builtin' })
  const [off, setOff] = useState(axis === 'tilted' ? -2.7 : 0)
  const [groups, setGroups] = useState(ALL_ON)
  const [cut, setCut] = useState<SliceRes | null>(null)
  const [painted, setPainted] = useState<PaintRes | null>(null)       // a painted uploaded mask
  const [mine, setMine] = useState<PaintRes | null>(null)             // real-vs-fake on the user's own image
  const [draw, setDraw] = useState(0)
  const [showOutlines, setShowOutlines] = useState(false)
  const [view, setView] = useState<ChannelMode>('both')
  const [n, setN] = useState(20)
  const [seed, setSeed] = useState(7)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState('')

  const frames = sweep && !(sweep instanceof Error) ? sweep.frames : []
  const builtin = (sweep && !(sweep instanceof Error) && sweep.mesh) || 'root'      // the mesh the saved cuts come from
  const meshRange = src.kind === 'mesh' ? src.size / 2 : null
  const lo = meshRange ? -meshRange : frames[0]?.offset_um ?? -70, hi = meshRange ?? frames[frames.length - 1]?.offset_um ?? 60
  const canSlice = live.live && (src.kind === 'mesh' || live.meshes.some((m) => m.id === builtin && m.ready))
  const stepUm = canSlice ? 0.5 : (hi - lo) / Math.max(1, frames.length - 1)
  const layers = layersOf(groups)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input, select')) return
      if (e.key === 'ArrowUp') { e.preventDefault(); setOff((x) => Math.min(x + stepUm, hi)) }
      if (e.key === 'ArrowDown') { e.preventDefault(); setOff((x) => Math.max(x - stepUm, lo)) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [stepUm, lo, hi])

  // live: re-slice (and, past the Source step, re-paint) whenever the cut or a layer group changes. One request at a
  // time: while it runs, later changes collapse into one follow-up for the latest position, so the 2D map keeps
  // up while the slider is dragged (cancelling on every change left it frozen until the slider stopped).
  const paintNeeded = step !== 0
  const slicer = useRef<{ busy: boolean; next: (() => void) | null; key: string }>({ busy: false, next: null, key: '' })
  const [slicing, setSlicing] = useState(false)
  useEffect(() => {
    if (src.kind === 'mask' || !canSlice || !sweep || sweep instanceof Error) { slicer.current.next = null; setCut(null); return }
    const key = `${src.kind === 'mesh' ? src.id : builtin}|${sweep.normal.join()}`        // drop answers for another mesh or direction
    if (key !== slicer.current.key) { slicer.current.key = key; setCut(null) }
    const body = { mesh: src.kind === 'mesh' ? src.id : builtin, offset_um: off, normal: sweep.normal, paint: paintNeeded, layers, seed }
    const fire = () => {
      slicer.current.busy = true; setSlicing(true)
      post<SliceRes>('/api/slice', body)
        .then((r) => { if (slicer.current.key === key) { setCut(r); setErr('') } })
        .catch((e) => setErr(e.message))
        .finally(() => {
          slicer.current.busy = false
          const next = slicer.current.next; slicer.current.next = null
          if (next) next(); else setSlicing(false)
        })
    }
    if (slicer.current.busy) slicer.current.next = fire
    else fire()
  }, [canSlice, off, JSON.stringify(layers), sweep, src, seed, paintNeeded])

  // live: repaint an uploaded mask when the layer groups change
  useEffect(() => {
    if (src.kind !== 'mask' || !live.live) return
    const ctl = new AbortController()
    const fd = new FormData()
    fd.set('mask', src.file); fd.set('layers', JSON.stringify(layers)); fd.set('seed', String(seed))
    setBusy('Painting your mask…')
    post<PaintRes>('/api/paint', fd, ctl.signal).then((r) => { setPainted(r); setErr('') })
      .catch((e) => { if (e.name !== 'AbortError') setErr(e.message) }).finally(() => setBusy(''))
    return () => ctl.abort()
  }, [src, JSON.stringify(layers), live.live, seed])

  if (sweep instanceof Error) return <Center>Couldn't load the recorded cuts ({sweep.message}).</Center>
  if (!sweep) return <Center>Loading the 3D tissue…</Center>

  const near = frames.reduce((b, f) => (Math.abs(f.offset_um - off) < Math.abs(b.offset_um - off) ? f : b), frames[0])
  const shownOff = cut || src.kind === 'mesh' ? off : near.offset_um
  const img = src.kind === 'mask'
    ? { mask: painted?.mask, polyt: painted?.polyt, dapi: painted?.dapi, cells: painted?.cells ?? 0, widthUm: (painted?.w ?? 0) * (painted?.um_per_px ?? 0.324) }
    : { mask: cut?.mask ?? (src.kind === 'builtin' ? `${S}mask_${pad(near.i)}.png` : undefined),
        // a live cut not painted yet shows no image rather than a recorded one of a different cut
        polyt: cut ? cut.polyt : src.kind === 'builtin' ? `${S}polyt_${pad(near.i)}.jpg` : undefined,
        dapi: cut ? cut.dapi : src.kind === 'builtin' ? `${S}dapi_${pad(near.i)}.jpg` : undefined,
        cells: cut && !cut.empty ? cut.cells : src.kind === 'builtin' ? near.cells : 0,
        widthUm: (cut?.w ?? near.w) * sweep.um_per_px }
  const c = cmp && !(cmp instanceof Error) ? cmp : null
  const hist = mine?.hist ?? c?.draws[draw]?.hist
  const tissue = builtin === 'callus' ? 'Callus' : 'Root'
  const sourceName = src.kind === 'builtin' ? `${tissue} (3D mesh)` : src.kind === 'mesh' ? src.name : src.file.name

  const uploadMesh = async (f?: File) => {
    if (!f) return
    const fd = new FormData(); fd.set('file', f)
    setBusy('Reading your mesh…'); setErr('')
    try {
      const r = await post<{ id: string; name: string; cells: number; size_um: number[] }>('/api/mesh', fd)
      setSrc({ kind: 'mesh', id: r.id, name: r.name, cells: r.cells, size: Math.max(...r.size_um) }); setOff(0)
    } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }
  const compareMine = async (real?: File, mask?: File) => {
    if (!real || !mask) return setErr('Add both a real PolyT TIFF and its mask (same region).')
    const fd = new FormData(); fd.set('real', real); fd.set('mask', mask); fd.set('layers', JSON.stringify(layers))
    setBusy('Painting your mask…'); setErr('')
    try { setMine(await post<PaintRes>('/api/paint', fd)) } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }
  const download = async () => {
    const fd = new FormData(); fd.set('n', String(n)); fd.set('layers', JSON.stringify(layers))
    if (src.kind === 'mask') fd.set('mask', src.file); else fd.set('mesh_id', src.kind === 'mesh' ? src.id : builtin)
    setBusy(`Making ${n} ${src.kind === 'mask' ? 'paintings' : 'cuts'}…`); setErr('')
    try {
      const r = await fetch('/api/generate', { method: 'POST', body: fd })
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `The server answered ${r.status}.`)
      const url = URL.createObjectURL(await r.blob())
      Object.assign(document.createElement('a'), { href: url, download: `wallflower_pairs_${r.headers.get('X-Pairs') ?? n}.zip` }).click()
      setTimeout(() => URL.revokeObjectURL(url), 5000)
    } catch (e) { setErr((e as Error).message) } finally { setBusy('') }
  }

  return (
    <div className="canvas">
      {/* the stage: the 3D tissue while choosing the cut, otherwise the 2D images */}
      {step === 0 && src.kind === 'builtin' ? (
        <div style={{ position: 'absolute', inset: 0 }}>
          <TissueView normal={sweep.normal} offset={shownOff} mode={colorBy} capLook={capLook} legend={sweep.legend} />
        </div>
      ) : (
        <div className="imgframe">
          {step === 2 ? (
            <ReactCompareSlider key={`${draw}-${mine ? 1 : 0}`} style={{ position: 'absolute', inset: 0 }}
              itemOne={<Frame>{(mine?.real ?? (c && G + 'real_polyt.png')) && <Stain src={mine?.real ?? G + 'real_polyt.png'} color="polyt" />}{showOutlines && <img className="layer" src={mine?.mask ?? G + 'mask.png'} alt="Expert outlines" />}</Frame>}
              itemTwo={<Frame>{<Stain src={mine?.polyt ?? `${G}fake_polyt_${draw}.png`} color="polyt" />}{showOutlines && <img className="layer" src={mine?.mask ?? G + 'mask.png'} alt="Expert outlines" />}</Frame>} />
          ) : step === 0 ? (
            <Frame>{img.mask ? <img className="layer" src={img.mask} alt="Cell map, one colour per cell" style={{ objectFit: 'contain', imageRendering: 'pixelated' }} /> : <Hint>{src.kind === 'mesh' ? 'Move the cut to slice your mesh.' : 'Painting…'}</Hint>}</Frame>
          ) : (
            <Frame><PaintStage img={img} mode={view} /></Frame>
          )}
          {(step === 1 || step === 3) && img.polyt && <div className="chanbar"><ChannelSwitch modes={img.dapi ? ALL_MODES : ALL_MODES.filter((m) => m !== 'dapi' && m !== 'both')} value={view} onChange={setView} /></div>}
          {step === 2 && <>
            <span className="tag" style={{ left: 12 }}>Real{mine ? ' (yours)' : ' callus 1'}</span>
            <span className="tag" style={{ right: 12 }}>Generated from {mine ? 'your' : "the expert's"} outlines</span>
          </>}
          {step !== 2 && img.widthUm > 0 && <div className="scalebar"><i style={{ width: `${(50 / img.widthUm) * 100}%`, minWidth: 20 }} />50 µm</div>}
        </div>
      )}
      {busy && <div className="busy" role="status" style={{ zIndex: 7 }}><b>{busy}</b></div>}

      <Glass className="panel panel--left">
        {step === 0 && <>
          <h2>Where the cells come from</h2>
          <p className="lede">Training a segmentation model needs images where every cell is already outlined. We make them from tissue whose cells are known.</p>
          <button type="button" className="choice" aria-pressed={src.kind === 'builtin'} onClick={() => { setSrc({ kind: 'builtin' }); setOff(-2.7) }}>
            <b>{tissue} · 3D mesh</b><span>{builtin === 'callus'
              ? `${(sweep.cells ?? 1903).toLocaleString()} cells segmented from a confocal stack (MorphoGraphX), at ${sweep.info?.um_per_voxel?.toFixed(2) ?? '0.40'} µm per voxel. Cells cut off by the scan's edge are left out.`
              : '1,847 labelled cells, imaged in 3D (MorphoGraphX)'}</span>
          </button>
          {live.live ? <>
            <Upload label={src.kind === 'mesh' ? src.name : 'Your 3D mesh (.ply)'} hint={src.kind === 'mesh' ? `${src.cells.toLocaleString()} cells · click to replace` : 'MorphoGraphX export with a label per cell'} accept=".ply" active={src.kind === 'mesh'} onFile={uploadMesh} />
            <Upload label={src.kind === 'mask' ? src.file.name : 'Your 2D mask (.tif)'} hint={src.kind === 'mask' ? 'click to replace' : 'One number per cell, e.g. an expert annotation'} accept=".tif,.tiff" active={src.kind === 'mask'} onFile={(f) => f && setSrc({ kind: 'mask', file: f })} />
          </> : <p className="src">Start the server (./demo.sh) to use your own mesh or mask.</p>}
          {src.kind !== 'mask' && <>
            {src.kind === 'builtin' && <>
              <h3>Cut direction</h3>
              <div className="seg" role="group" aria-label="Cut direction">
                {AXES.map((a) => <button key={a.id} type="button" aria-pressed={axis === a.id}
                  onClick={() => { setAxis(a.id); setOff(a.id === 'tilted' ? -2.7 : 0) }}>{a.label}</button>)}
              </div>
            </>}
            <h3>Move the cut</h3>
            <input className="range" type="range" min={lo} max={hi} step={stepUm} value={off} onChange={(e) => setOff(+e.target.value)} aria-label="Cut depth in micrometres" />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }} className="muted">
              <span>{shownOff > 0 ? '+' : ''}{shownOff.toFixed(1)} µm from the centre</span><span>↑ ↓ keys</span>
            </div>
            <p className="src">{canSlice ? 'Live: every position is sliced on this laptop.' : 'Recorded: the cut snaps to 30 saved positions. Start the server for any position.'}</p>
          </>}
          {src.kind === 'builtin' && <>
            <h3>Colour the 3D cells by</h3>
            <div className="seg" role="group" aria-label="Colour cells by">
              {(Object.keys(MODES) as ColorMode[]).map((k) => <button key={k} type="button" aria-pressed={colorBy === k} onClick={() => setColorBy(k)}>{MODES[k].label}</button>)}
            </div>
            <h3>Cut face</h3>
            <div className="seg" role="group" aria-label="Cut face look">
              <button type="button" aria-pressed={capLook === 'cells'} onClick={() => setCapLook('cells')}>Cells</button>
              <button type="button" aria-pressed={capLook === 'membrane'} onClick={() => setCapLook('membrane')}>Walls only</button>
            </div>
          </>}
        </>}
        {step === 1 && <>
          <h2>Paint it like a microscope</h2>
          <p className="lede">Each switch copies something we measured in real callus images.{canSlice || src.kind === 'mask' ? ' Switch one off and the image repaints.' : ' Start the server to repaint live.'}</p>
          {GROUPS.map((g) => (
            <button key={g.key} type="button" className="choice" aria-pressed={groups[g.key]} disabled={!(canSlice || (src.kind === 'mask' && live.live))}
              onClick={() => setGroups({ ...groups, [g.key]: !groups[g.key] })}>
              <b>{groups[g.key] ? 'On' : 'Off'} · {g.label}</b><span>{g.why}</span>
            </button>
          ))}
          {(canSlice || (src.kind === 'mask' && live.live)) && <button type="button" className="chip" style={{ marginTop: 8 }} onClick={() => setSeed((x) => x + 1)}>New random draw</button>}
        </>}
        {step === 2 && <>
          <h2>Does it look real?</h2>
          <p className="lede">Left: a real image. Right: our generator painting the same cells from their outlines. Drag the line.</p>
          {!mine && c && <>
            <h3>Random draw</h3>
            <div className="chips">
              {c.draws.map((d, i) => <button key={d.seed} type="button" className="chip" aria-pressed={draw === i} onClick={() => setDraw(i)}>{i + 1}</button>)}
            </div>
            <p className="src">Each draw varies brightness, texture and noise on purpose, so a model doesn't learn one look. These are the first four, not picked.</p>
          </>}
          <div className="chips" style={{ marginTop: 8 }}>
            <button type="button" className="chip" aria-pressed={showOutlines} onClick={() => setShowOutlines(!showOutlines)}><i style={{ background: 'var(--expert)' }} />Show outlines</button>
          </div>
          {live.live && <MineForm onGo={compareMine} active={!!mine} reset={() => setMine(null)} />}
        </>}
        {step === 3 && <>
          <h2>Download training pairs</h2>
          <p className="lede">Image + mask pairs ready to train a segmentation model on.</p>
        </>}
        <div className="genaction">
          <h3 style={{ marginTop: step === 3 ? 12 : 16 }}>Make training pairs</h3>
          <p className="muted" style={{ fontSize: 13, margin: '0 0 8px' }}>From <b style={{ color: 'var(--text)' }}>{sourceName}</b>, with the paint switches set in step 2.</p>
          {live.live ? <>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              <select className="field" style={{ flex: 'none', width: 108, height: 40, cursor: 'pointer' }} aria-label="How many" value={n} onChange={(e) => setN(+e.target.value)}>
                {[5, 10, 20, 50, 100].map((k) => <option key={k} value={k}>{k} {src.kind === 'mask' ? 'paintings' : 'cuts'}</option>)}
              </select>
              <button type="button" className="btn" style={{ flex: 1, height: 40, whiteSpace: 'nowrap' }} disabled={!!busy} onClick={download}>Generate ↓</button>
            </div>
            <p className="src">{src.kind === 'mask' ? 'About 1 s per painting.' : 'About 2 s per cut; each cut gives up to 2 tiles of 256 px.'}</p>
          </> : <>
            <a className="btn" href={G + 'sample_pairs.zip'} download style={{ display: 'inline-flex', alignItems: 'center', height: 40, textDecoration: 'none' }}>Sample ↓ · 5 pairs, 2.3 MB</a>
            <p className="src">Start the server to make as many as you need, from your own mesh or mask.</p>
          </>}
        </div>
        {err && <p className="drop drop--error" role="alert" style={{ textAlign: 'left' }}>{err}</p>}
      </Glass>

      <Glass className="panel panel--right" aria-live="polite">
        {step === 0 && <>
          <h2 className="num">{cut?.empty ? 'No tissue here' : img.cells ? `${img.cells.toLocaleString()} cells in this cut` : sourceName}</h2>
          {slicing && <p className="src" style={{ margin: 0 }}>Cutting…</p>}
          <p className="lede">{cut?.empty ? cut.message : src.kind === 'mask' ? 'Your mask is used as it is: every cell keeps its outline.' : 'Cutting the 3D tissue gives a 2D map of cell outlines that is correct by construction: no one has to draw them.'}</p>
          {src.kind === 'builtin' && img.mask && <img src={img.mask} alt="Cell outlines from this cut, one colour per cell" style={{ width: '100%', borderRadius: 10, marginTop: 12, background: '#000', imageRendering: 'pixelated' }} />}
          <p className="src">{builtin === 'callus' ? 'Same colours as the 3D view: cell size. ' : ''}Training cuts were also randomly rescaled and stretched, so the model sees many cell sizes.</p>
        </>}
        {step === 1 && <>
          <h2>Outlines in, microscope image out</h2>
          {(cut?.render_ms ?? painted?.render_ms) != null && <p className="lede">Painted live in {cut?.render_ms ?? painted?.render_ms} ms.</p>}
          <p className="muted" style={{ fontSize: 14 }}><b style={{ color: 'var(--text)' }}>{modeName(view)}:</b> {view === 'labels' && builtin === 'callus' && src.kind === 'builtin' ? 'one region per cell, coloured by cell size as in the 3D view. Colour is not fluorescence.' : view === 'outlined' ? 'both stains with the cut\'s cell outlines. The label is exact by construction: no one drew it.' : CAPTIONS[view]}</p>
          <p className="muted" style={{ fontSize: 13 }}>Switch views on the image (bottom right). Real callus PolyT and DAPI look alike too: most cells show no nucleus in a section.</p>
          <p className="src">No single switch moved the training score beyond noise (E11): the mix matters, not one effect.</p>
        </>}
        {step === 2 && <>
          <h2>Brightness, real vs generated</h2>
          {hist && <HistLines h={hist} />}
          {hist && <p className="muted" style={{ fontSize: 13, margin: '4px 0 0' }}>Median brightness: real {Math.round(hist.real_median).toLocaleString()}, generated {Math.round(hist.fake_median).toLocaleString()} (camera counts).</p>}
          <h3>The real test: train on fake, score on real</h3>
          <p className="muted" style={{ fontSize: 14, margin: 0 }}>Looking right isn't enough. The team's generator, trained on generated images only, scored on real callus:</p>
          {R.team_synth.realism.map((r, i) => (
            <div key={r.label} style={{ marginTop: 8 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}><span>{r.label}</span><span className="num">{ap(r.ap)}</span></div>
              <div className="bar"><i style={{ width: `${(r.ap / 0.3) * 100}%`, background: r.who === 'stock' ? 'var(--stock)' : 'var(--ours)', opacity: r.who === 'stock' ? 1 : 0.45 + i * 0.18 }} /></div>
            </div>
          ))}
          <p className="src">The images here come from the hand-built painter that runs on this laptop; the GAN-refined set lives on the cluster · {R.team_synth.src}</p>
        </>}
        {step === 3 && <>
          <h2>What's in the zip</h2>
          <ul className="muted" style={{ fontSize: 14, paddingLeft: 18, lineHeight: 1.5 }}>
            <li><b style={{ color: 'var(--text)' }}>name_img.tif</b>: 2 channels, PolyT and DAPI</li>
            <li><b style={{ color: 'var(--text)' }}>name_img_masks.tif</b>: one number per cell, 0 = background</li>
            <li><b style={{ color: 'var(--text)' }}>name.json</b>: how each image was cut and painted</li>
            <li>README.txt, layers.json</li>
          </ul>
          <h3>Train Cellpose on it</h3>
          <pre style={{ fontSize: 12, whiteSpace: 'pre-wrap', background: 'rgba(0,0,0,0.3)', padding: 10, borderRadius: 8, margin: 0 }}>cellpose --train --dir pairs/ --img_filter _img --mask_filter _masks</pre>
          <p className="src">About 0.32 µm per pixel, 3× coarser than MERSCOPE's 0.108. Our best recipe: train on these first, then on a few real outlined crops.</p>
        </>}
      </Glass>
    </div>
  )
}

function HistLines({ h }: { h: Hist }) {
  const W = 300, H = 90, n = h.real.length
  const top = Math.max(...h.real, ...h.fake) || 1
  const pts = (v: number[]) => v.map((y, i) => `${(i + 0.5) * (W / n)},${H - (y / top) * H}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H + 14}`} width="100%" role="img" aria-label="Brightness histograms of the real and generated images">
      <polyline fill="none" stroke="var(--muted)" strokeWidth={2} points={pts(h.real)} />
      <polyline fill="none" stroke="var(--ours)" strokeWidth={2} points={pts(h.fake)} />
      <text x={0} y={H + 12} fontSize={10} fill="var(--muted)">darker</text>
      <text x={W} y={H + 12} fontSize={10} fill="var(--muted)" textAnchor="end">brighter</text>
      <text x={W} y={10} fontSize={10} fill="var(--muted)" textAnchor="end">— real</text>
      <text x={W} y={22} fontSize={10} fill="var(--ours)" textAnchor="end">— generated</text>
    </svg>
  )
}

function MineForm({ onGo, active, reset }: { onGo: (real?: File, mask?: File) => void; active: boolean; reset: () => void }) {
  const [real, setReal] = useState<File>()
  const [mask, setMask] = useState<File>()
  return <>
    <h3>Compare with your own image</h3>
    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
      <Upload label={real?.name ?? 'Real PolyT'} hint=".tif" accept=".tif,.tiff" active={!!real} onFile={setReal} small />
      <Upload label={mask?.name ?? 'Its mask'} hint=".tif, same region" accept=".tif,.tiff" active={!!mask} onFile={setMask} small />
    </div>
    <div style={{ display: 'flex', gap: 8, marginTop: 8 }}>
      <button type="button" className="btn" disabled={!real || !mask} onClick={() => onGo(real, mask)}>Compare</button>
      {active && <button type="button" className="btn btn--ghost" onClick={reset}>Back to callus 1</button>}
    </div>
  </>
}

function Upload({ label, hint, accept, active, onFile, small = false }: { label: string; hint: string; accept: string; active: boolean; onFile: (f?: File) => void; small?: boolean }) {
  return (
    <div className="drop" style={{ marginTop: 6, padding: small ? 10 : undefined, boxShadow: active ? 'inset 0 0 0 1.5px rgba(255,255,255,0.55)' : undefined }}>
      <strong>{label}</strong>{hint}
      <input type="file" accept={accept} aria-label={label} onChange={(e) => onFile(e.target.files?.[0])} />
    </div>
  )
}

function Frame({ children }: { children: ReactNode }) {
  return <div style={{ position: 'absolute', inset: 0, background: '#000' }}>{children}</div>
}

function Hint({ children }: { children: ReactNode }) {
  return <p className="muted" style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', margin: 0 }}>{children}</p>
}

/** The painted image in the chosen view; outlines are traced from the cell map in the browser. */
function PaintStage({ img, mode }: { img: { mask?: string; polyt?: string; dapi?: string }; mode: ChannelMode }) {
  const edges = useEdges(img.mask)
  if (!img.polyt && !(mode === 'labels' && img.mask)) return <Hint>Painting this cut…</Hint>
  return <ChannelLayers mode={mode} polyt={img.polyt} dapi={img.dapi} labels={img.mask} outlines={edges} fit="contain" />
}

