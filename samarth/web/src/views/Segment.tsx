import { useEffect, useRef, useState, type ReactNode } from 'react'
import { ReactCompareSlider } from 'react-compare-slider'
import { Glass } from '../glass/Glass'
import { useJSON, pct } from '../lib/data'
import { cancelRun, post, useLive } from '../lib/api'
import { ALL_MODES, CAPTIONS, ChannelLayers, ChannelSwitch, STAIN_MODES, modeName, useFilledLabels, type ChannelMode } from '../lib/Channels'

/** Segment: the biologist's job. Your image → cells outlined → can I trust them? → take them away.
 *  The two runs on the built-in real window (Wallflower = Adit's v3 model, stock) are recorded with web/scripts/record_segment.py through the same code as a live
 *  run (POST /api/segment), so the page works with the server off. */
export const SEGMENT_STEPS = ['Image', 'Outlines', 'Check', 'Export']

type Hist = { area_hist: number[]; area_bins_um2: number[] }
export type Check = Hist & {
  cells: number; area_um2_median: number; big_cells: number[]; big_rule: string
  score?: { ap_strict: number; tp: number; fp: number; fn: number; expert_cells: number }
  transcripts?: { molecules: number; in_a_cell: number; per_cell_median: number; per_cell_hist: number[]; per_cell_bins: (number | null)[]; same_cell_as_expert?: number }
}
export type Run = {
  run_id: string; model: string; describe: string; device: string; seconds: number; cells: number
  size: [number, number]; um_per_px_display: number; polyt: string; dapi?: string; outlines: string; big: string
  check: Check; expert?: string; expert_check?: Check; tx_dots?: string; exports: string[]
  source?: 'recorded'; label?: string; export_base?: string; recorded?: string
}
type RunsIndex = { sample: string; id?: string; runs: { model: string; label: string; cells: number; seconds: number; file: string }[] }

const D = '/data/segment/'
const NAMES: Record<string, string> = { stock: 'Stock Cellpose', adit_v3_mac: 'Wallflower', adit_v3: 'Wallflower' }
const color = (m: string) => (m === 'stock' ? 'var(--stock)' : 'var(--ours)')
const BIG = '#FB923C'
const EXPERT_NOTES: Partial<Record<ChannelMode, string>> = {
  labels: 'the expert\'s hand-drawn cells, the answer every model is scored against. Colour = estimated cell size, on the same scale as Generate: yellow small, indigo large.',
  outlined: 'the expert\'s outlines on both stains: where the real cell borders are.',
}
const GENE_COLORS = ['#FFC828', '#50C8FF', '#8CFF8C']
const EXPORTS: Record<string, [string, string]> = {
  'mask.tif': ['Label image (TIFF)', 'One number per cell, 0 = background. Opens in Fiji, napari and QuPath; Cellpose and Xenium Ranger can import it.'],
  'cells.geojson': ['Cell outlines (GeoJSON)', 'One polygon per cell, in µm. QuPath, napari and Xenium Ranger (import-segmentation) read it.'],
  'cell_by_gene.csv': ['Cell × gene table (CSV)', 'One row per cell (area, centre, total RNA), one column per gene. Load into Scanpy or Seurat.'],
}

export function Segment({ step, go }: { step: number; go: (s: number) => void }) {
  const live = useLive()
  const index = useJSON<RunsIndex>(D + 'runs.json')
  const idx = index && !(index instanceof Error) ? index : null
  const sampleId = idx?.id ?? 'callus_1'                          // runs.json without an id predates callus 2
  const sampleName = idx?.sample.split(' ·')[0] ?? 'Callus 1'
  const aditRec = useJSON<Run>(D + 'run_adit_v3_mac.json')      // the two saved runs on the built-in window
  const stockRec = useJSON<Run>(D + 'run_stock.json')
  const [left, setLeft] = useState('adit_v3_mac')                  // Outlines step: what each side of the slider shows
  const [right, setRight] = useState('expert')
  const [res, setRes] = useState<Run | null>(null)                 // a live run replaces the recorded one
  const [files, setFiles] = useState<{ polyt?: File; dapi?: File; mask?: File; transcripts?: File }>({})
  const [model, setModel] = useState('stock')
  const bestId = live.live ? [...live.models].filter((m) => m.ready && m.val_ap != null).sort((x, y) => (y.val_ap ?? 0) - (x.val_ap ?? 0))[0]?.id : undefined
  useEffect(() => { if (bestId) setModel(bestId) }, [bestId])   // start on the best model this laptop has
  const [view, setView] = useState<ChannelMode>('both')
  const [layers, setLayers] = useState({ big: true, rna: false })
  const [flip, setFlip] = useState(0)
  const [running, setRunning] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [srcName, setSrcName] = useState('')
  const ctl = useRef<AbortController | null>(null)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Space' && step === 1 && !(e.target as HTMLElement).closest('input, button, select')) { e.preventDefault(); setFlip((f) => f + 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [step])

  useEffect(() => {          // elapsed-seconds counter while the GPU works
    if (running === null) return
    const id = setInterval(() => setRunning((r) => (r === null ? r : r + 1)), 1000)
    return () => clearInterval(id)
  }, [running === null])

  const run = async (sample?: string) => {
    const fd = new FormData()
    fd.set('model', model)
    if (sample) fd.set('sample', sample)
    else {
      if (!files.polyt) return setError('Add a PolyT TIFF first.')
      fd.set('polyt', files.polyt)
      if (files.dapi) fd.set('dapi', files.dapi)
      if (files.mask) fd.set('mask', files.mask)
      if (files.transcripts) fd.set('transcripts', files.transcripts)
    }
    ctl.current?.abort()
    ctl.current = new AbortController()
    setError(''); setRunning(0)
    const label = sample ? `${sampleName} (live)` : files.polyt?.name ?? 'Your image'
    try {
      setRes(await post<Run>('/api/segment', fd, ctl.current.signal))
      setSrcName(label)
      setLeft('live'); setRight('expert')
      go(1)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    } finally { setRunning(null) }
  }

  const adit = aditRec && !(aditRec instanceof Error) ? aditRec : null
  const stockR = stockRec && !(stockRec instanceof Error) ? stockRec : null
  const base = res ?? adit                                        // the image on screen
  const expertLabels = useFilledLabels(base?.expert, base?.um_per_px_display)   // the expert's cells, coloured by size as in Generate
  if (!base) return <Center>{aditRec instanceof Error ? `Couldn't load the recorded run (${aditRec.message}). Run web/scripts/record_segment.py, then reload.` : 'Loading the sample…'}</Center>

  // everything that can sit on either side of the slider: the saved runs only when the image is the built-in window
  const onCallus = !res || srcName === `${sampleName} (live)`
  const sides: Side[] = [
    ...(res ? [{ id: 'live', label: `Your run · ${NAMES[res.model] ?? res.model}`, outlines: res.outlines, color: color(res.model), run: res }] : []),
    ...(onCallus && adit ? [{ id: 'adit_v3_mac', label: 'Wallflower', outlines: adit.outlines, color: 'var(--ours)', run: adit }] : []),
    ...(onCallus && stockR ? [{ id: 'stock', label: 'Stock Cellpose', outlines: stockR.outlines, color: 'var(--stock)', run: stockR }] : []),
    ...(base.expert ? [{ id: 'expert', label: 'Expert', outlines: base.expert, color: 'var(--expert)' }] : []),
  ]
  const sideOf = (id: string) => sides.find((x) => x.id === id) ?? sides[0]
  const L = sideOf(left), Rt = sideOf(right)
  // Check and Export describe one model: the left one, or the right one when the left is the expert
  const r = L.run ?? Rt.run ?? base
  const name = r.label ?? NAMES[r.model] ?? r.model
  const models = sides.filter((x) => x.run)
  const widthUm = base.size[1] * 0.108
  const barUm = widthUm > 150 ? 50 : 20
  // the expert's labels can be shown on their own only on the Image step; later steps draw model outlines on the stains
  const modes = (step === 0 && base.expert ? ALL_MODES : STAIN_MODES).filter((m) => base.dapi || m === 'polyt' || m === 'labels')
  const mode = modes.includes(view) ? view : modes.includes('both') ? 'both' : 'polyt'
  const stains = <ChannelLayers mode={mode} polyt={base.polyt} dapi={base.dapi} labels={expertLabels} outlines={base.expert} />
  const liveModels = live.live ? live.models.filter((m) => m.ready) : []
  const exportHref = (f: string) => (r.export_base ? r.export_base + f : `/api/export/${r.run_id}/${f}`)
  const source = res ? srcName : index && !(index instanceof Error) ? index.sample : sampleName

  return (
    <div className="canvas">
      <div className="imgframe">
        {step === 1 ? (
          <ReactCompareSlider key={`${flip}-${L.id}-${Rt.id}-${base.run_id}`} defaultPosition={flip % 2 ? 85 : 50} style={{ position: 'absolute', inset: 0 }}
            itemOne={<Stack>{stains}<img className="layer" src={L.outlines} alt={`${L.label} outlines`} /></Stack>}
            itemTwo={<Stack>{stains}<img className="layer" src={Rt.outlines} alt={`${Rt.label} outlines`} /></Stack>} />
        ) : (
          <Stack>
            {stains}
            {step >= 2 && <img className="layer" src={r.outlines} alt={`${name} outlines`} style={step === 2 && layers.big ? { opacity: 0.55 } : undefined} />}
            {step === 2 && layers.big && <img className="layer" src={r.big} alt="Unusually large cells in orange" />}
            {step === 2 && layers.rna && (r.tx_dots ?? (!res ? D + 'transcripts.png' : undefined)) && <img className="layer" src={r.tx_dots ?? D + 'transcripts.png'} alt="RNA molecules of the three most common genes" />}
          </Stack>
        )}
        {step === 1 && <>
          <span className="tag" style={{ left: 12 }}><i style={{ background: L.color }} />{L.label} outlines</span>
          <span className="tag" style={{ right: 12 }}><i style={{ background: Rt.color }} />{Rt.label} outlines</span>
        </>}
        {running !== null && <div className="busy" role="status"><b>Outlining cells on the {live.live && live.device === 'mps' ? 'laptop GPU' : 'server'}…</b><span>{running} s · {model === 'stock' ? 'usually 10–20 s' : 'about 5 min'} for a 2,000 px crop</span>
          <button type="button" className="chip" style={{ justifySelf: 'center', marginTop: 10 }} onClick={() => cancelRun(ctl.current)}>Cancel</button></div>}
        {step === 0 && <span className="tag" style={{ left: 12 }}>{res ? srcName : `Real MERSCOPE image · ${sampleName.toLowerCase()}`} · no cell walls are stained</span>}
        {modes.length > 1 && <div className="chanbar"><ChannelSwitch modes={modes} value={mode} onChange={setView} labelsName="Expert labels" /></div>}
        <div className="scalebar"><i style={{ width: `${(barUm / widthUm) * 100}%`, minWidth: 30 }} />{barUm} µm</div>
      </div>

      <Glass className="panel panel--left">
        {step === 0 && <>
          <h2>Your image</h2>
          <p className="lede">Outline every cell, check the result, download it.</p>
          {res
            ? <button type="button" className="btn btn--ghost" style={{ height: 36, marginTop: 4 }} onClick={() => { setRes(null); setLeft('adit_v3_mac'); setRight('expert') }}>Back to {sampleName.toLowerCase()}</button>
            : <p className="muted" style={{ fontSize: 14, margin: '4px 0 0' }}>Showing {sampleName.toLowerCase()}. Its outlines from Wallflower (our model), Stock Cellpose and the expert are ready on the next step.</p>}
          <h3>Outline your own image</h3>
          {live.live ? <>
            <Dropzone files={files} setFiles={setFiles} />
            <div style={{ display: 'flex', gap: 8, marginTop: 10 }}>
              <select className="field" style={{ flex: 1, height: 40, cursor: 'pointer' }} aria-label="Model" value={model} onChange={(e) => setModel(e.target.value)}>
                {liveModels.map((m) => <option key={m.id} value={m.id}>{NAMES[m.id] ?? m.id}{m.val_ap != null ? ` · ${Math.round(m.val_ap * 100)}/100` : ''}</option>)}
              </select>
              <button type="button" className="btn" style={{ height: 40 }} disabled={running !== null || !files.polyt}
                title={running !== null ? 'A run is in progress' : !files.polyt ? 'Add a PolyT image first' : 'Outline every cell in your image'} onClick={() => run()}>Outline</button>
            </div>
            <button type="button" className="linkbtn" disabled={running !== null} title={running !== null ? 'A run is in progress' : undefined} onClick={() => run(sampleId)}>or run {sampleName.toLowerCase()} live ({model === 'stock' ? '~15 s' : '~5 min'})</button>
            {error && <p className="drop drop--error" role="alert" style={{ textAlign: 'left' }}>{error}</p>}
          </> : <p className="muted" style={{ fontSize: 13, margin: 0 }}>Start the server on this laptop (./demo.sh) to outline your own images. Files never leave this computer.</p>}
        </>}
        {step === 1 && <>
          <h2>Compare</h2>
          <p className="lede">Drag the line, or press Space.</p>
          <SidePick label="Left" value={L.id} sides={sides} set={setLeft} />
          <SidePick label="Right" value={Rt.id} sides={sides} set={setRight} />
          <button type="button" className="btn btn--ghost" style={{ height: 34, marginTop: 10 }} onClick={() => { setLeft(Rt.id); setRight(L.id) }}>⇄ Swap sides</button>
        </>}
        {step === 2 && <>
          <h2>On the image</h2>
          {models.length > 1 && <SidePick label="Model" value={models.some((x) => x.run === r) ? models.find((x) => x.run === r)!.id : models[0].id} sides={models} set={setLeft}  />}
          <div className="chips" style={{ marginTop: 8 }}>
            <Toggle on={layers.big} set={(v) => setLayers({ ...layers, big: v })} color={BIG}>Unusually large cells</Toggle>
            <Toggle on={layers.rna} set={(v) => setLayers({ ...layers, rna: v })} color={GENE_COLORS[0]}>RNA dots</Toggle>
          </div>
        </>}
        {step === 3 && <>
          <h2>Take it away</h2>
          <p className="lede">The same cells as on screen, at full resolution.</p>
          {models.length > 1 && <SidePick label="Model" value={models.some((x) => x.run === r) ? models.find((x) => x.run === r)!.id : models[0].id} sides={models} set={setLeft}  />}
        </>}
      </Glass>

      <Glass className="panel panel--right" aria-live="polite">
        <p className="src" style={{ marginTop: 0, marginBottom: 6 }}>{source} · {step === 1 ? `${L.label} vs ${Rt.label}` : name} · {r.seconds} s on {r.device === 'mps' ? 'laptop GPU' : r.device === 'cuda' ? 'cluster GPU' : r.device}{r.recorded ? ` · saved ${r.recorded}` : ''}</p>
        {step === 0 && <>
          <h2>What you're looking at</h2>
          <p className="lede"><b style={{ color: 'var(--polyt)' }}>Magenta</b> is RNA (PolyT stain), <b style={{ color: 'var(--dapi)' }}>blue</b> is DNA (DAPI). The walls between callus cells aren't stained, so a model has to work out where one cell ends and the next begins.</p>
          <p className="muted" style={{ fontSize: 14 }}><b style={{ color: 'var(--text)' }}>{modeName(mode, 'Expert labels')}:</b> {EXPERT_NOTES[mode] ?? CAPTIONS[mode]}</p>
          <p className="muted" style={{ fontSize: 14 }}>Once every cell has an outline, each RNA molecule can be given to a cell, and you can say which genes each cell uses.</p>
          <p className="src">Next: the outlines (→)</p>
        </>}
        {step === 1 && <>
          <h2>Left vs right</h2>
          {[L, Rt].map((x, i) => <SideStats key={i} side={x} expertCells={base.expert_check?.cells} />)}
          <p className="src"><span className="term" title="Strict AP@0.5: correct ÷ (correct + extra + missed). A cell is correct when it overlaps the expert's by at least half.">Drawn correctly, out of 100</span> = cells matching the expert's, counting every extra and missed cell against the model.</p>
        </>}
        {step === 2 && <TrustPanel c={r.check} expert={r.expert_check} name={name} col={color(r.model)} />}
        {step === 3 && <>
          <h2>Downloads</h2>
          {r.exports.map((f) => (
            <a key={f} className="choice" href={exportHref(f)} download style={{ textDecoration: 'none', color: 'inherit', display: 'grid', gap: 2 }}>
              <b>↓ {EXPORTS[f]?.[0] ?? f}</b><span>{EXPORTS[f]?.[1]}</span>
            </a>
          ))}
          {!r.exports.includes('cell_by_gene.csv') && <p className="muted" style={{ fontSize: 14 }}>Add a transcript table when you run the image to also get a cell × gene table.</p>}
          <p className="src">Coordinates: x right, y down, from the image's top-left corner · 0.108 µm per pixel</p>
        </>}
      </Glass>
    </div>
  )
}

function TrustPanel({ c, expert, name, col }: { c: Check; expert?: Check; name: string; col: string }) {
  const t = c.transcripts
  return <>
    <h2>Can you trust it?</h2>
    <h3>Cells and their sizes</h3>
    <p className="muted" style={{ fontSize: 14, margin: '0 0 4px' }}><b className="num" style={{ color: col }}>{c.cells}</b> cells{expert ? <> · the expert drew <b className="num" style={{ color: 'var(--expert)' }}>{expert.cells}</b></> : ''}</p>
    <SizeHist c={c} expert={expert} col={col} />
    <p className="muted" style={{ fontSize: 13, margin: '2px 0 0' }}>
      Share of cells by size. Median {Math.round(c.area_um2_median)} µm²{expert ? `, expert ${Math.round(expert.area_um2_median)} µm²` : ''}. A similar shape with far fewer cells means whole regions were skipped.
    </p>
    <h3>Unusually large cells</h3>
    <p className="muted" style={{ fontSize: 14, margin: 0 }}><b style={{ color: BIG }}>{c.big_cells.length}</b> cells are {c.big_rule}. These are often two cells drawn as one: check them first.</p>
    {t && <>
      <h3>RNA in cells</h3>
      <div className="stat">
        <div><div className="stat__n num" style={{ fontSize: 30, color: col }}>{pct(t.in_a_cell)}</div><div className="stat__l">of RNA lands in a cell</div></div>
        {t.same_cell_as_expert != null && <div><div className="stat__n num" style={{ fontSize: 30, color: col }}>{pct(t.same_cell_as_expert)}</div><div className="stat__l">in the same cell as the expert</div></div>}
      </div>
      <p className="muted" style={{ fontSize: 13, margin: '4px 0 0' }}>{t.molecules.toLocaleString()} molecules · median {Math.round(t.per_cell_median)} per cell{expert?.transcripts ? ` (expert ${Math.round(expert.transcripts.per_cell_median)})` : ''}. RNA outside every cell is lost to the analysis.</p>
    </>}
    <p className="src">Checks biologists use in Xenium Explorer and Vizgen's tools: outlines on the stain, cell sizes, RNA per cell · {name}</p>
  </>
}

/** Share of cells per size bin (log scale), this run vs the expert. */
function SizeHist({ c, expert, col }: { c: Check; expert?: Check; col: string }) {
  const W = 300, H = 92, n = c.area_hist.length
  const norm = (h: number[]) => { const s = h.reduce((a, b) => a + b, 0) || 1; return h.map((v) => v / s) }
  const a = norm(c.area_hist), e = expert ? norm(expert.area_hist) : null
  const top = Math.max(...a, ...(e ?? [0])) || 1
  const bw = W / n
  const tick = (um2: number) => (Math.log(um2 / c.area_bins_um2[0]) / Math.log(c.area_bins_um2[n] / c.area_bins_um2[0])) * W
  return (
    <svg viewBox={`0 0 ${W} ${H + 16}`} width="100%" role="img" aria-label="Cell size histogram">
      {a.map((v, i) => <rect key={i} x={i * bw + 1} y={H - (v / top) * H} width={bw - 2} height={(v / top) * H} rx={2} fill={col} opacity={0.85}><title>{`${Math.round(c.area_bins_um2[i])}–${Math.round(c.area_bins_um2[i + 1])} µm²: ${c.area_hist[i]} cells`}</title></rect>)}
      {e && <polyline fill="none" stroke="var(--expert)" strokeWidth={2} points={e.map((v, i) => `${i * bw + bw / 2},${H - (v / top) * H}`).join(' ')} />}
      {[100, 1000, 10000].map((u) => <text key={u} x={tick(u)} y={H + 13} fontSize={10} fill="var(--muted)" textAnchor="middle">{u.toLocaleString()} µm²</text>)}
      {e && <text x={W} y={10} fontSize={10} fill="var(--expert)" textAnchor="end">— expert</text>}
    </svg>
  )
}

type Files = { polyt?: File; dapi?: File; mask?: File; transcripts?: File }
const ROLES: [keyof Files, string][] = [['polyt', 'PolyT'], ['dapi', 'DAPI'], ['mask', 'Expert mask'], ['transcripts', 'Transcripts']]
/** Guess what a file is from its name: *.csv = transcripts, *dapi* = DAPI, *mask* / *label* = expert mask, else PolyT. */
const roleOf = (f: File): keyof Files =>
  /\.(csv|tsv|txt)$/i.test(f.name) ? 'transcripts' : /dapi/i.test(f.name) ? 'dapi' : /mask|label/i.test(f.name) ? 'mask' : 'polyt'

function Dropzone({ files, setFiles }: { files: Files; setFiles: (f: Files) => void }) {
  const add = (list: FileList | null) => {
    const next = { ...files }
    for (const f of Array.from(list ?? [])) next[roleOf(f)] = f
    setFiles(next)
  }
  const have = ROLES.filter(([k]) => files[k])
  return <>
    <div className="drop" style={{ padding: 12 }}>
      <strong>Drop files here</strong>PolyT .tif (≤ 2,048 px) · optional DAPI, expert mask, transcripts .csv (gene, x, y)
      <input type="file" multiple accept=".tif,.tiff,.csv,.tsv,.txt" aria-label="Add image files" onChange={(e) => add(e.target.files)} />
    </div>
    {have.length > 0 && <ul className="filelist">
      {have.map(([k, label]) => (
        <li key={k}><span className="filelist__role">{label}</span><span className="filelist__name" title={files[k]!.name}>{files[k]!.name}</span>
          <button type="button" aria-label={`Remove ${label}`} onClick={() => setFiles({ ...files, [k]: undefined })}>×</button></li>
      ))}
    </ul>}
    {have.length > 0 && !files.polyt && <p className="src" style={{ color: '#FFC2B8' }}>Add the PolyT image (a .tif without "dapi" or "mask" in its name).</p>}
  </>
}

function Stack({ children }: { children: ReactNode }) {
  return <div style={{ position: 'absolute', inset: 0 }}>{children}</div>
}

/** On/off switch: the ✓ / ○ mark says which state it's in, not just a faint background. */
function Toggle({ on, set, color, children }: { on: boolean; set: (v: boolean) => void; color?: string; children: ReactNode }) {
  return <button type="button" className="chip chip--toggle" aria-pressed={on} onClick={() => set(!on)} title={on ? 'Click to hide' : 'Click to show'}>
    <span className="chip__mark" aria-hidden="true">{on ? '✓' : '○'}</span>{color && <i style={{ background: color }} />}{children}</button>
}

type Side = { id: string; label: string; outlines: string; color: string; run?: Run }

function SidePick({ label, value, sides, set }: { label: string; value: string; sides: Side[]; set: (id: string) => void }) {
  return (
    <label className="sidepick">
      <span>{label}</span>
      <select className="field" value={value} onChange={(e) => set(e.target.value)} aria-label={`${label} side`}>
        {sides.map((x) => <option key={x.id} value={x.id}>{x.label} outlines</option>)}
      </select>
    </label>
  )
}

function SideStats({ side, expertCells }: { side: Side; expertCells?: number }) {
  const sc = side.run?.check.score
  return (
    <div className="sidestats">
      <b><i style={{ background: side.color }} />{side.label}</b>
      {side.run
        ? <span className="num">{side.run.cells} cells{sc ? <> · <strong style={{ color: side.color }}>{Math.round(sc.ap_strict * 100)}</strong> of 100 drawn correctly · {sc.tp} found, {sc.fp} extra, {sc.fn} missed</> : ''}</span>
        : <span className="num">{expertCells ?? '–'} cells, drawn by hand: the reference</span>}
    </div>
  )
}

export function Center({ children }: { children: ReactNode }) {
  return <div className="canvas"><p className="muted" style={{ maxWidth: 420, textAlign: 'center' }}>{children}</p></div>
}
