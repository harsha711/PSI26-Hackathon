import { useEffect, useRef, useState, type ReactNode } from 'react'
import { ReactCompareSlider } from 'react-compare-slider'
import { Glass } from '../glass/Glass'
import { useJSON, pct, ap } from '../lib/data'
import { cancelRun, post, useLive, type SegRes } from '../lib/api'
import R from '../data/results.json'
import { CompareModels, type CompareData } from './CompareModels'

export const SEGMENT_STEPS = ['Choose image', 'Compare models', 'Your run vs expert', 'Where to annotate', 'RNA in cells']

type Seg = {
  size: [number, number]; um_per_px: number; expert_cells: number
  transcripts: { in_window: number; genes: number; in_expert_cell: number; top: { gene: string; n: number }[] }
  stock?: { cells: number; seconds: number; tp: number; fp: number; fn: number; ap50_window: number; rna_same_cell_as_expert: number }
  advisor?: { grid: number; tiles: { r: number; c: number; unsure: number; rank?: number }[]; spearman_unsure_vs_f1?: number }
}
type Source = {
  live: boolean; polyt: string; dapi?: string
  outlines: string; outlineColor: string; outlineLabel: string
  expert?: string; expertLabel: string
  advisor?: Seg['advisor']; transcripts?: string; widthUm: number
}

const D = '/data/segment/'
const GENE_COLORS = ['#FFC828', '#50C8FF', '#8CFF8C']
const NAMES: Record<string, string> = { stock: 'Stock Cellpose', adit_v3_mac: 'Adit v3', adit_v3: 'Adit v3' }

export function Segment({ step, go }: { step: number; go: (s: number) => void }) {
  const seg = useJSON<Seg>(D + 'segment.json')
  const cmp = useJSON<CompareData>('/data/compare/compare.json')
  const live = useLive()
  const [chan, setChan] = useState({ polyt: true, dapi: false, gray: false })
  const [model, setModel] = useState('stock')
  const bestId = live.live ? [...live.models].filter((m) => m.ready && m.val_ap != null).sort((x, y) => (y.val_ap ?? 0) - (x.val_ap ?? 0))[0]?.id : undefined
  useEffect(() => { if (bestId) setModel(bestId) }, [bestId])   // start on the best model this laptop has
  const [flip, setFlip] = useState(0)
  const [files, setFiles] = useState<{ polyt?: File; dapi?: File; mask?: File }>({})
  const [res, setRes] = useState<(SegRes & { sample?: string }) | null>(null)
  const [running, setRunning] = useState<number | null>(null)
  const [error, setError] = useState('')
  const ctl = useRef<AbortController | null>(null)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Space' && step === 2 && !(e.target as HTMLElement).closest('input, button')) { e.preventDefault(); setFlip((f) => f + 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [step])

  useEffect(() => {          // elapsed-seconds counter while the GPU works
    if (running === null) return
    const id = setInterval(() => setRunning((r) => (r === null ? r : r + 1)), 1000)
    return () => clearInterval(id)
  }, [running === null])

  if (step === 1) return <CompareModels />
  if (seg instanceof Error) return <Center>Couldn't load the recorded callus image ({seg.message}). Run web/scripts/export_assets.py, then reload.</Center>
  if (!seg) return <Center>Loading the recorded callus image…</Center>

  const run = async (sample?: string) => {
    const fd = new FormData()
    fd.set('model', model)
    if (sample) fd.set('sample', sample)
    else {
      if (!files.polyt) return setError('Add a PolyT TIFF first.')
      fd.set('polyt', files.polyt)
      if (files.dapi) fd.set('dapi', files.dapi)
      if (files.mask) fd.set('mask', files.mask)
    }
    ctl.current?.abort()
    ctl.current = new AbortController()
    setError(''); setRunning(0)
    try {
      const r = await post<SegRes>('/api/segment', fd, ctl.current.signal)
      setRes({ ...r, sample })
      go(2)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setError((e as Error).message)
    } finally { setRunning(null) }
  }

  const src: Source = res ? {
    live: true, polyt: res.polyt, dapi: res.dapi,
    outlines: res.outlines, outlineColor: res.model === 'stock' ? 'var(--stock)' : 'var(--ours)', outlineLabel: NAMES[res.model] ?? res.model,
    expert: res.expert, expertLabel: 'Expert',
    advisor: res.advisor, transcripts: res.sample === 'callus_1' ? D + 'transcripts.png' : undefined,
    widthUm: res.size[1] * 0.108,
  } : {
    live: false, polyt: D + 'polyt.png', dapi: D + 'dapi.png',
    outlines: D + 'stock.png', outlineColor: 'var(--stock)', outlineLabel: 'Stock Cellpose',
    expert: D + 'expert.png', expertLabel: 'Expert',
    advisor: seg.advisor, transcripts: D + 'transcripts.png', widthUm: seg.size[1] * seg.um_per_px,
  }

  const barUm = src.widthUm > 150 ? 50 : 20
  const image = (
    <>
      {chan.polyt && <Chan src={src.polyt} color="var(--polyt)" />}
      {chan.dapi && src.dapi && <Chan src={src.dapi} color="var(--dapi)" />}
    </>
  )
  const models = live.live ? live.models.filter((m) => m.ready) : []
  const sampleName = res ? (res.sample ? 'Callus 1 (live)' : files.polyt?.name ?? 'Your image') : 'Callus 1 (recorded)'

  return (
    <div className="canvas" data-gray={chan.gray ? '1' : '0'}>
      <div className="imgframe">
        {step === 2 ? (
          <ReactCompareSlider key={`${flip}-${res?.seconds}`} defaultPosition={flip % 2 ? 85 : 50} style={{ position: 'absolute', inset: 0 }}
            itemOne={<Stack>{image}<img className="layer" src={src.outlines} alt={`${src.outlineLabel} outlines`} /></Stack>}
            itemTwo={<Stack>{image}{src.expert && <img className="layer" src={src.expert} alt="Expert outlines in yellow" />}</Stack>} />
        ) : (
          <Stack>
            {image}
            {step === 0 && (src.expert ? <img className="layer" src={src.expert} alt="Expert outlines in yellow" />
              : <img className="layer" src={src.outlines} alt={`${src.outlineLabel} outlines`} />)}
            {step === 3 && src.advisor && (
              <div className="tiles6" aria-label="Crops ranked by how unsure the model is">
                {src.advisor.tiles.map((t) => <div key={`${t.r}-${t.c}`} className={t.rank ? 'hot' : ''}>{t.rank && <span>{t.rank}</span>}</div>)}
              </div>
            )}
            {step === 4 && <>
              <img className="layer" src={src.expert ?? src.outlines} alt="" style={{ opacity: 0.35 }} />
              {src.transcripts && <img className="layer" src={src.transcripts} alt="RNA molecules of the three most common genes" />}
            </>}
          </Stack>
        )}
        {step === 2 && <>
          <span className="tag" style={{ left: 12 }}><i style={{ background: src.outlineColor }} />{src.outlineLabel}</span>
          <span className="tag" style={{ right: 12 }}><i style={{ background: 'var(--expert)' }} />{src.expert ? src.expertLabel : 'No expert outlines'}</span>
        </>}
        {running !== null && <div className="busy" role="status"><b>Outlining cells on the {live.live && live.device === 'mps' ? 'laptop GPU' : 'server'}…</b><span>{running} s · {model === 'stock' ? 'usually 10–20 s' : 'about 2–3 min'} for a 2,000 px crop</span>
          <button type="button" className="chip" style={{ justifySelf: 'center', marginTop: 10, pointerEvents: 'auto' }} onClick={() => cancelRun(ctl.current)}>Cancel</button></div>}
        <div className="scalebar"><i style={{ width: `${(barUm / src.widthUm) * 100}%`, minWidth: 30 }} />{barUm} µm</div>
      </div>

      <Glass className="panel panel--left">
        <h2>Your image</h2>
        <p className="lede">{res && !res.sample ? `${files.polyt?.name}: ${res.size[1]} × ${res.size[0]} px.` : 'Callus 1, a sample no model trained on. A 259 µm window, shown at one third of full resolution.'}</p>
        <button type="button" className="choice" aria-pressed={!res || !!res.sample} onClick={() => setRes(null)}>
          <b>Callus 1</b><span>Held-out check sample · {seg.expert_cells} cells outlined by an expert</span>
        </button>
        {live.live ? <>
          <FileSlot label="PolyT .tif" hint="Required · one plane, up to 2,048 px a side" file={files.polyt} set={(f) => setFiles({ ...files, polyt: f })} big />
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <FileSlot label="DAPI" hint="Optional" file={files.dapi} set={(f) => setFiles({ ...files, dapi: f })} />
            <FileSlot label="Expert mask" hint="Optional, to score" file={files.mask} set={(f) => setFiles({ ...files, mask: f })} />
          </div>
          <h3>Model</h3>
          {models.map((m) => (
            <button key={m.id} type="button" className="choice" aria-pressed={model === m.id} onClick={() => setModel(m.id)} title={m.describe}>
              <b>{NAMES[m.id] ?? m.id}</b><span>{m.owner} · scores {m.val_ap != null ? ap(m.val_ap) : 'n/a'} on held-out callus</span>
            </button>
          ))}
          {models.length < 2 && <p className="src" style={{ marginTop: 0 }}>Only stock Cellpose is on this laptop. Copy a teammate's card folder into final_candidates/ and restart the server to add theirs.</p>}
          <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
            <button type="button" className="btn" disabled={running !== null || !files.polyt} onClick={() => run()}>Outline my image</button>
            <button type="button" className="btn btn--ghost" disabled={running !== null} onClick={() => run('callus_1')}>Run on callus 1</button>
          </div>
          {error && <p className="drop drop--error" role="alert" style={{ textAlign: 'left' }}>{error}</p>}
        </> : <>
          <div className="drop">
            <strong>Drop a PolyT .tif to try your own</strong>Start the Wallflower server on this laptop to outline your own images. Files never leave this computer.
          </div>
        </>}
        <h3>Stains</h3>
        <div className="chips">
          <Toggle on={chan.polyt} set={(v) => setChan({ ...chan, polyt: v })} color="var(--polyt)">PolyT (RNA)</Toggle>
          <Toggle on={chan.dapi} set={(v) => setChan({ ...chan, dapi: v })} color="var(--dapi)">DAPI (nuclei)</Toggle>
          <Toggle on={chan.gray} set={(v) => setChan({ ...chan, gray: v })}>Greyscale</Toggle>
        </div>
      </Glass>

      <Glass className="panel panel--right" aria-live="polite">
        <p className="src" style={{ marginTop: 0, marginBottom: 6 }}>{sampleName}{res ? ` · ${res.seconds} s on ${res.device}` : ''}</p>
        {step === 0 && <>
          <h2>What you're looking at</h2>
          <p className="lede">PolyT lights up RNA in each cell. The yellow lines are an expert's outlines. Every RNA dot has to land inside the right outline before you can say which genes a cell uses.</p>
          <h3>Plant cells are hard</h3>
          <p className="muted" style={{ fontSize: 14 }}>Cellpose learned on cells about 30 px across. Callus cells have a median of about 114 px at full resolution, reach 1,600 px, are stretched, and their walls aren't stained.</p>
          <p className="src">Next: compare models on the same image (→)</p>
        </>}
        {step === 2 && (res ? <LiveScore res={res} /> : <>
          <h2>Cells drawn correctly</h2>
          <p className="lede"><span className="term" title="Strict AP@0.5 = correct ÷ (correct + false alarms + misses), on all of callus 1">Out of every 100 cells</span>, counting misses and false alarms against the model.</p>
          <div className="stat">
            <div><div className="stat__n num" style={{ color: 'var(--stock)' }}>{Math.round(R.callus1.stock * 100)}</div><div className="stat__l"><i style={{ background: 'var(--stock)' }} />Stock</div></div>
            <div><div className="stat__n num" style={{ color: 'var(--ours)' }}>{Math.round(R.callus1.ours * 100)}</div><div className="stat__l"><i style={{ background: 'var(--ours)' }} />Ours</div></div>
          </div>
          <p className="src">Whole callus 1 · {R.callus1.src}</p>
          {seg.stock && <>
            <h3>In this window</h3>
            <p className="muted" style={{ fontSize: 14 }}>Stock Cellpose found <b style={{ color: 'var(--text)' }}>{seg.stock.cells}</b> cells; the expert outlined {seg.expert_cells}. {seg.stock.tp} of them match.</p>
          </>}
          <SizeBars />
        </>)}
        {step === 3 && <>
          <h2>Outline these first</h2>
          <p className="lede">Numbered crops are where the model is least sure of itself. Outlining a few well-chosen crops beat outlining everything.</p>
          <div className="stat">
            <div><div className="stat__n num">11 %</div><div className="stat__l">of cells outlined</div></div>
            <div><div className="stat__n num" style={{ fontSize: 28 }}>≈ all</div><div className="stat__l">same score ({ap(R.cliff[1].real)} vs {ap(R.cliff[2].real)})</div></div>
          </div>
          <h3>Which crops matters most</h3>
          <p className="muted" style={{ fontSize: 14 }}>Three random 3 % picks scored {ap(R.picks.min)} to {ap(R.picks.max)}. Starting from our synthetic images added +{ap(R.picks.gain_mean)} on top, {R.picks.positive} picks.</p>
          {src.advisor && <p className="src">Ranking: share of tissue where {src.outlineLabel} is unsure.{src.advisor.spearman_unsure_vs_f1 != null && ` Check against the expert: ρ = ${src.advisor.spearman_unsure_vs_f1.toFixed(2)} (closer to −1 means unsure tiles really are the wrong ones), so treat it as a hint.`} · {R.picks.src}</p>}
          {!src.advisor && <p className="src">No ranking for this run.</p>}
        </>}
        {step === 4 && <>
          <h2>Does each RNA land in the right cell?</h2>
          {src.transcripts ? <>
            <p className="lede">{seg.transcripts.in_window.toLocaleString()} molecules of {seg.transcripts.genes} genes sit in this window. Three common genes are shown.</p>
            <div className="chips" style={{ margin: '10px 0' }}>
              {seg.transcripts.top.map((g, i) => <span key={g.gene} className="chip" aria-pressed="true"><i style={{ background: GENE_COLORS[i] }} />{g.gene} · {g.n.toLocaleString()}</span>)}
            </div>
          </> : <p className="lede">Transcripts are only bundled for callus 1. Uploading a transcript table is next on the list.</p>}
          {res?.rna && <>
            <h3>This run</h3>
            <div className="stat">
              <div><div className="stat__n num" style={{ color: src.outlineColor }}>{pct(res.rna.same_cell_as_expert)}</div><div className="stat__l"><i style={{ background: src.outlineColor }} />{src.outlineLabel}</div></div>
            </div>
          </>}
          {cmp && !(cmp instanceof Error) && cmp.whole.stock && cmp.whole.adit_v3 && <>
            <h3>Whole callus 1 + 2</h3>
            <div className="stat">
              <div><div className="stat__n num" style={{ color: 'var(--stock)' }}>{pct(cmp.whole.stock.rna_same_cell)}</div><div className="stat__l"><i style={{ background: 'var(--stock)' }} />Stock</div></div>
              <div><div className="stat__n num" style={{ color: 'var(--ours)' }}>{pct(cmp.whole.adit_v3.rna_same_cell)}</div><div className="stat__l"><i style={{ background: 'var(--ours)' }} />Ours (Adit v3)</div></div>
            </div>
            <p className="src">Every filtered transcript on both held-out samples · Hazel job 12</p>
          </>}
          <p className="muted" style={{ fontSize: 14, marginTop: 8 }}>Share of RNA assigned to the same cell as with the expert's outlines. The filtered transcript file keeps only in-cell molecules ({pct(seg.transcripts.in_expert_cell, 1)} sit in an expert cell), so "inside any cell" can't tell models apart.</p>
        </>}
      </Glass>
    </div>
  )
}

function LiveScore({ res }: { res: SegRes }) {
  const color = res.model === 'stock' ? 'var(--stock)' : 'var(--ours)'
  return <>
    <h2 className="num">{res.cells} cells found</h2>
    <p className="lede">{res.describe}</p>
    {res.score ? <>
      <h3><span className="term" title="Strict AP@0.5 = correct ÷ (correct + false alarms + misses), this crop only">Drawn correctly, out of 100</span></h3>
      <div className="stat">
        <div><div className="stat__n num" style={{ color }}>{Math.round(res.score.ap_strict * 100)}</div><div className="stat__l">this crop</div></div>
        <div><div className="stat__n num" style={{ fontSize: 28 }}>{res.score.tp} / {res.score.expert_cells}</div><div className="stat__l">expert cells matched</div></div>
      </div>
      <p className="muted" style={{ fontSize: 14 }}>{res.score.fp} false alarms, {res.score.fn} misses.</p>
      <p className="src">{res.score.note}</p>
    </> : <p className="muted" style={{ fontSize: 14, marginTop: 10 }}>Add an expert mask to see how many cells it got right.</p>}
    <SizeBars />
  </>
}

function SizeBars() {
  return <>
    <h3>Found, by cell size (held-out callus)</h3>
    {R.sizes.map((s) => (
      <div key={s.label} style={{ marginBottom: 8 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}><span>{s.label}</span><span className="num muted">{pct(s.stock)} → {pct(s.ours)}</span></div>
        <div className="bar"><i style={{ width: pct(s.stock), background: 'var(--stock)' }} /></div>
        <div className="bar" style={{ marginTop: 2 }}><i style={{ width: pct(s.ours), background: 'var(--ours)' }} /></div>
      </div>
    ))}
    <p className="src">Space flips the slider · {R.sizes_src}</p>
  </>
}

function FileSlot({ label, hint, file, set, big = false }: { label: string; hint: string; file?: File; set: (f?: File) => void; big?: boolean }) {
  return (
    <div className="drop" style={big ? undefined : { padding: 10, marginTop: 6 }}>
      <strong>{file ? file.name : label}</strong>{file ? `${(file.size / 1e6).toFixed(1)} MB · click to replace` : hint}
      <input type="file" accept=".tif,.tiff" aria-label={label} onChange={(e) => set(e.target.files?.[0])} />
    </div>
  )
}

function Stack({ children }: { children: ReactNode }) {
  return <div style={{ position: 'absolute', inset: 0 }}>{children}</div>
}

function Chan({ src, color }: { src: string; color: string }) {
  return <div className="chan" style={{ '--c': color } as React.CSSProperties}><img src={src} alt="" /></div>
}

function Toggle({ on, set, color, children }: { on: boolean; set: (v: boolean) => void; color?: string; children: ReactNode }) {
  return <button type="button" className="chip" aria-pressed={on} onClick={() => set(!on)}>{color && <i style={{ background: color }} />}{children}</button>
}

export function Center({ children }: { children: ReactNode }) {
  return <div className="canvas"><p className="muted" style={{ maxWidth: 420, textAlign: 'center' }}>{children}</p></div>
}
