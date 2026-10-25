import { useEffect, useState, type ReactNode } from 'react'
import { ReactCompareSlider } from 'react-compare-slider'
import { Glass } from '../glass/Glass'
import { useJSON, pct } from '../lib/data'
import { Stain } from '../lib/Stain'

/** Segment → Compare models: any two team models on the same real window, from Hazel job 12 (web/scripts/import_overlays.py).
 *  Here outline colour means what happened to each cell, not which model drew it; the model names sit on the slider. */

type Counts = { true: Record<'good' | 'loose' | 'merged' | 'split' | 'missed', number>; pred: Record<'extra_bg' | 'extra_tissue', number> & Record<string, number> }
type Win = { id: string; split?: 'val' | 'test' | 'leaf'; organ?: string; classified?: string; sample: number; kind: string; width_um: number; expert_cells: number; cards: Record<string, Counts> }
type Whole = { ap50_strict: number; rna_same_cell: number; found_cells_tight: number; n_true: number
  true: Counts['true']; pred: Counts['pred']; by_bin: Record<'small' | 'medium' | 'large', Counts['true']> }
export type CompareData = {
  made: string; job: string; metric: string; note: string; featured: string[]
  classes: { name: string; overlay: string; meaning: string }[]
  windows: Win[]; names: Record<string, { label: string; owner: string }>; whole: Record<string, Whole>
  gallery: Record<string, Record<string, { file: string; sample: number; area_native: number }[]>>
  whole_test?: Record<string, Whole>; featured_test?: string[]
  gallery_test?: Record<string, Record<string, { file: string; sample: number; area_native: number }[]>>
}

const D = '/data/compare/'
const KIND: Record<string, string> = { web: 'packed cells', dense: 'packed cells', edge: 'tissue edge' }
const SHORT: Record<string, string> = { web: 'packed', dense: 'packed', edge: 'edge' }
const organOf = (x: Win) => (x.organ === 'leaf' ? 'Leaf' : 'Callus')
// one colour per outcome, as drawn in the overlays (merged and split share orange; both extras share pink)
export const OUTCOMES = [
  { key: 'good', label: 'Tight outline', color: '#34D399' },
  { key: 'loose', label: 'Loose outline', color: '#60A5FA' },
  { key: 'merged', label: 'Merged or split', color: '#FB923C' },
  { key: 'missed', label: 'Missed', color: '#FFD23F' },
] as const
export const EXTRA = '#F472B6'

export function CompareModels() {
  const data = useJSON<CompareData>(D + 'compare.json')
  const [win, setWin] = useState('callus1_dense1')        // PolyT and DAPI look clearly different here
  const [left, setLeft] = useState('stock')
  const [right, setRight] = useState('adit_v3')
  const [stain, setStain] = useState<'polyt' | 'dapi'>('polyt')
  const [flip, setFlip] = useState(0)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === 'Space' && !(e.target as HTMLElement).closest('input, button')) { e.preventDefault(); setFlip((f) => f + 1) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  if (data instanceof Error) return <div className="canvas"><p className="muted">Couldn't load the model comparison ({data.message}). Run web/scripts/import_overlays.py, then reload.</p></div>
  if (!data) return <div className="canvas"><p className="muted">Loading the model comparison…</p></div>

  const w = data.windows.find((x) => x.id === win) ?? data.windows[0]
  const isTest = w.split === 'test'
  const whole = (isTest ? data.whole_test : data.whole) ?? {}
  const wholeLabel = isTest ? `Whole callus ${[...new Set(data.windows.filter((x) => x.split === 'test').map((x) => x.sample))].join(', ')}` : 'Whole callus 1 + 2'
  const pickWin = (x: Win) => {         // TEST has fewer models: fall back to stock vs Wallflower when a side has none
    setWin(x.id)
    if (!(left in x.cards)) setLeft('stock')
    if (!(right in x.cards)) setRight('adit_v3')
  }
  const groups = [
    { key: 'val', title: 'Held out (VAL)', note: 'Used to pick models; never trained on.' },
    { key: 'test', title: 'Final test', note: 'Opened once, after every choice was frozen.' },
    { key: 'leaf', title: 'Unseen tissue: leaf', note: 'No model trained on leaf. Stock vs Wallflower only, classified on this laptop.' },
  ].map((g) => ({ ...g, wins: data.windows.filter((x) => (x.split ?? 'val') === g.key) })).filter((g) => g.wins.length)
  const order = [...data.featured, ...Object.keys(data.names).filter((c) => !data.featured.includes(c))].filter((c) => c in w.cards)
  const name = (c: string) => data.names[c]?.label ?? c
  const bg = <Stain src={`${D}${w.id}/${stain}.jpg`} color={stain === 'polyt' ? 'gray' : 'dapi'} />
  const barUm = 50

  return (
    <div className="canvas">
      <div className="imgframe">
        <ReactCompareSlider key={`${flip}-${w.id}`} defaultPosition={flip % 2 ? 85 : 50} style={{ position: 'absolute', inset: 0 }}
          itemOne={<div style={{ position: 'absolute', inset: 0 }}>{bg}<img className="layer" src={`${D}${w.id}/${left}.png`} alt={`${name(left)} outlines, coloured by result`} /></div>}
          itemTwo={<div style={{ position: 'absolute', inset: 0 }}>{bg}<img className="layer" src={`${D}${w.id}/${right}.png`} alt={`${name(right)} outlines, coloured by result`} /></div>} />
        <span className="tag" style={{ left: 12 }}>{name(left)}</span>
        <span className="tag" style={{ right: 12 }}>{name(right)}</span>
        <div className="scalebar"><i style={{ width: `${(barUm / w.width_um) * 100}%`, minWidth: 30 }} />{barUm} µm</div>
      </div>

      <Glass className="panel panel--left">
        <h2>Same image, two models</h2>
        <p className="lede">Real tissue that no model trained on. Drag the line, or press Space.</p>
        {groups.map((g) => <div key={g.key}>
          <h3 title={g.note}>{g.title}</h3>
          {[...new Set(g.wins.map((x) => x.sample))].map((n) => (
            <div key={n} className="winrow">
              <span>{organOf(g.wins.find((x) => x.sample === n)!)} {n}</span>
              <div className="chips">
                {g.wins.filter((x) => x.sample === n).map((x) => (
                  <button key={x.id} type="button" className="chip" aria-pressed={x.id === w.id} onClick={() => pickWin(x)}
                    title={`${KIND[x.kind] ?? x.kind}: ${x.expert_cells} cells outlined by an expert`}>
                    {SHORT[x.kind] ?? x.kind} <span className="muted num">{x.expert_cells}</span>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>)}
        <p className="src" style={{ marginTop: 4 }}>Number = cells the expert outlined.</p>
        <h3>Stain</h3>
        <div className="chips">
          <button type="button" className="chip" aria-pressed={stain === 'polyt'} onClick={() => setStain('polyt')}>PolyT (grey)</button>
          <button type="button" className="chip" aria-pressed={stain === 'dapi'} onClick={() => setStain('dapi')}>DAPI</button>
        </div>
      </Glass>

      <Glass className="panel panel--right" aria-live="polite">
        <p className="src" style={{ marginTop: 0, marginBottom: 6 }}>{organOf(w)} {w.sample} · {w.width_um} µm window · {w.split === 'leaf' ? 'leaf: no model trained on it' : isTest ? 'final test, opened once' : 'held out (VAL)'}</p>
        {([[left, setLeft], [right, setRight]] as const).map(([c, set], i) => (
          <Side key={i} label={i ? 'Right' : 'Left'} n={w.cards[c]} total={w.expert_cells} whole={whole[c]} wholeLabel={wholeLabel}
            picker={<ModelPick order={order} name={name} value={c} set={set} label={`${i ? 'Right' : 'Left'} side model`} />} />
        ))}
        <h3>Colours mean</h3>
        <div className="chips">
          {OUTCOMES.map((o) => <span key={o.key} className="chip" aria-pressed="true"><i style={{ background: o.color }} />{o.label}</span>)}
          <span className="chip" aria-pressed="true"><i style={{ background: EXTRA }} />Extra cell</span>
        </div>
        <p className="src">Tight = the outline overlaps the expert's by 75 % or more; loose = 50–75 %. Images at one third of full resolution · {w.classified ? `classified on the ${w.classified}, with the class rules of` : ''} Hazel {data.job.replace('hazel/', '').replace('.py', '')}, {data.made}</p>
      </Glass>
    </div>
  )
}

function ModelPick({ order, name, value, set, label }: { order: string[]; name: (c: string) => string; value: string; set: (c: string) => void; label: string }) {
  return (
    <select className="field" style={{ flex: 'none', width: '100%', height: 32, cursor: 'pointer' }} aria-label={label} value={value} onChange={(e) => set(e.target.value)}>
      {order.map((c) => <option key={c} value={c}>{name(c)}</option>)}
    </select>
  )
}

function Side({ label, picker, n, total, whole, wholeLabel }: { label: string; picker: ReactNode; n?: Counts; total: number; whole?: Whole; wholeLabel: string }) {
  if (!n) return <div style={{ marginBottom: 14 }}><h3 style={{ marginTop: 6 }}>{label}</h3>{picker}<p className="muted">This model wasn't run on this image.</p></div>
  const t = n.true
  const parts = [t.good, t.loose, t.merged + t.split, t.missed]
  const sum = parts.reduce((a, b) => a + b, 0) || 1
  const extra = (n.pred.extra_bg ?? 0) + (n.pred.extra_tissue ?? 0)
  return (
    <div style={{ marginBottom: 14 }}>
      <h3 style={{ marginTop: 6 }}>{label}</h3>
      {picker}
      <div className="stat">
        <div><div className="stat__n num">{t.good + t.loose}<span className="muted" style={{ fontSize: '0.5em' }}> / {total}</span></div><div className="stat__l">cells found</div></div>
        <div><div className="stat__n num" style={{ fontSize: 28 }}>{t.good}</div><div className="stat__l">tight</div></div>
        <div><div className="stat__n num" style={{ fontSize: 28 }}>{extra}</div><div className="stat__l">extra</div></div>
      </div>
      <div style={{ display: 'flex', gap: 2, height: 10, borderRadius: 4, overflow: 'hidden', margin: '6px 0 4px' }} role="img"
        aria-label={OUTCOMES.map((o, i) => `${o.label} ${parts[i]}`).join(', ')}>
        {OUTCOMES.map((o, i) => parts[i] > 0 && <i key={o.key} title={`${o.label}: ${parts[i]}`} style={{ flex: parts[i] / sum, background: o.color }} />)}
      </div>
      {whole && <p className="muted" style={{ fontSize: 13, margin: 0 }}>{wholeLabel}: <b style={{ color: 'var(--text)' }}>{Math.round(whole.ap50_strict * 100)}</b> of 100 cells drawn correctly · <b style={{ color: 'var(--text)' }}>{pct(whole.rna_same_cell)}</b> of RNA in the same cell as the expert</p>}
    </div>
  )
}
