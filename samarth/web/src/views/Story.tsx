import type { ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ViewId } from '../App'
import { ap, pct } from '../lib/data'
import R from '../data/results.json'
import { Stain } from '../lib/Stain'
import { axis, Cliff, tip } from './Results'

// The talk, one beat per slide (15). Each number appears on one slide only. Printed to PDF via ?deck (presentation/make_pdf.sh).
type Beat = { short: string; title: string; say: string; visual: (jump: (v: ViewId, s?: number) => void) => ReactNode }
type Row = { label: string; ap: number; who: string; lo?: number }

const C = { stock: 'var(--stock)', ours: 'var(--ours)', real: 'var(--muted)' } as Record<string, string>
const H = R.test_head
const TEAM_MODELS = R.test.models.filter((m) => m.who !== 'stock').length
const box = (h = '58vh') => ({ width: 'min(100%, 680px)', height: `min(${h}, 520px)` })
const times = (a: number, b: number) => `${(b / a).toFixed(1)}×`

/** Horizontal bars of AP; a row with `lo` is a range and is labelled "lo–ap". */
function Bars({ rows, max = 0.5, h }: { rows: Row[]; max?: number; h?: string }) {
  return (
    <div style={box(h)}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 0, right: 70, top: 4, bottom: 4 }} barCategoryGap={8}>
          <CartesianGrid horizontal={false} stroke="var(--line)" />
          <XAxis type="number" domain={[0, max]} ticks={Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => i / 10)} {...axis} tickFormatter={(v) => v.toFixed(1)} />
          <YAxis type="category" dataKey="label" width={250} {...axis} tick={{ fill: 'var(--text)', fontSize: 14 }} />
          <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [p.payload.lo ? `${ap(p.payload.lo)}–${ap(v)}` : ap(v), 'AP@0.5']} />
          <Bar dataKey="ap" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {rows.map((d) => <Cell key={d.label} fill={C[d.who]} />)}
            <LabelList dataKey="ap" position="right" content={(p: any) => {
              const d = rows[p.index]
              return <text x={p.x + p.width + 8} y={p.y + p.height / 2 + 5} fill="var(--text)" fontSize={14} fontWeight={600}>{d.lo ? `${ap(d.lo)}–${ap(d.ap)}` : ap(d.ap)}</text>
            }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

/** Grouped stock-vs-ours bars (vertical columns) with value labels. */
function PairBars({ rows, max = 0.5, fmt = ap, h = '50vh', names = ['Stock', 'Wallflower'] }:
  { rows: { label: string; stock: number; ours: number }[]; max?: number; fmt?: (v: number) => string; h?: string; names?: [string, string] }) {
  return (
    <div style={box(h)}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ left: -10, right: 8, top: 24, bottom: 0 }} barGap={6}>
          <CartesianGrid vertical={false} stroke="var(--line)" />
          <XAxis dataKey="label" {...axis} tick={{ fill: 'var(--text)', fontSize: 14 }} interval={0} />
          <YAxis domain={[0, max]} ticks={Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => i / 10)} {...axis} tickFormatter={(v) => v.toFixed(1)} />
          <Tooltip {...tip} formatter={(v: any, n: any) => [fmt(v), n === 'stock' ? names[0] : names[1]]} />
          <Legend formatter={(n) => (n === 'stock' ? names[0] : names[1])} wrapperStyle={{ fontSize: 14 }} />
          <Bar dataKey="stock" fill="var(--stock)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="stock" position="top" formatter={(v: any) => fmt(v)} style={{ fill: 'var(--muted)', fontSize: 13 }} />
          </Bar>
          <Bar dataKey="ours" fill="var(--ours)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
            <LabelList dataKey="ours" position="top" formatter={(v: any) => fmt(v)} style={{ fill: 'var(--text)', fontSize: 13, fontWeight: 600 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function Key({ items }: { items: [string, string][] }) {
  return (
    <div style={{ display: 'flex', gap: 16, fontSize: 14, justifyContent: 'center', flexWrap: 'wrap' }} className="muted">
      {items.map(([c, l]) => <span key={l} style={{ display: 'flex', alignItems: 'center', gap: 6 }}><i style={{ width: 10, height: 10, borderRadius: 3, background: c, display: 'inline-block' }} />{l}</span>)}
    </div>
  )
}

const Stat = ({ n, l, color, size }: { n: string; l: string; color?: string; size?: number }) => (
  <div><div className="stat__n num" style={{ color, fontSize: size }}>{n}</div><div className="stat__l">{l}</div></div>
)

const col = (gap = 14) => ({ display: 'grid', gap, justifyItems: 'center', width: '100%' }) as const
const Src = ({ children }: { children: ReactNode }) => <p className="src" style={{ textAlign: 'center', maxWidth: 680 }}>{children}</p>

/** One labelled stock-vs-ours pair in the "by the numbers" grid. */
function Pair({ g }: { g: (typeof H.grid)[number] }) {
  const f = (v: number) => (g.fmt === '%' ? pct(v) : g.fmt === 'f3' ? ap(v) : v.toFixed(2))
  return (
    <div style={{ padding: '12px 16px', borderRadius: 14, background: 'var(--raised)', boxShadow: '0 0 0 1px var(--line)' }}>
      <div className="muted" style={{ fontSize: 13 }}>{g.label}</div>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 10, marginTop: 4 }}>
        <span className="num" style={{ fontSize: 30, fontWeight: 650, color: 'var(--ours)' }}>{f(g.ours)}</span>
        <span className="num muted" style={{ fontSize: 16 }}>vs <span style={{ color: 'var(--stock)' }}>{f(g.stock)}</span></span>
        <span className="num" style={{ marginLeft: 'auto', fontSize: 16, fontWeight: 650 }}>{times(g.stock, g.ours)}</span>
      </div>
    </div>
  )
}

export const BEATS: Beat[] = [
  {
    short: 'Stock',
    title: 'Stock Cellpose misses most plant cells.',
    say: 'Plant spatial transcriptomics needs every cell outlined. Out of the box, Cellpose finds only 9–33 % of the cells on every PolyT or DAPI image we tried. PolyT marks the cytoplasm, not the walls, and cell sizes span about 100×. Only a cell-wall stain works (nodule): the problem is the stain, not the plant.',
    visual: () => (
      <div style={col(10)}>
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 0.8fr) minmax(0, 1fr)', gap: 18, alignItems: 'center', width: 'min(100%, 720px)' }}>
          <div style={{ position: 'relative', width: '100%', aspectRatio: '1', borderRadius: 14, overflow: 'hidden', background: '#000' }}>
            <Stain src="/data/segment/polyt.png" color="polyt" />
            <img className="layer" src="/data/segment/outlines_stock.png" alt="Stock Cellpose outlines on callus PolyT" />
          </div>
          <div style={{ display: 'grid', gap: 8 }}>
            <p className="muted" style={{ fontSize: 14, margin: 0 }}>On callus PolyT, stock Cellpose finds</p>
            <div style={{ display: 'flex', gap: 22 }}>
              <Stat n={pct(R.stock_fail.rows[0].s)} l="of small cells" color="var(--stock)" />
              <Stat n={pct(R.stock_fail.rows[0].m)} l="of medium" color="var(--stock)" />
              <Stat n={pct(R.stock_fail.rows[0].l)} l="of large" color="var(--stock)" />
            </div>
          </div>
        </div>
        <div style={{ width: 'min(100%, 720px)', height: 'min(30vh, 260px)' }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={R.stock_recall.rows} layout="vertical" margin={{ left: 0, right: 50, top: 0, bottom: 0 }} barCategoryGap={5}>
              <XAxis type="number" domain={[0, 1]} hide />
              <YAxis type="category" dataKey="label" width={230} {...axis} tick={{ fill: 'var(--text)', fontSize: 13 }} />
              <Tooltip {...tip} formatter={(v: any) => [pct(v), 'cells found']} />
              <Bar dataKey="r" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                {R.stock_recall.rows.map((d) => <Cell key={d.label} fill={'wall' in d ? 'var(--muted)' : 'var(--stock)'} />)}
                <LabelList dataKey="r" position="right" formatter={(v: any) => pct(v)} style={{ fill: 'var(--text)', fontSize: 13, fontWeight: 600 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <Src>Share of expert cells stock Cellpose finds, by organ and stain · {R.stock_recall.src} · by size: {R.stock_fail.src}</Src>
      </div>
    ),
  },
  {
    short: 'Images',
    title: 'Cut a 3D tissue. Get training images nobody had to draw.',
    say: 'Labelled 3D meshes, cut at random positions and angles, give exact cell outlines for free. We paint PolyT and DAPI onto them: 500 image pairs in 40 seconds. The data split was fixed on day 1: train on callus 9, 3, 4; choose on 1, 2; test on 5, 7, 8, 11, once.',
    visual: (jump) => (
      <div style={col()}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, width: 'min(100%, 70vh)' }}>
          <img src="/data/sweep/mask_15.png" alt="Outlines from a cut through the 3D callus" style={{ width: '100%', aspectRatio: '1', objectFit: 'cover', borderRadius: 12 }} />
          <div style={{ position: 'relative', aspectRatio: '1', borderRadius: 12, overflow: 'hidden', background: '#000' }}>
            <Stain src="/data/sweep/polyt_15.jpg" color="polyt" alt="Painted PolyT image" />
          </div>
        </div>
        <p className="muted" style={{ fontSize: 15 }}>3D mesh → virtual section → exact cell masks → painted PolyT + DAPI → train Cellpose → score on real callus</p>
        <button type="button" className="btn" onClick={() => jump('make', 0)}>Open the 3D cut</button>
      </div>
    ),
  },
  {
    short: 'First tries',
    title: 'A few real labels set a high bar.',
    say: '87 hand-outlined crops took Cellpose to 0.385, 2.6× stock. Synthetic images alone taught a lot (0.236), but mixing them into real training never beat real alone. A naive renderer even beat our first realistic-looking one. (DAPI’s extra +0.018 is within seed noise.)',
    visual: () => (
      <div style={col()}>
        <Bars rows={R.chrono.rows} />
        <Key items={[['var(--stock)', 'Stock'], ['var(--muted)', 'Real labels only'], ['var(--ours)', 'Uses synthetic images']]} />
        <Src>Held-out callus 1 + 2 · {R.chrono.src}</Src>
      </div>
    ),
  },
  {
    short: 'Realism',
    title: 'We made the images measurably realistic.',
    say: `We rendered thousands of settings and kept only those whose statistics fall inside real ranges (${R.probe.kept}). The test: stock Cellpose now finds our images as hard as real ones. Realism alone still didn't make better training data (${ap(R.probe.alone.calibrated)} vs ${ap(R.probe.alone.uncalibrated)}).`,
    visual: () => (
      <div style={col()}>
        <p className="muted" style={{ fontSize: 15 }}>How well stock Cellpose does on each image set: closer to real = more realistic</p>
        <Bars rows={R.probe.rows} max={0.8} />
        <Src>{R.probe.src}</Src>
      </div>
    ),
  },
  {
    short: 'GAN',
    title: 'A GAN learns what our renderer misses.',
    say: `We render a real training mask, pair it with the real image of that mask, and a pix2pix GAN learns only the texture and noise. Cells stay where the mask puts them. Training on these instead of the plain renders: ${ap(R.refiner.before)} → ${ap(R.refiner.after)}, with zero real labels. The pairs shown were held out of the GAN's training (training samples, not test).`,
    visual: () => (
      <div style={col(8)}>
        <img src="/data/story/refiner_heldout.png" alt="Rows: procedural render, GAN-refined, real PolyT of the same mask, refined with the mask outline" style={{ width: 'min(100%, 68vh)', borderRadius: 12, background: '#fff' }} />
        <Src>{R.refiner.src}</Src>
      </div>
    ),
  },
  {
    short: 'Pretrain',
    title: 'Pretrain on synthetic, fine-tune on real.',
    say: `Same 87 real crops, same seed: pretraining on synthetic images first took the score from ${ap(R.breakthrough.rows[0].ap)} to ${ap(R.breakthrough.rows[3].ap)}, the first time synthetic beat real alone. Training longer doesn't explain it (${ap(R.breakthrough.rows[1].ap)}). Over 5 seeds the gain averages +${ap(R.breakthrough.seed_mean)}, positive in 4 of 5.`,
    visual: () => (
      <div style={col()}>
        <Bars rows={R.breakthrough.rows} />
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
          <span className="muted" style={{ fontSize: 15 }}>gain per seed:</span>
          {R.breakthrough.seeds.map((d, i) => <span key={i} className="num" style={{ fontSize: 15, padding: '2px 8px', borderRadius: 8, background: 'var(--raised)', color: d > 0 ? 'var(--ours)' : 'var(--muted)' }}>{d > 0 ? '+' : '−'}{ap(Math.abs(d))}</span>)}
        </div>
        <Src>Held-out callus 1 + 2 · {R.breakthrough.src}</Src>
      </div>
    ),
  },
  {
    short: 'Annotate less',
    title: 'Outline 11 % of cells, get 100 % of the score.',
    say: `Hand-outlining is the slow part, so we asked how little is enough. 11 % of cells outlined scored the same as all of them: 9× less work. When labels are scarce, synthetic pretraining pays: +${ap(R.picks.gain_mean)} at 3 %, in ${R.picks.positive} picks, and Pratham replicated it. With every label outlined, the gain on the sealed test was only +${ap(R.breakthrough.test.paired)}.`,
    visual: () => (
      <div style={col()}>
        <div className="bignum num" style={{ fontSize: 'clamp(44px,4.6vw,88px)' }}>11 % = 100 %</div>
        <div style={box('42vh')}><Cliff /></div>
        <Key items={[['var(--stock)', 'Real outlines only'], ['var(--ours)', 'Synthetic pretraining, then real']]} />
        <Src>Held-out callus 1 + 2 · {R.cliff.map((c) => c.src).join(', ')}</Src>
      </div>
    ),
  },
  {
    short: 'Zero labels',
    title: 'Better than stock before anyone outlines a callus cell.',
    say: `With no callus outlines at all: Cellpose labelling its own images and retraining twice reaches ${ap(R.zero.rows[1].ap)}. Warming up on synthetic images plus other organs' labelled cells reaches ${ap(R.zero.rows[2].ap)}, about 2× stock.`,
    visual: () => (
      <div style={col()}>
        <Bars rows={R.zero.rows} max={0.4} h="40vh" />
        <Src>Held-out callus 1 + 2 · {R.zero.src}</Src>
      </div>
    ),
  },
  {
    short: 'Sealed test',
    title: '2.7× stock on 4 samples nobody had seen.',
    say: `Our final model, Wallflower: Cellpose-DINO, pretrained on the GAN-refined images, then fine-tuned on real crops. We wrote down the pick and a prediction (${R.test.predicted.join('–')}) before opening the test. It scored ${ap(R.test.models[0].test)}. All ${TEAM_MODELS} of the team's frozen models beat stock.`,
    visual: (jump) => (
      <div style={col(10)}>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 28 }}>
          <div><div className="bignum num" style={{ color: 'var(--stock)', fontSize: 'clamp(40px,4.5vw,88px)' }}>{ap(R.test.models[R.test.models.length - 1].test)}</div><p className="muted">Stock</p></div>
          <div><div className="bignum num" style={{ color: 'var(--ours)', fontSize: 'clamp(40px,4.5vw,88px)' }}>{ap(R.test.models[0].test)}</div><p className="muted">Wallflower</p></div>
        </div>
        <div style={box('44vh')}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={R.test.models} layout="vertical" margin={{ left: 0, right: 50, top: 0, bottom: 0 }} barCategoryGap={4}>
              <XAxis type="number" domain={[0, 0.5]} ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
              <YAxis type="category" dataKey="label" width={260} {...axis} tick={{ fill: 'var(--text)', fontSize: 13 }} />
              <ReferenceArea x1={R.test.predicted[0]} x2={R.test.predicted[1]} fill="var(--ours)" fillOpacity={0.15} />
              <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [`${ap(v)} (VAL ${ap(p.payload.val)})`, `TEST · ${p.payload.who}`]} />
              <Bar dataKey="test" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                {R.test.models.map((d) => <Cell key={d.label} fill={d.who === 'stock' ? 'var(--stock)' : 'var(--ours)'} fillOpacity={'head' in d || d.who === 'stock' ? 1 : 0.5} />)}
                <LabelList dataKey="test" position="right" formatter={(v: any) => ap(v)} style={{ fill: 'var(--text)', fontSize: 13 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <Src>Strict AP@0.5, callus 5, 7, 8, 11, scored once · shaded band: our prediction · {R.test.src}</Src>
        <button type="button" className="btn btn--ghost" onClick={() => jump('compare')}>See the test pictures in Compare</button>
      </div>
    ),
  },
  {
    short: 'By the numbers',
    title: 'Wallflower by the numbers.',
    say: `${H.giant_share}, and our model finds nearly 3× as many of those giant cells. 3 in 5 RNA molecules now land in the right cell, so a biologist's gene counts per cell come out right. Even on the hardest sample it is 4× stock.`,
    visual: () => (
      <div style={col(10)}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, width: 'min(100%, 720px)' }}>
          {H.grid.map((g) => <Pair key={g.label} g={g} />)}
        </div>
        <Src>Wallflower vs stock Cellpose, sealed test callus 5, 7, 8, 11 · F1 difference CI {R.test.ci_vs_stock.map((v) => `+${v.toFixed(3)}`).join(' to ')} · {H.src}</Src>
      </div>
    ),
  },
  {
    short: 'Unseen',
    title: 'It holds up on tissue and zoom it never saw.',
    say: `We never trained on leaf, or on images zoomed in or out. Wallflower still beats stock on all three: unseen leaf ${ap(R.robust.leaf[1])} vs ${ap(R.robust.leaf[0])}, and about 3× stock at both zooms.`,
    visual: () => (
      <div style={col()}>
        <PairBars rows={[
          { label: 'Unseen leaf tissue', stock: R.robust.leaf[0], ours: R.robust.leaf[1] },
          { label: 'Zoomed out ×0.67', stock: R.robust.zoom_small[0], ours: R.robust.zoom_small[1] },
          { label: 'Zoomed in ×1.5', stock: R.robust.zoom_big[0], ours: R.robust.zoom_big[1] },
        ]} />
        <Src>Strict AP@0.5, held-out leaf and callus 1 + 2 rescaled · {R.robust.src}</Src>
      </div>
    ),
  },
  {
    short: 'Other organs',
    title: 'The same recipe lifts other organs too.',
    say: `We ran the same pipeline on the organizers' other organs. Inflorescence meristem: ${ap(R.organs.rows[0].stock)} → ${ap(R.organs.rows[0].ours)}, ${times(R.organs.rows[0].stock, R.organs.rows[0].ours)} stock. Callus DAPI and leaf PolyT more than double. On nodule, with a cell-wall stain, stock already scores ${ap(R.organs.nodule.stock)} and fine-tuning lowered it (${R.organs.nodule.tuned}), so stock stays.`,
    visual: () => (
      <div style={col()}>
        <PairBars max={0.6} h="48vh" names={['Stock', 'Ours, best per organ']}
          rows={R.organs.rows.map((r) => ({ label: r.label.replace('Inflorescence meristem', 'Meristem'), stock: r.stock, ours: r.ours }))} />
        <Src>Strict AP@0.5 on each organ's held-out images ({R.organs.rows.map((r) => `${r.label.split(',')[0].replace('Inflorescence meristem', 'meristem').toLowerCase()} ${r.label.split(', ')[1]}: ${r.n}, ${r.how}`).join('; ')}) · {R.organs.src}</Src>
      </div>
    ),
  },
  {
    short: 'Limits',
    title: 'What didn’t work, and what we can’t claim.',
    say: 'We report our failures with the same ruler as our wins. The weak spot is small cells, and our synthetic images can still be told apart from real ones.',
    visual: () => (
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24, width: 'min(100%, 760px)' }}>
        <div>
          <h3 style={{ fontSize: 18, marginBottom: 8 }}>Didn’t help</h3>
          <ul className="muted" style={{ fontSize: 15, lineHeight: 1.45, display: 'grid', gap: 8, margin: 0, paddingLeft: 18 }}>
            {R.slide_didnt.map((d) => <li key={d.text}>{d.text}</li>)}
          </ul>
        </div>
        <div>
          <h3 style={{ fontSize: 18, marginBottom: 8 }}>Limits</h3>
          <ul className="muted" style={{ fontSize: 15, lineHeight: 1.45, display: 'grid', gap: 8, margin: 0, paddingLeft: 18 }}>
            {R.slide_limits.map((l) => <li key={l}>{l}</li>)}
          </ul>
        </div>
      </div>
    ),
  },
  {
    short: 'Next, team',
    title: 'Next: put the biologist in the loop.',
    say: 'Start from the synthetic-pretrained model. Label 3 %, let the model draft the next 7 %, and the biologist corrects instead of drawing. Our data says about 10 % of the effort gives full-annotation quality. A proposal, not yet run.',
    visual: () => (
      <div style={col(16)}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, width: 'min(100%, 640px)' }}>
          {R.team.map(([who, what]) => (
            <div key={who} style={{ padding: '14px 18px', borderRadius: 14, background: 'var(--raised)', boxShadow: '0 0 0 1px var(--line)' }}>
              <div style={{ fontSize: 18, fontWeight: 650 }}>{who}</div>
              <div className="muted" style={{ fontSize: 14, marginTop: 2 }}>{what}</div>
            </div>
          ))}
        </div>
        <p className="muted" style={{ fontSize: 15, textAlign: 'center', maxWidth: 640 }}>Reproducible: one repo, a model card and <code>predict.py</code> per model, fixed seeds, one shared scorer, and this site.</p>
      </div>
    ),
  },
  {
    short: 'Bonus',
    title: 'Bonus: re-stacking serial sections.',
    say: `${R.bonus.sections[0]} + ${R.bonus.sections[1]} cut slices put back into two 3D stacks, with no manual work. Against landmarks a teammate clicked blind, the error drops from ${R.bonus.landmarks[0].raw} to ${R.bonus.landmarks[0].ours} µm: about ${R.bonus.landmarks[0].cells} cells, 8× tighter. We also found a defective slice in the organizers' data.`,
    visual: () => <BonusChart />,
  },
]

/** Landmark error by method, plus the robustness numbers (Harsha's bonus track). Shared with Results. */
export function BonusChart({ big = true }: { big?: boolean }) {
  const B = R.bonus
  return (
    <div style={col(big ? 14 : 6)}>
      <div style={big ? box('46vh') : { width: '100%', height: 130 }}>
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={B.landmarks} layout="vertical" margin={{ left: 0, right: 40, top: 0, bottom: 0 }} barGap={1} barCategoryGap={big ? 10 : 4}>
            <CartesianGrid horizontal={false} stroke="var(--line)" />
            <XAxis type="number" {...axis} unit=" µm" hide={!big} />
            <YAxis type="category" dataKey="label" width={big ? 120 : 92} {...axis} tick={{ fill: 'var(--text)', fontSize: big ? 14 : 11 }} />
            <Tooltip {...tip} formatter={(v: any, n: any) => [`${v} µm`, n]} />
            {big && <Legend wrapperStyle={{ fontSize: 14 }} />}
            <Bar dataKey="raw" name="As delivered" fill="var(--muted)" fillOpacity={0.5} radius={[0, 3, 3, 0]} isAnimationActive={false} />
            <Bar dataKey="centred" name="Centred" fill="var(--stock)" fillOpacity={0.7} radius={[0, 3, 3, 0]} isAnimationActive={false} />
            <Bar dataKey="ours" name="Aligned (ours)" fill="var(--ours)" radius={[0, 3, 3, 0]} isAnimationActive={false}>
              <LabelList dataKey="ours" position="right" formatter={(v: any) => `${v} µm`} style={{ fill: 'var(--text)', fontSize: big ? 14 : 11, fontWeight: 600 }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div style={{ display: 'flex', gap: big ? 32 : 18, justifyContent: 'center' }}>
        <Stat n={`${B.scramble[0]}/${B.scramble[1]}`} l={big ? 'scrambled pairs recovered' : 'scrambles fixed'} color="var(--ours)" size={big ? undefined : 24} />
        <Stat n={`${B.flips[0]}/${B.flips[1]}`} l="flips caught" size={big ? undefined : 24} />
        <Stat n="1" l="data defect" size={big ? undefined : 24} />
      </div>
      {big && <Src>Median landmark error · click noise {B.click_noise} · {B.src}</Src>}
    </div>
  )
}

export function Story({ step, jump }: { step: number; jump: (v: ViewId, s?: number) => void }) {
  const b = BEATS[step] ?? BEATS[0]
  return (
    <div className="canvas" style={{ background: 'radial-gradient(ellipse at 70% 40%, var(--raised), var(--base) 65%)' }}>
      <section className="beat" aria-roledescription="slide" aria-label={`${step + 1} of ${BEATS.length}: ${b.short}`} key={step}>
        <div>
          <span className="kicker kicker--mint" style={{ marginBottom: 18 }}>{String(step + 1).padStart(2, '0')} / {String(BEATS.length).padStart(2, '0')} · {b.short}</span>
          <h1>{b.title}</h1>
          <p className="say">{b.say}</p>
        </div>
        <div className="visual">{b.visual(jump)}</div>
      </section>
    </div>
  )
}
