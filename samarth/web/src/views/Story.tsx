import type { ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { ViewId } from '../App'
import { ap, pct } from '../lib/data'
import R from '../data/results.json'
import { Stain } from '../lib/Stain'
import { axis, Cliff, tip } from './Results'

// Mirrors the slide deck (presentation SLIDE_POINTS, 11 slides incl. 4b): same order, same numbers.
type Beat = { short: string; title: string; say: string; visual: (jump: (v: ViewId, s?: number) => void) => ReactNode }
type Row = { label: string; ap: number; who: string; lo?: number }

const C = { stock: 'var(--stock)', ours: 'var(--ours)', real: 'var(--muted)' } as Record<string, string>
const H = R.test_head
const box = (h = '58vh') => ({ width: 'min(100%, 640px)', height: `min(${h}, 460px)` })

/** Horizontal bars of AP; a row with `lo` is a range and is labelled "lo–ap". */
function Bars({ rows, max = 0.5 }: { rows: Row[]; max?: number }) {
  return (
    <div style={box()}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ left: 0, right: 70, top: 4, bottom: 4 }} barCategoryGap={8}>
          <CartesianGrid horizontal={false} stroke="var(--line)" />
          <XAxis type="number" domain={[0, max]} ticks={Array.from({ length: Math.round(max * 10) + 1 }, (_, i) => i / 10)} {...axis} tickFormatter={(v) => v.toFixed(1)} />
          <YAxis type="category" dataKey="label" width={240} {...axis} tick={{ fill: 'var(--text)', fontSize: 13 }} />
          <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [p.payload.lo ? `${ap(p.payload.lo)}–${ap(v)}` : ap(v), 'AP@0.5']} />
          <Bar dataKey="ap" radius={[0, 4, 4, 0]} isAnimationActive={false}>
            {rows.map((d) => <Cell key={d.label} fill={C[d.who]} />)}
            <LabelList dataKey="ap" position="right" content={(p: any) => {
              const d = rows[p.index]
              return <text x={p.x + p.width + 8} y={p.y + p.height / 2 + 5} fill="var(--text)" fontSize={13} fontWeight={600}>{d.lo ? `${ap(d.lo)}–${ap(d.ap)}` : ap(d.ap)}</text>
            }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function Key({ items }: { items: [string, string][] }) {
  return (
    <div style={{ display: 'flex', gap: 16, fontSize: 13, justifyContent: 'center' }} className="muted">
      {items.map(([c, l]) => <span key={l} style={{ display: 'flex', alignItems: 'center', gap: 6 }}><i style={{ width: 10, height: 10, borderRadius: 3, background: c, display: 'inline-block' }} />{l}</span>)}
    </div>
  )
}

const Stat = ({ n, l, color, size }: { n: string; l: string; color?: string; size?: number }) => (
  <div><div className="stat__n num" style={{ color, fontSize: size }}>{n}</div><div className="stat__l">{l}</div></div>
)

const col = (gap = 14) => ({ display: 'grid', gap, justifyItems: 'center', width: '100%' }) as const

export const BEATS: Beat[] = [
  {
    short: 'Stock',
    title: 'Stock Cellpose fails on plant callus.',
    say: 'PolyT stains the cytoplasm, not the walls, and big vacuoles make one cell look like a ring. Cell sizes span about 100×, so no single zoom works. Outlining by hand is the bottleneck, so we generate labelled training images instead.',
    visual: () => (
      <div style={col()}>
        <div style={{ position: 'relative', width: 'min(100%, 40vh)', aspectRatio: '1', borderRadius: 16, overflow: 'hidden', background: '#000' }}>
          <Stain src="/data/segment/polyt.png" color="polyt" />
          <img className="layer" src="/data/segment/outlines_stock.png" alt="Stock Cellpose outlines" />
        </div>
        <table className="num" style={{ fontSize: 14, borderSpacing: '14px 4px' }}>
          <thead className="muted"><tr><td>stock run (held-out callus)</td><td>score</td><td>cells found S / M / L</td></tr></thead>
          <tbody>{R.stock_fail.rows.map((r) => (
            <tr key={r.label}><td>{r.label}</td><td style={{ color: 'var(--stock)', fontWeight: 650 }}>{ap(r.ap)}</td><td className="muted">{pct(r.s)} / {pct(r.m)} / {pct(r.l)}</td></tr>
          ))}</tbody>
        </table>
      </div>
    ),
  },
  {
    short: 'Images',
    title: 'Cut a 3D tissue. Get training images nobody had to draw.',
    say: 'Labelled 3D meshes, cut at random positions and angles, give exact cell outlines. We paint PolyT and DAPI onto them: thousands of pairs, 500 in 40 seconds. Split fixed on day 1: train on callus 9, 3, 4; choose on 1, 2; test on 5, 7, 8, 11 once.',
    visual: (jump) => (
      <div style={col()}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, width: 'min(100%, 70vh)' }}>
          <img src="/data/sweep/mask_15.png" alt="Outlines from a cut through the 3D callus" style={{ width: '100%', aspectRatio: '1', objectFit: 'cover', borderRadius: 12 }} />
          <div style={{ position: 'relative', aspectRatio: '1', borderRadius: 12, overflow: 'hidden', background: '#000' }}>
            <Stain src="/data/sweep/polyt_15.jpg" color="polyt" alt="Painted PolyT image" />
          </div>
        </div>
        <p className="muted" style={{ fontSize: 14 }}>3D mesh → virtual section → cell masks → painted PolyT + DAPI → Cellpose → scored on real callus</p>
        <button type="button" className="btn" onClick={() => jump('make', 0)}>Open the 3D cut</button>
      </div>
    ),
  },
  {
    short: 'First tries',
    title: 'A few real labels set a high bar.',
    say: '87 real crops gave 0.385, 2.6× stock. Synthetic images alone taught a lot (0.236), but mixing them into real training never beat real alone. A naive renderer even beat our first realistic-looking one.',
    visual: () => (
      <div style={col()}>
        <Bars rows={R.chrono.rows} />
        <Key items={[['var(--stock)', 'Stock'], ['var(--muted)', 'Real labels only'], ['var(--ours)', 'Uses synthetic images']]} />
        <p className="src">{R.chrono.src}</p>
      </div>
    ),
  },
  {
    short: 'Realism',
    title: 'Making the images measurably realistic.',
    say: `We kept only renders whose statistics fall inside the real ranges (${R.probe.kept}). Measured by how hard stock Cellpose finds them, the calibrated images are now as hard as real ones. But realism alone didn't make better training data (${ap(R.probe.alone.calibrated)} vs ${ap(R.probe.alone.uncalibrated)}).`,
    visual: () => (
      <div style={col()}>
        <p className="muted" style={{ fontSize: 14 }}>Stock Cellpose's score on each image set: closer to real = more realistic</p>
        <Bars rows={R.probe.rows} max={0.8} />
        <p className="src">{R.probe.src}</p>
      </div>
    ),
  },
  {
    short: 'GAN',
    title: 'A GAN learns what our renderer misses.',
    say: `Render a real training mask, pair it with the real image of that mask, and a pix2pix GAN learns only the texture and noise. Cells stay where the mask puts them. With zero real labels: ${ap(R.refiner.before)} → ${ap(R.refiner.after)}. These pairs were held out of the GAN's training; they come from training samples, not the test.`,
    visual: () => (
      <div style={col(8)}>
        <img src="/data/story/refiner_heldout.png" alt="Rows: procedural render, GAN-refined, real PolyT of the same mask, refined with the mask outline" style={{ width: 'min(100%, 66vh)', borderRadius: 12, background: '#fff' }} />
        <p className="src">{R.refiner.src}</p>
      </div>
    ),
  },
  {
    short: 'Breakthrough',
    title: 'Breakthrough: synthetic first, then real.',
    say: `Same 87 real crops, same seed: ${ap(R.breakthrough.rows[0].ap)} → ${ap(R.breakthrough.rows[3].ap)}, the first time synthetic beat real alone. Training longer doesn't explain it (${ap(R.breakthrough.rows[1].ap)}). Over 5 seeds: mean +${ap(R.breakthrough.seed_mean)}, 4 of 5 positive.`,
    visual: () => (
      <div style={col()}>
        <Bars rows={R.breakthrough.rows} />
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
          <span className="muted" style={{ fontSize: 14 }}>gain per seed:</span>
          {R.breakthrough.seeds.map((d, i) => <span key={i} className="num" style={{ fontSize: 14, padding: '2px 8px', borderRadius: 8, background: 'var(--raised)', color: d > 0 ? 'var(--ours)' : 'var(--muted)' }}>{d > 0 ? '+' : '−'}{ap(Math.abs(d))}</span>)}
        </div>
        <p className="src">{R.breakthrough.src}</p>
      </div>
    ),
  },
  {
    short: 'Test',
    title: 'The sealed test, and where synthetic pays.',
    say: `With all labels, the gain didn't survive the sealed test (+${ap(R.breakthrough.test.paired)}). With scarce labels it does: at 3 % of cells outlined, synthetic first adds +${ap(R.picks.gain_mean)} in ${R.picks.positive} picks, and Pratham replicated it. Outlining 11 % already matches 100 %.`,
    visual: () => (
      <div style={col()}>
        <div style={box('48vh')}><Cliff /></div>
        <Key items={[['var(--stock)', 'Real outlines only'], ['var(--ours)', 'Synthetic first, then real']]} />
        <p className="muted" style={{ fontSize: 14 }}>All labels, sealed test, 5 seeds: real only {ap(R.breakthrough.test.real)} · synthetic → real {ap(R.breakthrough.test.synth)} · stock {ap(R.breakthrough.test.stock)} (Harsha's scorer)</p>
      </div>
    ),
  },
  {
    short: 'Wallflower',
    title: 'Wallflower: 2.7× stock on 4 unseen samples.',
    say: `Cellpose-DINO, pretrained on the GAN-refined images, then real crops. Picked by a rule written down before the test. Predicted ${R.test.predicted.join('–')}; got ${ap(R.test.models[0].test)}. Every one of our 9 frozen models beat stock.`,
    visual: (jump) => (
      <div style={col(10)}>
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 28 }}>
          <div><div className="bignum num" style={{ color: 'var(--stock)', fontSize: 'clamp(40px,4.5vw,84px)' }}>{ap(R.test.models[8].test)}</div><p className="muted">Stock</p></div>
          <div><div className="bignum num" style={{ color: 'var(--ours)', fontSize: 'clamp(40px,4.5vw,84px)' }}>{ap(R.test.models[0].test)}</div><p className="muted">Wallflower · F1 {H.f1[1].toFixed(2)} vs {H.f1[0].toFixed(2)}</p></div>
        </div>
        <div style={box('44vh')}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={R.test.models} layout="vertical" margin={{ left: 0, right: 50, top: 0, bottom: 0 }} barCategoryGap={4}>
              <XAxis type="number" domain={[0, 0.5]} ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
              <YAxis type="category" dataKey="label" width={250} {...axis} tick={{ fill: 'var(--text)', fontSize: 12 }} />
              <ReferenceArea x1={R.test.predicted[0]} x2={R.test.predicted[1]} fill="var(--ours)" fillOpacity={0.15} />
              <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [`${ap(v)} (VAL ${ap(p.payload.val)})`, `TEST · ${p.payload.who}`]} />
              <Bar dataKey="test" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                {R.test.models.map((d) => <Cell key={d.label} fill={d.who === 'stock' ? 'var(--stock)' : 'var(--ours)'} fillOpacity={'head' in d || d.who === 'stock' ? 1 : 0.5} />)}
                <LabelList dataKey="test" position="right" formatter={(v: any) => ap(v)} style={{ fill: 'var(--text)', fontSize: 12 }} />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="src">Shaded band: our prediction before scoring · {R.test.src}</p>
        <button type="button" className="btn btn--ghost" onClick={() => jump('segment', 1)}>Try it in Segment</button>
      </div>
    ),
  },
  {
    short: 'Biology',
    title: 'What a biologist gets: the big cells and the RNA.',
    say: `${H.giant_share}. A dedicated zoomed-out pass finds ${pct(H.giant_found[1])} of those giant cells (stock ${pct(H.giant_found[0])}). ${pct(H.rna[1])} of RNA molecules land in the right cell, vs ${pct(H.rna[0])}, on every test sample.`,
    visual: (jump) => {
      const rows = [
        { label: 'Cell area found', stock: H.area_found[0], ours: H.area_found[1] },
        { label: 'Giant cells found', stock: H.giant_found[0], ours: H.giant_found[1] },
        { label: 'RNA in the right cell', stock: H.rna[0], ours: H.rna[1] },
      ]
      return (
        <div style={col()}>
          <div style={box('50vh')}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={rows} margin={{ left: -18, right: 8, top: 22, bottom: 0 }} barGap={6}>
                <CartesianGrid vertical={false} stroke="var(--line)" />
                <XAxis dataKey="label" {...axis} tick={{ fill: 'var(--text)', fontSize: 13 }} />
                <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => `${v * 100}%`} />
                <Tooltip {...tip} formatter={(v: any, n: any) => [pct(v), n === 'stock' ? 'Stock' : 'Wallflower']} />
                <Legend formatter={(n) => (n === 'stock' ? 'Stock' : 'Wallflower')} wrapperStyle={{ fontSize: 13 }} />
                <Bar dataKey="stock" fill="var(--stock)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <LabelList dataKey="stock" position="top" formatter={(v: any) => pct(v)} style={{ fill: 'var(--muted)', fontSize: 13 }} />
                </Bar>
                <Bar dataKey="ours" fill="var(--ours)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                  <LabelList dataKey="ours" position="top" formatter={(v: any) => pct(v)} style={{ fill: 'var(--text)', fontSize: 13, fontWeight: 600 }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="src">Sealed test, callus 5, 7, 8, 11 · {H.src}</p>
          <button type="button" className="btn btn--ghost" onClick={() => jump('compare')}>See the test pictures in Compare</button>
        </div>
      )
    },
  },
  {
    short: 'Limits',
    title: 'Limits, next step, team.',
    say: 'Next: put a human in the loop. Label 3 %, let the model draft the next 7 %, and the biologist corrects instead of drawing. Our data says that reaches full-annotation quality at about 10 % of the effort. A proposal, not yet run.',
    visual: () => (
      <div style={col(18)}>
        <ul className="muted" style={{ fontSize: 'clamp(14px,1.05vw,17px)', lineHeight: 1.45, maxWidth: 600, display: 'flex', flexDirection: 'column', gap: 6, margin: 0 }}>
          {R.limits.slice(0, 5).map((l) => <li key={l}>{l}</li>)}
        </ul>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, width: 'min(100%, 600px)' }}>
          {R.team.map(([who, what]) => (
            <div key={who} style={{ padding: '12px 16px', borderRadius: 14, background: 'var(--raised)', boxShadow: '0 0 0 1px var(--line)' }}>
              <div style={{ fontSize: 17, fontWeight: 650 }}>{who}</div>
              <div className="muted" style={{ fontSize: 14, marginTop: 2 }}>{what}</div>
            </div>
          ))}
        </div>
      </div>
    ),
  },
  {
    short: 'Bonus',
    title: 'Bonus: re-stacking serial sections.',
    say: `${R.bonus.sections[0]} + ${R.bonus.sections[1]} cut slices put back into one 3D stack, with no manual work. Against blinded hand-clicked landmarks the error drops from ${R.bonus.landmarks[0].raw} to ${R.bonus.landmarks[0].ours} µm, about ${R.bonus.landmarks[0].cells} cells. We also found a defective slice in the data.`,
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
            <YAxis type="category" dataKey="label" width={big ? 120 : 92} {...axis} tick={{ fill: 'var(--text)', fontSize: big ? 13 : 11 }} />
            <Tooltip {...tip} formatter={(v: any, n: any) => [`${v} µm`, n]} />
            {big && <Legend wrapperStyle={{ fontSize: 13 }} />}
            <Bar dataKey="raw" name="As delivered" fill="var(--muted)" fillOpacity={0.5} radius={[0, 3, 3, 0]} isAnimationActive={false} />
            <Bar dataKey="centred" name="Centred" fill="var(--stock)" fillOpacity={0.7} radius={[0, 3, 3, 0]} isAnimationActive={false} />
            <Bar dataKey="ours" name="Aligned (ours)" fill="var(--ours)" radius={[0, 3, 3, 0]} isAnimationActive={false}>
              <LabelList dataKey="ours" position="right" formatter={(v: any) => `${v} µm`} style={{ fill: 'var(--text)', fontSize: big ? 13 : 11, fontWeight: 600 }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div style={{ display: 'flex', gap: big ? 32 : 18, justifyContent: 'center' }}>
        <Stat n={`${B.scramble[0]}/${B.scramble[1]}`} l={big ? "scrambled pairs recovered" : "scrambles fixed"} color="var(--ours)" size={big ? undefined : 24} />
        <Stat n={`${B.flips[0]}/${B.flips[1]}`} l="flips caught" size={big ? undefined : 24} />
        <Stat n="1" l="data defect" size={big ? undefined : 24} />
      </div>
      {big && <p className="src">Median landmark error · click noise {B.click_noise} · {B.src}</p>}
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
