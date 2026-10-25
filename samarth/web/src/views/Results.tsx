import type { ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ExpandCard } from '../glass/Glass'
import { ap, pct } from '../lib/data'
import R from '../data/results.json'

const C = { stock: 'var(--stock)', ours: 'var(--ours)', team: 'var(--ours)', real: 'var(--muted)' } as Record<string, string>
const NF = R.noise_floor.value
const axis = { stroke: 'var(--muted)', fontSize: 12, tickLine: false, axisLine: false }
const tip = { contentStyle: { background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 10, color: 'var(--text)' }, cursor: { fill: 'rgba(255,255,255,0.05)' } }

function Ladder({ big = false }: { big?: boolean }) {
  const data = R.ladder.map((d) => ({ ...d, err: NF }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 48, top: 4, bottom: 4 }} barCategoryGap={big ? 10 : 6}>
        <CartesianGrid horizontal={false} stroke="var(--line)" />
        <XAxis type="number" domain={[0, 0.5]} ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
        <YAxis type="category" dataKey="label" width={big ? 260 : 200} {...axis} tick={{ fill: 'var(--text)', fontSize: big ? 14 : 12 }} />
        <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [`${ap(v)} (${p.payload.src})`, 'score']} />
        <Bar dataKey="ap" isAnimationActive={false} shape={NoiseBar}>
          {data.map((d) => <Cell key={d.label} fill={C[d.who]} fillOpacity={d.who === 'team' ? 0.6 : 1} />)}
          <LabelList dataKey="ap" position="right" offset={22} formatter={(v: any) => ap(v)} style={{ fill: 'var(--text)', fontSize: 13, fontWeight: 600 }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

/** Bar with a ±noise-floor whisker at its end: differences inside it are retraining noise. */
function NoiseBar(p: any) {
  const { x, y, width, height, fill, fillOpacity, payload } = p
  const perUnit = width / payload.ap
  const lo = x + (payload.ap - NF) * perUnit, hi = x + (payload.ap + NF) * perUnit, cy = y + height / 2
  return (
    <g>
      <rect x={x} y={y} width={width} height={height} rx={4} fill={fill} fillOpacity={fillOpacity} />
      <line x1={lo} x2={hi} y1={cy} y2={cy} stroke="var(--text)" strokeWidth={1.5} strokeOpacity={0.8} />
      <line x1={lo} x2={lo} y1={cy - 6} y2={cy + 6} stroke="var(--text)" strokeWidth={1.5} strokeOpacity={0.8} />
      <line x1={hi} x2={hi} y1={cy - 6} y2={cy + 6} stroke="var(--text)" strokeWidth={1.5} strokeOpacity={0.8} />
    </g>
  )
}

function Cliff() {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={R.cliff} margin={{ left: -18, right: 8, top: 18, bottom: 0 }} barGap={4}>
        <CartesianGrid vertical={false} stroke="var(--line)" />
        <XAxis dataKey="label" {...axis} />
        <YAxis domain={[0, 0.45]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
        <Tooltip {...tip} formatter={(v: any, n: any) => [ap(v), n === 'real' ? 'Real outlines only' : 'Synthetic first, then real']} />
        <Bar dataKey="real" fill="var(--stock)" radius={[4, 4, 0, 0]} isAnimationActive={false} name="real">
          <LabelList dataKey="real" position="top" formatter={(v: any) => ap(v)} style={{ fill: 'var(--muted)', fontSize: 11 }} />
        </Bar>
        <Bar dataKey="synth" fill="var(--ours)" radius={[4, 4, 0, 0]} isAnimationActive={false} name="synth">
          <LabelList dataKey="synth" position="top" formatter={(v: any) => ap(v)} style={{ fill: 'var(--text)', fontSize: 11 }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

function Realism() {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={R.realism} layout="vertical" margin={{ left: 0, right: 44, top: 0, bottom: 0 }}>
        <XAxis type="number" domain={[0, 0.4]} hide />
        <YAxis type="category" dataKey="label" width={150} {...axis} tick={{ fill: 'var(--text)', fontSize: 12 }} />
        <Tooltip {...tip} formatter={(v: any) => [ap(v), 'score']} />
        <Bar dataKey="ap" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {R.realism.map((d) => <Cell key={d.label} fill={C[d.who]} />)}
          <LabelList dataKey="ap" position="right" formatter={(v: any) => ap(v)} style={{ fill: 'var(--text)', fontSize: 12 }} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

function Sizes() {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={R.sizes} margin={{ left: -18, right: 8, top: 18, bottom: 0 }} barGap={4}>
        <CartesianGrid vertical={false} stroke="var(--line)" />
        <XAxis dataKey="label" {...axis} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => `${v * 100}%`} />
        <Tooltip {...tip} formatter={(v: any, n: any) => [pct(v), n === 'stock' ? 'Stock' : 'Ours']} />
        <Bar dataKey="stock" fill="var(--stock)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
        <Bar dataKey="ours" fill="var(--ours)" radius={[4, 4, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  )
}

function Key({ items }: { items: [string, string][] }) {
  return (
    <div style={{ display: 'flex', gap: 14, fontSize: 12, marginTop: 6 }} className="muted">
      {items.map(([c, l]) => <span key={l} style={{ display: 'flex', alignItems: 'center', gap: 6 }}><i style={{ width: 10, height: 10, borderRadius: 3, background: c, display: 'inline-block' }} />{l}</span>)}
    </div>
  )
}

function Detail({ title, chart, children }: { title: string; chart?: ReactNode; children: ReactNode }) {
  return (
    <>
      <div style={{ display: 'flex', flexDirection: 'column', minHeight: 0 }}>
        <h2>{title}</h2>
        <div style={{ flex: 1, minHeight: 0, marginTop: 12 }}>{chart}</div>
      </div>
      <div className="prose" style={{ paddingTop: 40 }}>{children}</div>
    </>
  )
}

export function Results() {
  return (
    <div className="canvas" style={{ background: 'var(--base)' }}>
      <div className="bento">
        <ExpandCard className="tile--hero" title="From stock to best"
          tile={<>
            <h3>3× more cells drawn correctly</h3>
            <p className="sub">Held-out callus 1 + 2. The whisker on each bar is ±{NF}, how much a model moves when simply retrained.</p>
            <div className="chart"><Ladder /></div>
            <Key items={[['var(--stock)', 'Stock'], ['var(--ours)', 'Ours / team']]} />
          </>}
          detail={<Detail title="From stock to best, one step at a time" chart={<Ladder big />}>
            <p><b>Score</b> = cells drawn correctly ÷ (correct + false alarms + misses). This is the strict version: every extra cell counts against the model, even on empty glass.</p>
            <p>Most of the gain came from the training recipe: showing the model crops that include empty slide, so it learns what background looks like.</p>
            <p>The clean-up step uses biology: callus cells always touch a neighbour, so lone "cells" are removed ({R.cleanup.stock_outside} → {R.cleanup.ours_outside} cells drawn on bare glass).</p>
            <p>Four more samples are sealed and get scored once, after the freeze. That number goes here: <b>[TEST]</b>.</p>
            <p className="src">Sources: {R.ladder.map((d) => d.src).join(', ')} · noise floor {R.noise_floor.src}</p>
          </Detail>} />

        <ExpandCard title="Annotate less" tile={<>
          <h3>Outline 1 cell in 9, get the same score</h3>
          <p className="sub">Below that the score drops. Synthetic pre-training helps most there.</p>
          <div className="chart"><Cliff /></div>
          <Key items={[['var(--stock)', 'Real outlines only'], ['var(--ours)', 'Synthetic first']]} />
        </>} detail={<Detail title="You don't need to outline everything" chart={<Cliff />}>
          <p>With 11 % of cells outlined the model scores {ap(R.cliff[1].real)}, the same as with every cell ({ap(R.cliff[2].real)}).</p>
          <p>At 3 %, <b>which</b> crops you outline matters most: three random picks scored {ap(R.picks.min)} to {ap(R.picks.max)}.</p>
          <p>Starting from our synthetic images added +{ap(R.picks.gain_mean)} on average, positive in {R.picks.positive} picks, with every confidence interval above zero. We wrote the rule down before running it.</p>
          <p className="src">{R.cliff.map((c) => c.src).join(', ')}</p>
        </Detail>} />

        <ExpandCard title="Realism" tile={<>
          <h3>Realism decides whether fake data helps</h3>
          <p className="sub">Trained on fake images only, scored on real callus</p>
          <div className="chart"><Realism /></div>
        </>} detail={<Detail title="Realism decides whether fake data helps" chart={<Realism />}>
          <p>Same cell shapes, two ways of painting them. The hand-built painter barely beats stock; the learned painter gets most of the way to real training images.</p>
          <p>The learned painter studied real training images, so we call it "real style, new shapes", not zero-annotation.</p>
          <p className="src">E06 (older recipe)</p>
        </Detail>} />

        <ExpandCard title="Cell sizes" tile={<>
          <h3>Big cells were the easy win</h3>
          <p className="sub">Share of expert cells found, by size</p>
          <div className="chart"><Sizes /></div>
          <Key items={[['var(--stock)', 'Stock'], ['var(--ours)', 'Ours']]} />
        </>} detail={<Detail title="Found, by cell size" chart={<Sizes />}>
          <p>Cellpose learned on cells about 30 px across. Callus cells span two orders of magnitude, so we run the image at three sizes and keep each cell from the size it looks best at.</p>
          <p>Small cells are still the weak spot: {pct(R.sizes[0].ours)} found.</p>
          <p className="src">{R.sizes_src}</p>
        </Detail>} />

        <ExpandCard title="Zero labels" tile={<>
          <h3>No outlines at all still helps</h3>
          <p className="sub">Stock Cellpose outlines the images itself, keeps its confident cells, retrains</p>
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 18, marginTop: 'auto' }}>
            {R.selftrain.map((s, i) => (
              <div key={s.label}><div className="stat__n num" style={{ fontSize: 34, color: i ? 'var(--ours)' : 'var(--stock)' }}>{ap(s.ap)}</div><div className="stat__l">{s.label}</div></div>
            ))}
          </div>
        </>} detail={<Detail title="Self-training with zero human outlines">
          <p>0.150 → 0.205 → 0.221 after two rounds, still rising. It mostly removes false alarms; small-cell recall doesn't improve.</p>
          <p>Starting self-training from a weak 3 % model did <b>not</b> help (it learns "big cell = background").</p>
          <p className="src">{R.selftrain_src}</p>
        </Detail>} />

        <ExpandCard className="tile--wide" title="Honest limits" tile={<>
          <h3>What didn't work, and our limits</h3>
          <ul style={{ margin: '10px 0 0', paddingLeft: 18, fontSize: 13, lineHeight: 1.45 }} className="muted">
            {R.didnt_help.slice(0, 3).map((d) => <li key={d.text}>{d.text}</li>)}
          </ul>
        </>} detail={<Detail title="What didn't work, and what we can't claim">
          <h3 style={{ fontSize: 16 }}>Didn't help</h3>
          <ul>{R.didnt_help.map((d) => <li key={d.text}>{d.text} <span className="muted">({d.src})</span></li>)}</ul>
          <h3 style={{ fontSize: 16, marginTop: 12 }}>Limits</h3>
          <ul>{R.limits.map((l) => <li key={l}>{l}</li>)}</ul>
        </Detail>} />
      </div>
    </div>
  )
}

