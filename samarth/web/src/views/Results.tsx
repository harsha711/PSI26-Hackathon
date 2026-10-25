import { Fragment, type ReactNode } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ExpandCard } from '../glass/Glass'
import { ap, pct, useJSON } from '../lib/data'
import { EXTRA, OUTCOMES, type CompareData } from './CompareModels'
import R from '../data/results.json'
import { BonusChart } from './Story'

const C = { stock: 'var(--stock)', ours: 'var(--ours)', team: 'var(--ours)', real: 'var(--muted)' } as Record<string, string>
const NF = R.noise_floor.value
const T = R.team_synth
export const axis = { stroke: 'var(--muted)', fontSize: 12, tickLine: false, axisLine: false }
export const tip = { contentStyle: { background: 'var(--panel)', border: '1px solid var(--line)', borderRadius: 10, color: 'var(--text)' }, cursor: { fill: 'rgba(255,255,255,0.05)' } }

const PIPELINE = [
  { title: '3D tissue → masks', sub: `${(T.sections.callus + T.sections.root + T.sections.leaf).toLocaleString()} virtual sections of 3 organs`, href: '#/make/0' },
  { title: 'Masks → images', sub: `calibrated painter + GAN refiner, ${T.pairs.toLocaleString()} pairs`, href: '#/make/2' },
  { title: 'Images → model', sub: `synthetic first, then ${T.real_crops} real crops`, href: '#/segment/1' },
  { title: 'Model → evaluation', sub: `sealed test: ${ap(R.test.models[8].test)} → ${ap(R.test.models[0].test)}`, href: '#/compare' },
]

function Ladder({ big = false }: { big?: boolean }) {
  const data = R.ladder.map((d) => ({ ...d, err: NF }))
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 60, top: 4, bottom: 4 }} barCategoryGap={big ? 10 : 6}>
        <CartesianGrid horizontal={false} stroke="var(--line)" />
        <XAxis type="number" domain={[0, 0.5]} ticks={[0, 0.1, 0.2, 0.3, 0.4, 0.5]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
        <YAxis type="category" dataKey="label" width={big ? 260 : 200} {...axis} tick={{ fill: 'var(--text)', fontSize: big ? 14 : 12 }} />
        <Tooltip {...tip} formatter={(v: any, _n: any, p: any) => [`${ap(v)} (${p.payload.src})`, 'score']} />
        <Bar dataKey="ap" isAnimationActive={false} shape={NoiseBar}>
          {data.map((d) => <Cell key={d.label} fill={C[d.who]} fillOpacity={d.who === 'team' ? 0.45 : 1} />)}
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

export function Cliff() {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={R.cliff} margin={{ left: -18, right: 8, top: 18, bottom: 0 }} barGap={4}>
        <CartesianGrid vertical={false} stroke="var(--line)" />
        <XAxis dataKey="label" {...axis} />
        <YAxis domain={[0, 0.45]} ticks={[0, 0.1, 0.2, 0.3, 0.4]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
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
      <BarChart data={T.realism} layout="vertical" margin={{ left: 0, right: 44, top: 0, bottom: 0 }}>
        <XAxis type="number" domain={[0, 0.3]} hide />
        <YAxis type="category" dataKey="label" width={170} {...axis} tick={{ fill: 'var(--text)', fontSize: 12 }} />
        <Tooltip {...tip} formatter={(v: any) => [ap(v), 'score']} />
        <Bar dataKey="ap" radius={[0, 4, 4, 0]} isAnimationActive={false}>
          {T.realism.map((d, i) => <Cell key={d.label} fill={C[d.who]} fillOpacity={d.who === 'ours' ? 0.45 + i * 0.18 : 1} />)}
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

const BINS = [['small', 'Small'], ['medium', 'Medium'], ['large', 'Large'], ['all', 'All cells']] as const
const PAIR = [['stock', 'Stock', 'var(--stock)'], ['adit_v3', 'Ours', 'var(--ours)']] as const

/** What happened to each expert-drawn cell, stock vs ours, by size (Hazel job 12, whole callus 1 + 2). */
function Outcomes({ whole, big = false }: { whole: CompareData['whole']; big?: boolean }) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'auto auto 1fr', alignItems: 'center', columnGap: 10, rowGap: big ? 8 : 2, fontSize: big ? 14 : 11 }}>
      {BINS.map(([bin, label]) => PAIR.map(([c, who, color], j) => {
        const w = whole[c]
        const t = bin === 'all' ? w.true : w.by_bin[bin]
        const parts = [t.good, t.loose, t.merged + t.split, t.missed]
        const sum = parts.reduce((a, b) => a + b, 0) || 1
        return [
          <span key={`${bin}${c}l`} style={{ color: 'var(--text)', visibility: j ? 'hidden' : 'visible' }}>{label}</span>,
          <span key={`${bin}${c}w`} className="muted" style={{ display: 'flex', alignItems: 'center', gap: 5 }}><i style={{ width: 8, height: 8, borderRadius: 2, background: color, display: 'inline-block' }} />{who}</span>,
          <div key={`${bin}${c}b`} role="img" aria-label={`${label}, ${who}: ` + OUTCOMES.map((o, i) => `${o.label} ${pct(parts[i] / sum)}`).join(', ')}
            style={{ display: 'flex', gap: 2, height: big ? 16 : 8, borderRadius: 4, overflow: 'hidden', marginBottom: j ? (big ? 8 : 3) : 0 }}>
            {OUTCOMES.map((o, i) => parts[i] > 0 && <i key={o.key} title={`${who} · ${label}: ${o.label} ${parts[i]} of ${sum} (${pct(parts[i] / sum)})`} style={{ flex: parts[i] / sum, background: o.color }} />)}
          </div>,
        ]
      }))}
    </div>
  )
}

function FailGallery({ gallery }: { gallery: CompareData['gallery'] }) {
  const g = gallery.adit_v3 ?? {}
  const rows = [['merged', 'Two or more cells drawn as one'], ['missed', 'Expert cell not found'], ['extra_tissue', 'Cell that isn\'t there']] as const
  return <>{rows.filter(([k]) => g[k]?.length).map(([k, label]) => (
    <div key={k} style={{ marginTop: 10 }}>
      <p style={{ margin: '0 0 4px', fontSize: 13 }}>{label}</p>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(6, 1fr)', gap: 4 }}>
        {g[k].slice(0, 6).map((it) => <img key={it.file} src={`/data/compare/${it.file}`} alt={`${label}, callus ${it.sample}`} style={{ width: '100%', borderRadius: 4, display: 'block' }} />)}
      </div>
    </div>
  ))}</>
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
  const cmp = useJSON<CompareData>('/data/compare/compare.json')
  return (
    <div className="canvas" style={{ background: 'var(--base)' }}>
      <div style={{ position: 'absolute', inset: '84px 20px 84px', display: 'flex', flexDirection: 'column', gap: 14 }}>
      <nav className="pipeline" aria-label="The pipeline, end to end">
        {PIPELINE.map((p, i) => <Fragment key={p.title}>
          {i > 0 && <i aria-hidden="true">→</i>}
          <a href={p.href}><b>{i + 1}. {p.title}</b><span>{p.sub}</span></a>
        </Fragment>)}
      </nav>
      <div className="bento" style={{ position: 'relative', inset: 'auto', flex: 1, minHeight: 0 }}>
        <ExpandCard className="tile--hero" title="From stock to best"
          tile={<>
            <h3>2.7× stock on 4 sealed samples</h3>
            <p className="sub">Each step on held-out callus 1 + 2; the sealed test is in the detail. The whisker is ±{NF}, how much a model moves when simply retrained.</p>
            <div className="chart"><Ladder /></div>
            <Key items={[['var(--stock)', 'Stock'], ['rgba(52,211,153,0.45)', 'Team steps'], ['var(--ours)', 'Wallflower']]} />
          </>}
          detail={<Detail title="From stock to best, one step at a time" chart={<Ladder big />}>
            <p><b>Score</b> = cells drawn correctly ÷ (correct + false alarms + misses). This is the strict version: every extra cell counts against the model, even on empty glass.</p>
            <p>In Samarth's recipe, most of the gain came from training crops that include empty slide, so the model learns what background looks like. Wallflower's lead over the real-only DINO model comes mostly from its 4-scale inference; synthetic pretraining adds about +0.006 there.</p>
            <p>The clean-up step uses biology: callus cells always touch a neighbour, so lone "cells" are removed ({R.cleanup.stock_outside} → {R.cleanup.ours_outside} cells drawn on bare glass).</p>
            <p><b>Final test.</b> Four sealed samples (callus 5, 7, 8, 11), scored once after every choice was frozen: Wallflower <b>{ap(R.test.models[0].test)}</b> vs stock <b>{ap(R.test.models[8].test)}</b>, inside the {R.test.predicted.join('–')} we predicted beforehand . F1 {R.test_head.f1[1].toFixed(2)} vs {R.test_head.f1[0].toFixed(2)} (difference CI +{R.test.ci_vs_stock.join(' to +')}). All {R.test.models.length - 1} frozen team models scored {ap(R.test.models[7].test)}–{ap(R.test.models[0].test)}. The pictures are in Compare, under Final test.</p>
            <p><b>Never-trained conditions.</b> Unseen leaf tissue {ap(R.robust.leaf[1])} vs stock {ap(R.robust.leaf[0])}; images zoomed ×0.67 / ×1.5: {ap(R.robust.zoom_small[1])} / {ap(R.robust.zoom_big[1])} vs {ap(R.robust.zoom_small[0])} / {ap(R.robust.zoom_big[0])} ({R.robust.src}).</p>
            <p className="src">Sources: {R.ladder.map((d) => d.src).join(', ')} · noise floor {R.noise_floor.src} · test {R.test.src}</p>
          </Detail>} />

        <ExpandCard title="Annotate less" tile={<>
          <h3>Outline 1 cell in 9, get the same score</h3>
          <p className="sub">Below that the score drops. Synthetic pre-training helps most there.</p>
          <div className="chart"><Cliff /></div>
          <Key items={[['var(--stock)', 'Real outlines only'], ['var(--ours)', 'Synthetic first']]} />
        </>} detail={<Detail title="You don't need to outline everything" chart={<Cliff />}>
          <p>With 11 % of cells outlined the model scores {ap(R.cliff[1].real)}, the same as with every cell ({ap(R.cliff[2].real)}).</p>
          <p>At 3 %, <b>which</b> crops you outline matters most: four random picks scored {ap(R.picks.min)} to {ap(R.picks.max)}.</p>
          <p>Starting from our synthetic images added +{ap(R.picks.gain_mean)} on average, positive in {R.picks.positive} picks, with every confidence interval above zero. We wrote the rule down before running it.</p>
          <p><b>Zero outlines.</b> Stock Cellpose outlines the images itself, keeps its confident cells and retrains: {R.selftrain.map((s) => ap(s.ap)).join(' → ')} after two rounds. Starting that loop from a weak 3 % model made it worse (0.277 → 0.258): its mistakes get taught as truth, which is why a person should correct the drafts.</p>
          <p className="src">{R.cliff.map((c) => c.src).join(', ')} · self-training {R.selftrain_src}</p>
        </Detail>} />

        <ExpandCard title="Synthetic data" tile={<>
          <h3>A GAN makes synthetic-only training pay</h3>
          <p className="sub">Trained on generated images only, scored on real callus. {T.pairs.toLocaleString()} pairs from {(T.sections.callus + T.sections.root + T.sections.leaf).toLocaleString()} virtual sections of 3 organs.</p>
          <div className="chart"><Realism /></div>
        </>} detail={<Detail title="Synthetic data: scale and realism" chart={<Realism />}>
          <p><b>Scale.</b> {T.pairs.toLocaleString()} image/mask pairs, cut from 3D meshes of callus ({T.sections.callus}), root ({T.sections.root}) and leaf ({T.sections.leaf} sections), painted by a generator calibrated to real callus statistics, then made realistic by a pix2pix GAN refiner. Trained on the cluster's H100s.</p>
          <p><b>Realism matters.</b> Outlines plus noise barely beat stock ({ap(T.realism[1].ap)}). Calibrating the painter to real images: {ap(T.realism[2].ap)}. Adding the GAN refiner: {ap(T.realism[3].ap)}, with no real labels at all.</p>
          <img src="/data/story/refiner_heldout.png" alt="Procedural render, GAN-refined, real PolyT of the same mask, refined with outline" style={{ width: '100%', borderRadius: 8, background: '#fff' }} />
          <p className="muted" style={{ fontSize: 13 }}>Left to right: our render, GAN-refined, the real image of the same mask, refined with the mask on top. Pairs held out of the GAN's training (training samples, not test).</p>
          <p><b>Measurably realistic.</b> Stock Cellpose scores our images like real ones now: naive renders {ap(R.probe.rows[0].lo!)}–{ap(R.probe.rows[0].ap)}, calibrated {ap(R.probe.rows[2].ap)}, real {ap(R.probe.rows[3].ap)}. Realism alone wasn't enough as training data ({ap(R.probe.alone.calibrated)} vs {ap(R.probe.alone.uncalibrated)}).</p>
          <p><b>Synthetic first, then real.</b> With the same 87 real crops: {ap(R.breakthrough.rows[0].ap)} → {ap(R.breakthrough.rows[3].ap)} (seed 0), mean +{ap(R.breakthrough.seed_mean)} over 5 seeds; on the sealed test +{ap(R.breakthrough.test.paired)}.</p>
          <p><b>Order matters.</b> {T.order.map((o) => `${o.label}: ${ap(o.ap)}`).join(' · ')} (Adit's scorer). Synthetic data works as a warm-up; training on it last costs about 0.07.</p>
          <p><b>Honest size of the gain.</b> In the full pipeline synthetic pretraining adds +0.006, about seed-to-seed noise. It helps most when real outlines are scarce (see Annotate less).</p>
          <p className="src">{T.src}</p>
        </Detail>} />

        {cmp && !(cmp instanceof Error) && cmp.whole_test?.adit_v3 ? <ExpandCard title="Every expert cell" tile={<>
          <h3>Big cells solved, small cells still merge</h3>
          <p className="sub">What happened to each expert-drawn cell, sealed test callus 5, 7, 8, 11</p>
          <div style={{ marginTop: 'auto' }}><Outcomes whole={cmp.whole_test} /></div>
          <Key items={[...OUTCOMES.map((o) => [o.color, o.label] as [string, string])]} />
        </>} detail={<Detail title="What happens to each expert-drawn cell (sealed test)" chart={<Outcomes whole={cmp.whole_test} big />}>
          <p><b>Giant cells.</b> {R.test_head.giant_share}. Our model finds {pct(R.test_head.giant_found[1])} of them (stock {pct(R.test_head.giant_found[0])}); {pct(cmp.whole_test.adit_v3.by_bin.large.good / Object.values(cmp.whole_test.adit_v3.by_bin.large).reduce((a, b) => a + b, 0))} get a tight outline. Overall it finds {pct(R.test_head.area_found[1])} of the cell area vs {pct(R.test_head.area_found[0])}.</p>
          <p><b>RNA.</b> {pct(R.test_head.rna[1])} of RNA molecules land in the same cell as the expert's, vs {pct(R.test_head.rna[0])} for stock; per sample {Object.entries(R.test_head.rna_by_sample).map(([k, v]) => `callus ${k} ${pct(v[1])}`).join(', ')}.</p>
          <p>Small cells are where every model struggles: they get merged with a neighbour. That is the next problem to work on.</p>
          <p>Ours draws <b>{cmp.whole_test.adit_v3.pred.extra_bg + cmp.whole_test.adit_v3.pred.extra_tissue}</b> cells that aren't there (pink in the Compare view), against {cmp.whole_test.adit_v3.n_true.toLocaleString()} expert cells.</p>
          <h3 style={{ fontSize: 16, marginTop: 12 }}>Where ours still goes wrong</h3>
          <FailGallery gallery={cmp.gallery_test ?? cmp.gallery} />
          <p className="src">Ours = Wallflower (Adit's Cellpose-DINO v3) · tight = overlap ≥ 75 %, loose = 50–75 % · extra cells shown in <span style={{ color: EXTRA }}>pink</span> in Compare · {cmp.job.replace(/^hazel\//, '')}, {cmp.made} · {R.test_head.src}</p>
        </Detail>} /> : <ExpandCard title="Cell sizes" tile={<>
          <h3>Big cells were the easy win</h3>
          <p className="sub">Share of expert cells found, by size</p>
          <div className="chart"><Sizes /></div>
          <Key items={[['var(--stock)', 'Stock'], ['var(--ours)', 'Ours']]} />
        </>} detail={<Detail title="Found, by cell size" chart={<Sizes />}>
          <p>Small cells are still the weak spot: {pct(R.sizes[0].ours)} found.</p>
          <p className="src">{R.sizes_src}</p>
        </Detail>} />}

        <ExpandCard title="Bonus track" tile={<>
          <h3>Re-stacking serial sections</h3>
          <p className="sub">{R.bonus.sections.join(' + ')} cut slices back into two 3D stacks, automatically. Landmark error, µm</p>
          <div style={{ marginTop: 'auto' }}><BonusChart big={false} /></div>
        </>} detail={<Detail title="Bonus: re-stacking serial sections automatically" chart={<BonusChart />}>
          <p><b>Task.</b> Put {R.bonus.sections[0]} + {R.bonus.sections[1]} consecutive slices (sets align-1, align-2) back into two 3D stacks. Cell masks were given; there is no answer key.</p>
          <p><b>How.</b> Match neighbouring slices on maps built from the cell masks (outline, cell size, density): every rotation, flipped or not, then fine refinement. All slices are solved together so errors don't build up, and bad input slices are flagged first.</p>
          <p><b>Checked against</b> landmarks a teammate clicked blind, before seeing any result: {R.bonus.landmarks[0].raw} → {R.bonus.landmarks[0].ours} µm (align-1) and {R.bonus.landmarks[1].raw} → {R.bonus.landmarks[1].ours} µm (align-2), close to the {R.bonus.click_noise} click noise. Scrambled pairs recovered within one cell {R.bonus.scramble.join(' of ')} times; mirror flips caught {R.bonus.flips.join(' of ')}.</p>
          <p><b>Found in the data.</b> {R.bonus.defect} {R.bonus.stretch}</p>
          <p className="src">{R.bonus.src}</p>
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
    </div>
  )
}

