import type { ReactNode } from 'react'
import type { ViewId } from '../App'
import { ap } from '../lib/data'
import R from '../data/results.json'
import { Stain, type StainColor } from '../lib/Stain'

type Beat = { short: string; title: string; say: string; visual: (jump: (v: ViewId, s?: number) => void) => ReactNode }

const img = (src: string, color: StainColor, alt: string) => (
  <div style={{ position: 'relative', width: 'min(100%, 62vh)', aspectRatio: '1', borderRadius: 16, overflow: 'hidden', background: '#000' }}>
    <Stain src={src} color={color} alt={alt} />
  </div>
)

// drafted from each member's commits; edit to match how the team describes its own roles
const TEAM: [string, string][] = [
  ['Adit', 'Synthetic pipeline: calibrated generator + GAN refiner; Cellpose-DINO; the best model, Wallflower'],
  ['Samarth', '3D → 2D slicer and painter; shared scorer and test protocol; annotate-less study; this app'],
  ['Harsha', 'Model combinations; serial-section alignment (bonus); 3D explainer'],
  ['Pratham', 'Calibrated renderer v5; low-dose and annotation-efficiency experiments'],
]

export const BEATS: Beat[] = [
  {
    short: 'Problem',
    title: 'Biologists can see which genes are on. Not which cell they’re in.',
    say: 'Every dot is one RNA molecule. To use them, each dot needs a cell, so every cell needs an outline.',
    visual: () => (
      <div style={{ position: 'relative', width: 'min(100%, 62vh)', aspectRatio: '1', borderRadius: 16, overflow: 'hidden', background: '#000' }}>
        <Stain src="/data/segment/polyt.png" color="polyt" style={{ opacity: 0.45 }} />
        <img className="layer" src="/data/segment/transcripts.png" alt="RNA molecules over a callus section" />
      </div>
    ),
  },
  {
    short: 'Why hard',
    title: 'Plant cells break the tool’s assumptions.',
    say: 'Cellpose learned on cells about 30 pixels wide. Callus cells are around 114, up to 1,600, stretched, with unstained walls.',
    visual: () => (
      <svg viewBox="0 0 520 360" width="100%" style={{ maxHeight: '60vh' }} role="img" aria-label="Cell sizes: what Cellpose learned on versus callus cells">
        <circle cx="60" cy="300" r="15" fill="none" stroke="var(--muted)" strokeWidth="2" />
        <text x="60" y="345" fill="var(--muted)" fontSize="15" textAnchor="middle">30 px · training</text>
        <ellipse cx="200" cy="270" rx="70" ry="38" fill="none" stroke="var(--polyt)" strokeWidth="2.5" transform="rotate(-20 200 270)" />
        <text x="200" y="345" fill="var(--text)" fontSize="15" textAnchor="middle">114 px · typical callus</text>
        <path d="M330 40c90-20 170 10 175 90s-40 170-120 190-130-40-120-130 10-130 65-150z" fill="none" stroke="var(--polyt)" strokeWidth="2.5" opacity="0.8" />
        <text x="420" y="345" fill="var(--text)" fontSize="15" textAnchor="middle">up to 1,600 px</text>
      </svg>
    ),
  },
  {
    short: 'Idea',
    title: 'Cut a 3D tissue. Get training images nobody had to draw.',
    say: 'Labelled 3D models give perfect outlines for any cut. We paint realistic stains onto them and train on thousands.',
    visual: (jump) => (
      <div style={{ display: 'grid', gap: 14, justifyItems: 'center' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, width: 'min(100%, 70vh)' }}>
          <img src="/data/sweep/mask_15.png" alt="Outlines from a cut through the 3D callus" style={{ width: '100%', aspectRatio: '1', objectFit: 'cover', borderRadius: 12 }} />
          <div style={{ position: 'relative', aspectRatio: '1', borderRadius: 12, overflow: 'hidden', background: '#000' }}>
            <Stain src="/data/sweep/polyt_15.jpg" color="polyt" alt="Painted PolyT image" />
          </div>
        </div>
        <button type="button" className="btn" onClick={() => jump('make', 0)}>Open the 3D cut</button>
      </div>
    ),
  },
  {
    short: 'Result',
    title: 'Three times more cells drawn correctly.',
    say: `On held-out callus, strict scoring: stock ${ap(R.ladder[0].ap)}, our best model, Wallflower (synthetic first) ${ap(R.ladder[R.ladder.length - 1].ap)}. Retraining noise is ±${R.noise_floor.value}.`,
    visual: () => (
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 28 }}>
        <div><div className="bignum num" style={{ color: 'var(--stock)' }}>{ap(R.ladder[0].ap)}</div><p className="muted" style={{ fontSize: 18 }}>Stock</p></div>
        <div><div className="bignum num" style={{ color: 'var(--ours)' }}>{ap(R.ladder[R.ladder.length - 1].ap)}</div><p className="muted" style={{ fontSize: 18 }}>Ours · Wallflower</p></div>
      </div>
    ),
  },
  {
    short: 'Surprise',
    title: 'Outline less. Pick well.',
    say: `11 % of cells outlined scored the same as all of them. At 3 %, which crops you pick swings the score from ${ap(R.picks.min)} to ${ap(R.picks.max)}; synthetic pre-training adds +${ap(R.picks.gain_mean)}.`,
    visual: () => (
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 28 }}>
        <div><div className="bignum num">11 %</div><p className="muted" style={{ fontSize: 18 }}>of cells outlined</p></div>
        <div><div className="bignum num" style={{ fontSize: 'clamp(40px,5vw,96px)' }}>= 100 %</div><p className="muted" style={{ fontSize: 18 }}>{ap(R.cliff[1].real)} vs {ap(R.cliff[2].real)}</p></div>
      </div>
    ),
  },
  {
    short: 'Try it',
    title: 'Here it is on a sample no model has seen.',
    say: 'Our model against the expert’s outlines, the checks a biologist would make before trusting it, and the cells as files to take away.',
    visual: (jump) => (
      <div style={{ display: 'grid', gap: 14, justifyItems: 'center' }}>
        <div style={{ position: 'relative', width: 'min(100%, 56vh)', aspectRatio: '1', borderRadius: 16, overflow: 'hidden', background: '#000' }}>
          <Stain src="/data/segment/polyt.png" color="polyt" />
          <img className="layer" src="/data/segment/outlines_adit_v3_mac.png" alt="Our model's outlines" />
        </div>
        <div style={{ display: 'flex', gap: 10 }}>
          <button type="button" className="btn" onClick={() => jump('segment', 1)}>Open Segment</button>
          <button type="button" className="btn btn--ghost" onClick={() => jump('compare')}>Compare all models</button>
        </div>
      </div>
    ),
  },
  {
    short: 'Limits',
    title: 'What we can’t claim yet.',
    say: 'We picked models on two held-out samples from one processing group and confirmed on four sealed ones (0.470, as predicted). The synthetic gain is small. We’d rather say so first.',
    visual: () => (
      <ul style={{ fontSize: 'clamp(15px,1.2vw,20px)', lineHeight: 1.5, maxWidth: 560, display: 'flex', flexDirection: 'column', gap: 10 }} className="muted">
        {R.limits.map((l) => <li key={l}>{l}</li>)}
      </ul>
    ),
  },
  {
    short: 'Team',
    title: 'Who did what',
    say: 'Four people, one shared evaluation, one sealed test run.',
    visual: () => (
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14, width: 'min(100%, 620px)' }}>
        {TEAM.map(([who, what]) => (
          <div key={who} style={{ padding: 20, borderRadius: 16, background: 'var(--raised)', boxShadow: '0 0 0 1px var(--line)' }}>
            <div style={{ fontSize: 19, fontWeight: 650 }}>{who}</div>
            <div className="muted" style={{ fontSize: 15, marginTop: 4 }}>{what}</div>
          </div>
        ))}
      </div>
    ),
  },
]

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
