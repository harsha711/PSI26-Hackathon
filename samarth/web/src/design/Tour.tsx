import { useState } from 'react'
import { Glass } from '../glass/Glass'
import type { ViewId } from '../App'

/** First-run tour: one hint per question we test with biologists. */
const HINTS: { view: ViewId; step: number; text: string; at: React.CSSProperties }[] = [
  { view: 'segment', step: 1, text: 'Drag the line: our model on the left, the expert (or stock Cellpose) on the right. Do the cells you care about show up?', at: { left: '50%', bottom: 90, transform: 'translateX(-50%)' } },
  { view: 'segment', step: 2, text: 'These are the checks you would do before trusting a segmentation: cell sizes, merged cells, RNA landing in cells. Is anything missing?', at: { right: 380, top: 120 } },
  { view: 'make', step: 0, text: 'Training images without hand-drawing: cut a 3D tissue, paint it like a microscope, then check it against a real image.', at: { left: '50%', bottom: 90, transform: 'translateX(-50%)' } },
  { view: 'compare', step: 0, text: 'Any two team models on the same real image. Green = drawn right, yellow = missed, pink = a cell that isn\'t there.', at: { left: '50%', bottom: 40, transform: 'translateX(-50%)' } },
  { view: 'results', step: 0, text: 'Each tile opens with the full explanation. Are the comparisons clear without a tech background?', at: { left: '50%', top: 90, transform: 'translateX(-50%)' } },
]

export function Tour({ go, done }: { view: ViewId; go: (v: ViewId, s?: number) => void; done: () => void }) {
  const [i, setI] = useState(-1)
  if (i < 0) {
    return (<>
      <div className="tour-backdrop" aria-hidden="true" onClick={done} />
      <Glass className="tour" style={{ left: '50%', top: '50%', transform: 'translate(-50%, -50%)', width: 420 }} role="dialog" aria-label="Welcome">
        <span className="kicker kicker--mint">PSI 2026 · Team 4</span>
        <h2 style={{ fontSize: 34, marginTop: 6 }}>Welcome to Wallflower</h2>
        <p style={{ marginTop: 6, fontSize: 16 }}>Plant cells hide their walls. We find them anyway.</p>
        <p style={{ marginTop: 10 }} className="muted">A two-minute tour of five things we'd like your opinion on. You can skip it and restart it any time from the sliders button.</p>
        <div className="row">
          <button type="button" className="btn btn--ghost" onClick={done}>Skip</button>
          <button type="button" className="btn" autoFocus onClick={() => { setI(0); go(HINTS[0].view, HINTS[0].step) }}>Start the tour</button>
        </div>
      </Glass>
    </>)
  }
  const h = HINTS[i]
  const next = () => {
    if (i === HINTS.length - 1) return done()
    setI(i + 1)
    go(HINTS[i + 1].view, HINTS[i + 1].step)
  }
  const back = () => {                      // the first hint goes back to the welcome card
    if (i === 0) return setI(-1)
    setI(i - 1)
    go(HINTS[i - 1].view, HINTS[i - 1].step)
  }
  return (
    <Glass className="tour" style={h.at} role="dialog" aria-label={`Tour ${i + 1} of ${HINTS.length}`}>
      <p>{h.text}</p>
      <div className="row">
        <span>{i + 1} of {HINTS.length}</span>
        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" className="btn btn--ghost" onClick={done}>End tour</button>
          <button type="button" className="btn btn--ghost" onClick={back}>Back</button>
          <button type="button" className="btn" onClick={next}>{i === HINTS.length - 1 ? 'Done' : 'Next'}</button>
        </div>
      </div>
    </Glass>
  )
}
