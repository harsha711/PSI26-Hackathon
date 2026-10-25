import { Glass, CloseIcon } from '../glass/Glass'

export type Design = {
  palette: 'forest' | 'abyss' | 'graphite'
  layout: 'float' | 'rail'
  blur: number
  alpha: number
  glass: boolean
  refract: boolean
  planeGlass: boolean
}

/** Dev-only panel (D) so the team can compare looks on the projector instead of arguing in theory. */
export function DesignPanel({ design, set, onClose, onTour, reset }: {
  design: Design; set: (d: Design) => void; onClose: () => void; onTour: () => void; reset: () => void
}) {
  const up = (p: Partial<Design>) => set({ ...design, ...p })
  return (
    <Glass className="design" role="dialog" aria-label="Design controls">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <h2 style={{ fontSize: 18 }}>Design controls</h2>
        <button type="button" className="iconbtn" aria-label="Close" onClick={onClose}><CloseIcon /></button>
      </div>
      <label>Palette</label>
      <div className="chips">
        {(['forest', 'abyss', 'graphite'] as const).map((p) => (
          <button key={p} type="button" className="chip" aria-pressed={design.palette === p} onClick={() => up({ palette: p })}>
            {{ forest: 'Night forest', abyss: 'Abyss slate', graphite: 'Graphite' }[p]}
          </button>
        ))}
      </div>
      <label>Layout</label>
      <div className="chips">
        <button type="button" className="chip" aria-pressed={design.layout === 'float'} onClick={() => up({ layout: 'float' })}>Floating panels</button>
        <button type="button" className="chip" aria-pressed={design.layout === 'rail'} onClick={() => up({ layout: 'rail' })}>Docked sides</button>
      </div>
      <label>Glass</label>
      <div className="chips">
        <button type="button" className="chip" aria-pressed={design.glass} onClick={() => up({ glass: !design.glass })}>Frosted glass</button>
        <button type="button" className="chip" aria-pressed={design.refract} onClick={() => up({ refract: !design.refract })}>Liquid refraction</button>
        <button type="button" className="chip" aria-pressed={design.planeGlass} onClick={() => up({ planeGlass: !design.planeGlass })}>Glass cutting plane</button>
      </div>
      <label htmlFor="blur">Blur · {design.blur}px</label>
      <input id="blur" className="range" type="range" min={0} max={32} value={design.blur} onChange={(e) => up({ blur: +e.target.value })} />
      <label htmlFor="alpha">Tint · {Math.round(design.alpha * 100)} %</label>
      <input id="alpha" className="range" type="range" min={0.2} max={0.95} step={0.05} value={design.alpha} onChange={(e) => up({ alpha: +e.target.value })} />
      <div style={{ display: 'flex', gap: 8, marginTop: 16, flexWrap: 'wrap' }}>
        <button type="button" className="btn btn--ghost" onClick={onTour}>Restart tour</button>
        <button type="button" className="btn btn--ghost" onClick={reset}>Reset look</button>
      </div>
      <p className="src" style={{ marginTop: 14 }}>Keys: 1–4 views · ← → steps · [ ] panels · H hide UI · D this panel</p>
    </Glass>
  )
}
