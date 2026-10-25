import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type ElementType } from 'react'

type GlassProps = {
  as?: ElementType
  className?: string
  style?: CSSProperties
  children?: ReactNode
  [key: string]: unknown
}

/** A glass surface: backdrop blur + dark tint (solid when transparency is reduced) + inset shine. */
export function Glass({ as: Tag = 'div', className = '', style, children, ...rest }: GlassProps) {
  return (
    <Tag className={`glass ${className}`} style={style} {...rest}>
      <span className="glass__shine" aria-hidden="true" />
      <div className="glass__body">{children}</div>
    </Tag>
  )
}

/** Segmented switcher with a pill that slides to the selected option. */
export function GlassSwitcher<T extends string>({ options, value, onChange, label }: {
  options: { id: T; label: string; key?: string }[]
  value: T
  onChange: (id: T) => void
  label: string
}) {
  const row = useRef<HTMLDivElement>(null)
  const [pill, setPill] = useState({ x: 0, w: 0 })
  useLayoutEffect(() => {
    const measure = () => {
      const el = row.current?.querySelector<HTMLElement>(`[data-id="${value}"]`)
      if (el) setPill({ x: el.offsetLeft, w: el.offsetWidth })
    }
    measure()
    document.fonts?.ready.then(measure)
    window.addEventListener('resize', measure)
    return () => window.removeEventListener('resize', measure)
  }, [value])
  return (
    <Glass as="nav" className="switcher" aria-label={label} style={{ borderRadius: 999 }}>
      <div className="switcher__row" ref={row}>
        <span className="switcher__pill" aria-hidden="true" style={{ width: pill.w, transform: `translateX(${pill.x}px)` }} />
        {options.map((o) => (
          <button key={o.id} data-id={o.id} type="button" className="switcher__opt"
            aria-current={o.id === value ? 'page' : undefined} onClick={() => onChange(o.id)}>
            {o.label}{o.key && <kbd aria-hidden="true">{o.key}</kbd>}
          </button>
        ))}
      </div>
    </Glass>
  )
}

/** Steps inside a view: replaces scrolling. ←/→ handled globally. */
export function GlassDock({ steps, step, onStep }: { steps: string[]; step: number; onStep: (i: number) => void }) {
  if (steps.length < 2) return null
  return (
    <Glass as="nav" className="dock" aria-label="Steps" style={{ borderRadius: 999 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
        <button type="button" className="dock__arrow" aria-label="Previous step" disabled={step === 0} onClick={() => onStep(step - 1)}>
          <Chevron dir="left" />
        </button>
        {steps.map((s, i) => (
          <button key={s} type="button" className="dock__step" aria-current={i === step ? 'step' : undefined} onClick={() => onStep(i)}>
            <b>{i + 1}</b>{s}
          </button>
        ))}
        <button type="button" className="dock__arrow" aria-label="Next step" disabled={step === steps.length - 1} onClick={() => onStep(step + 1)}>
          <Chevron dir="right" />
        </button>
      </div>
    </Glass>
  )
}

export function Chevron({ dir }: { dir: 'left' | 'right' }) {
  return (
    <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      {dir === 'left' ? <path d="M12.5 4.5 7 10l5.5 5.5" /> : <path d="M7.5 4.5 13 10l-5.5 5.5" />}
    </svg>
  )
}

export function CloseIcon() {
  return (
    <svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <path d="M5 5l10 10M15 5 5 15" />
    </svg>
  )
}

/** A tile that opens into a full view with the explanation and sources. Esc closes. */
export function ExpandCard({ tile, detail, title, className = '' }: { tile: ReactNode; detail: ReactNode; title: string; className?: string }) {
  const [open, setOpen] = useState(false)
  const btn = useRef<HTMLButtonElement>(null)
  useLayoutEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); setOpen(false); btn.current?.focus() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [open])
  return (
    <>
      <button ref={btn} type="button" className={`tile ${className}`} onClick={() => setOpen(true)} aria-label={`${title}: open details`}>
        {tile}
        <span className="open">Open for details</span>
      </button>
      {open && (
        <div className="modal-wrap" role="presentation" onMouseDown={(e) => { if (e.target === e.currentTarget) setOpen(false) }}>
          <section className="modal" role="dialog" aria-modal="true" aria-label={title} style={{ position: 'relative' }}>
            <button type="button" className="iconbtn close" aria-label="Close" onClick={() => setOpen(false)} autoFocus><CloseIcon /></button>
            {detail}
          </section>
        </div>
      )}
    </>
  )
}
