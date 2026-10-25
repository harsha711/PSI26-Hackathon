import { useCallback, useEffect, useState } from 'react'
import { StainFilters } from './lib/Stain'
import { Glass, GlassDock, GlassSwitcher } from './glass/Glass'
import { Segment, SEGMENT_STEPS } from './views/Segment'
import { CompareModels } from './views/CompareModels'
import { MakeData, MAKE_STEPS } from './views/MakeData'
import { Results } from './views/Results'
import { Story, BEATS } from './views/Story'
import { DesignPanel, type Design } from './design/DesignPanel'
import { Tour } from './design/Tour'
import { Logo } from './design/Motion'
import { LiveContext, useHealth } from './lib/api'

export type ViewId = 'segment' | 'make' | 'compare' | 'results' | 'story'
const VIEWS: { id: ViewId; label: string; key: string }[] = [
  { id: 'segment', label: 'Segment', key: '1' },
  { id: 'make', label: 'Generate', key: '2' },
  { id: 'compare', label: 'Compare', key: '3' },
  { id: 'results', label: 'Results', key: '4' },
  { id: 'story', label: 'Story', key: '5' },
]
const STEPS: Record<ViewId, string[]> = {
  segment: SEGMENT_STEPS,
  make: MAKE_STEPS,
  compare: [],
  results: [],
  story: BEATS.map((b) => b.short),
}

function readHash(): { view: ViewId; step: number } {
  const [v, s] = location.hash.replace(/^#\/?/, '').split('/')
  const view = (VIEWS.some((x) => x.id === v) ? v : 'segment') as ViewId
  const step = Math.max(0, Math.min(Number(s) || 0, Math.max(0, STEPS[view].length - 1)))
  return { view, step }
}

const DEFAULT_DESIGN: Design = { palette: 'forest', layout: 'float', blur: 18, alpha: 0.6, glass: true, refract: false, planeGlass: false }

export default function App() {
  const [{ view, step }, setNav] = useState(readHash)
  const live = useHealth()
  const [design, setDesign] = useState<Design>(() => {
    const q = Object.fromEntries(new URLSearchParams(location.search))   // ?palette=abyss&layout=rail: share an exact look
    const fromUrl: Partial<Design> = {}
    if (['forest', 'abyss', 'graphite'].includes(q.palette)) fromUrl.palette = q.palette as Design['palette']
    if (['float', 'rail'].includes(q.layout)) fromUrl.layout = q.layout as Design['layout']
    try { return { ...DEFAULT_DESIGN, ...JSON.parse(localStorage.getItem('cs-design') || '{}'), ...fromUrl } } catch { return { ...DEFAULT_DESIGN, ...fromUrl } }
  })
  const [showDesign, setShowDesign] = useState(false)
  const deck = new URLSearchParams(location.search).has('deck')        // ?deck: Story as bare slides, for presentation/make_pdf.sh
  const [hide, setHide] = useState({ left: false, right: false, ui: false })
  const [tour, setTour] = useState(() => { if (location.search.includes('notour')) return false; try { return localStorage.getItem('cs-tour') !== 'done' } catch { return true } })

  const go = useCallback((v: ViewId, s = 0) => {
    const n = STEPS[v].length
    const st = n ? Math.max(0, Math.min(s, n - 1)) : 0
    setNav({ view: v, step: st })
    history.replaceState(null, '', `#/${v}/${st}`)
  }, [])

  useEffect(() => {
    const onHash = () => setNav(readHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  useEffect(() => {
    try { localStorage.setItem('cs-design', JSON.stringify(design)) } catch { /* private mode */ }
  }, [design])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t.closest('input, textarea, select, [role="dialog"]')) return
      const v = VIEWS.find((x) => x.key === e.key)
      if (v) return go(v.id)
      if (e.key === 'ArrowRight') return go(view, step + 1)
      if (e.key === 'ArrowLeft') return go(view, step - 1)
      if (e.key === '[') return setHide((h) => ({ ...h, left: !h.left }))
      if (e.key === ']') return setHide((h) => ({ ...h, right: !h.right }))
      if (e.key.toLowerCase() === 'h') return setHide((h) => ({ ...h, ui: !h.ui }))
      if (e.key.toLowerCase() === 'd') return setShowDesign((x) => !x)
      if (e.key === 'Escape') { setShowDesign(false); setHide({ left: false, right: false, ui: false }) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [go, view, step])

  const style = { '--glass-blur': `${design.blur}px`, '--glass-alpha': design.alpha } as React.CSSProperties

  return (
    <LiveContext.Provider value={live}>
    <div className="shell" data-palette={design.palette} data-layout={design.layout} data-glass={design.glass ? 'on' : 'off'}
      data-refract={design.refract ? '1' : '0'}
      data-hide-left={hide.left ? '1' : '0'} data-hide-right={hide.right ? '1' : '0'} data-hide-ui={hide.ui ? '1' : '0'} data-deck={deck ? '1' : undefined} style={style}>
      <RefractionFilter />
      <StainFilters />
      <main className="stage">
        {view === 'segment' && <Segment step={step} go={(s) => go('segment', s)} />}
        {view === 'compare' && <CompareModels />}
        {view === 'make' && <MakeData step={step} go={(s) => go('make', s)} planeGlass={design.planeGlass} />}
        {view === 'results' && <Results />}
        {view === 'story' && <Story step={step} jump={go} />}
      </main>

      {!deck && <header className="topbar">
        <Glass className="brand" style={{ borderRadius: 999 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Logo />
            <b>Wallflower</b>
            <span>PSI 2026 · Team 4</span>
          </div>
        </Glass>
        <div className="spacer" />
        <GlassSwitcher label="Views" options={VIEWS} value={view} onChange={(v) => go(v)} />
        <div className="spacer" />
        <Glass className="badge" style={{ borderRadius: 999 }}
          title={live.live ? `Connected to the Wallflower server, running on ${live.device}` : 'The server is off: everything on screen is replayed from saved runs of our real pipeline'}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <i style={{ background: live.live ? 'var(--ours)' : 'var(--expert)' }} />
            <span>{live.live ? `Live · ${live.device === 'mps' ? 'laptop GPU' : live.device}` : 'Recorded run'}</span>
          </div>
        </Glass>
        <Glass as="button" className="iconbtn" aria-label="Design controls (D)" aria-expanded={showDesign} onClick={() => setShowDesign((x) => !x)} style={{ borderRadius: '50%' }}>
          <Sliders />
        </Glass>
      </header>}

      {deck ? <div className="deck-foot">PSI 2026 · Team 4 · Wallflower<span>{step + 1} / {STEPS[view].length}</span></div>
        : <GlassDock steps={STEPS[view]} step={step} onStep={(s) => go(view, s)} />}

      {showDesign && (
        <DesignPanel design={design} set={setDesign} onClose={() => setShowDesign(false)}
          onTour={() => { setTour(true); go('segment') }} reset={() => setDesign(DEFAULT_DESIGN)} />
      )}
      {tour && <Tour view={view} go={go} done={() => { setTour(false); try { localStorage.setItem('cs-tour', 'done') } catch { /* */ } }} />}
    </div>
    </LiveContext.Provider>
  )
}

function RefractionFilter() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden="true">
      <filter id="lg-refract" x="0%" y="0%" width="100%" height="100%">
        <feTurbulence type="fractalNoise" baseFrequency="0.012 0.012" numOctaves={1} seed={5} result="noise" />
        <feGaussianBlur in="noise" stdDeviation="2.5" result="soft" />
        <feDisplacementMap in="SourceGraphic" in2="soft" scale="38" xChannelSelector="R" yChannelSelector="G" />
      </filter>
    </svg>
  )
}

function Sliders() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
      <path d="M3 6h9M15 6h2M3 14h3M9 14h8" /><circle cx="13.5" cy="6" r="1.8" /><circle cx="7.5" cy="14" r="1.8" />
    </svg>
  )
}
