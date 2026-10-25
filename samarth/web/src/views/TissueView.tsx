import { useEffect, useRef, useState } from 'react'
import { loadTissue, MODES, RAMP, WallLight, type CapLook, type CellStat, type ColorMode, type TissueData } from '../lib/wallLight'

/** Make data → Source: the callus in 3D (renderer in lib/wallLight.ts, geometry from web/scripts/tissue3d_assets.py).
 *  The cut face is computed from the mesh, so it follows any direction and position instantly; the 2D cell map beside
 *  it is the same cut. Hover a cell for its numbers, click it to pick it out. */
const BASE = '/data/tissue3d/'
let cache: Promise<TissueData> | null = null

export function TissueView({ normal, offset, mode, capLook, legend }: {
  normal: number[] | null; offset: number; mode: ColorMode; capLook: CapLook
  legend?: { lo: number; hi: number; stops: string[] }
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [view, setView] = useState<WallLight | null>(null)
  const [err, setErr] = useState('')
  const [tip, setTip] = useState<{ c: CellStat; x: number; y: number } | null>(null)

  useEffect(() => {
    let v: WallLight | null = null, alive = true
    cache ??= loadTissue(BASE, 'callus')
    cache.then((d) => {
      if (!alive || !canvas.current) return
      v = new WallLight(canvas.current, d)
      v.onHover = (c, x, y) => setTip(c ? { c, x, y } : null)
      setView(v)
    }).catch((e) => { cache = null; setErr(`Couldn't load the 3D tissue (${e.message}).`) })
    return () => { alive = false; v?.dispose(); setView(null) }
  }, [])
  useEffect(() => { view?.setCut(normal, offset) }, [view, normal?.join(), offset]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { view?.setMode(mode) }, [view, mode])
  useEffect(() => { view?.setCapLook(capLook) }, [view, capLook])

  const m = MODES[mode]
  const [lo, hi] = mode === 'size' && legend ? [legend.lo, legend.hi] : view?.range[mode] ?? [0, 1]
  const stops = mode === 'size' && legend ? legend.stops : RAMP
  const fmt = (x: number) => x.toFixed(m.digits) + (m.unit ? ` ${m.unit}` : '')
  return <>
    <canvas ref={canvas} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', cursor: 'grab', touchAction: 'none' }} />
    {!view && <div className="busy" role="status"><b>{err || 'Loading the 3D tissue…'}</b></div>}
    {tip && <div className="celltip" style={{ transform: `translate(${tip.x + 14}px, ${tip.y + 14}px)` }}>
      <b>Cell {tip.c.label}</b>
      <span>⌀ {tip.c.diameter.toFixed(1)} µm · {Math.round(tip.c.volume).toLocaleString()} µm³</span>
      <span>elongation {tip.c.elongation.toFixed(2)} · {tip.c.neighbours} neighbours</span>
      <span>{tip.c.outer ? 'on the tissue surface' : `${tip.c.depth.toFixed(1)} µm below the surface`}</span>
    </div>}
    <div className="sizelegend" aria-label={`Colour = ${m.title.toLowerCase()}, ${fmt(lo)} to ${fmt(hi)}`}>
      <b>{m.title}</b>
      <i style={{ background: `linear-gradient(90deg, ${stops.join(', ')})` }} />
      <span className="num"><span>{fmt(lo)}</span><span>{fmt(hi)}</span></span>
      <small>{mode === 'size' ? 'Small cells at the surface, large ones inside. ' : ''}The cut face is the same section as the 2D map. Click a cell to pick it out.</small>
    </div>
  </>
}
