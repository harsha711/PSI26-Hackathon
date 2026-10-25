import { useEffect, useState } from 'react'
import { Stain } from './Stain'

/** One channel view for Segment and Generate: the same image as cell labels, PolyT, DAPI, both stains, or both with the
 *  label outlines on top. Ported from Harsha's frontend (frontend/minimal, frontend/dist on branch harsha). */
export type ChannelMode = 'labels' | 'polyt' | 'dapi' | 'both' | 'outlined'
export const ALL_MODES: ChannelMode[] = ['labels', 'polyt', 'dapi', 'both', 'outlined']
export const STAIN_MODES: ChannelMode[] = ['polyt', 'dapi', 'both']

const NAMES: Record<ChannelMode, string> = { labels: 'Labels', polyt: 'PolyT', dapi: 'DAPI', both: 'Both', outlined: 'Both + outlines' }
export const modeName = (m: ChannelMode, labelsName = 'Labels') => (m === 'labels' ? labelsName : NAMES[m])
const DOT: Partial<Record<ChannelMode, string>> = { polyt: 'var(--polyt)', dapi: 'var(--dapi)' }

/** What each view shows. DAPI is described as measured: in callus most cells show no nucleus in a section, so real DAPI
 *  mostly follows PolyT (tissue correlation 0.85 over 19 real VAL/TEST windows). */
export const CAPTIONS: Record<ChannelMode, string> = {
  labels: 'One colour per cell: the label a model learns from. Colour is identity, not fluorescence.',
  polyt: 'PolyT stains RNA in the cytoplasm. Cell walls aren\'t stained; vacuoles show as dark holes.',
  dapi: 'DAPI stains DNA. Most callus cells show no nucleus in a section, so DAPI largely follows PolyT, with faint wall glow.',
  both: 'Both stains together, as the model sees them.',
  outlined: 'Both stains with the label outlines on top: image and label, aligned pixel for pixel.',
}

export function ChannelSwitch({ modes, value, onChange, labelsName = 'Labels' }:
  { modes: ChannelMode[]; value: ChannelMode; onChange: (m: ChannelMode) => void; labelsName?: string }) {
  return (
    <div className="seg chanswitch" role="group" aria-label="Image view">
      {modes.map((m) => (
        <button key={m} type="button" aria-pressed={value === m} onClick={() => onChange(m)}>
          {DOT[m] && <i style={{ background: DOT[m] }} />}{modeName(m, labelsName)}
        </button>
      ))}
    </div>
  )
}

/** The image layers for one view. `labels` is a filled label image (one colour per cell); `outlines` is a transparent
 *  overlay with the cell edges. Views whose inputs are missing fall back to the stains. */
export function ChannelLayers({ mode, polyt, dapi, labels, outlines, fit }:
  { mode: ChannelMode; polyt?: string; dapi?: string; labels?: string; outlines?: string; fit?: 'cover' | 'contain' }) {
  if (mode === 'labels' && labels) return <img className="layer" src={labels} alt="Cell labels, one colour per cell" style={{ imageRendering: 'pixelated', ...(fit ? { objectFit: fit } : {}) }} />
  const showP = mode !== 'dapi' || !dapi
  const showD = mode !== 'polyt' && !!dapi
  return <>
    {showP && polyt && <Stain src={polyt} color="polyt" fit={fit} />}
    {showD && <Stain src={dapi!} color="dapi" fit={fit} />}
    {mode === 'outlined' && outlines && <img className="layer" src={outlines} alt="Label outlines" style={fit ? { objectFit: fit } : undefined} />}
  </>
}

// ---------- label images derived in the browser ----------

const cache = new Map<string, Promise<string>>()

function derive(src: string, key: string, fn: (d: ImageData) => ImageData): Promise<string> {
  const k = `${key}:${src}`
  if (!cache.has(k)) {
    cache.set(k, new Promise((resolve, reject) => {
      const im = new Image()
      im.onload = () => {
        const c = document.createElement('canvas')
        c.width = im.naturalWidth; c.height = im.naturalHeight
        const cx = c.getContext('2d', { willReadFrequently: true })!
        cx.drawImage(im, 0, 0)
        cx.putImageData(fn(cx.getImageData(0, 0, c.width, c.height)), 0, 0)
        resolve(c.toDataURL())
      }
      im.onerror = () => { cache.delete(k); reject(new Error(`Couldn't load ${src}`)) }
      im.src = src
    }))
  }
  return cache.get(k)!
}

function useDerived(src: string | undefined, key: string, fn: (d: ImageData) => ImageData) {
  const [url, setUrl] = useState<string>()
  useEffect(() => {
    setUrl(undefined)
    if (!src) return
    let alive = true
    derive(src, key, fn).then((u) => { if (alive) setUrl(u) }).catch(() => {})
    return () => { alive = false }
  }, [src, key])
  return url
}

/** Soft, stable colour per cell number (golden-angle hues), as in Harsha's frontend. */
function cellRGB(id: number): [number, number, number] {
  const h = (id * 137.508) % 360, s = 0.42, l = 0.68
  const k = (n: number) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l)
  const f = (n: number) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1))
  return [f(0), f(8), f(4)].map((v) => Math.round(v * 255)) as [number, number, number]
}

/** Edges of a colour-coded label map as a transparent overlay. The server's maps (server/imaging.py label_rgb, walls=True)
 *  darken each cell's border pixels to 35 %, so a pixel much darker than a neighbour is a wall; maps without darkened
 *  walls fall back to "colour changes here". Near-black is background. */
function edgesOf(d: ImageData): ImageData {
  const { width: w, height: h, data: p } = d
  const out = new ImageData(w, h)
  const lum = (i: number) => p[i] + p[i + 1] + p[i + 2]
  const BG = 60
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4, l = lum(i)
    if (l < BG) continue
    const nb = [x + 1 < w ? i + 4 : -1, y + 1 < h ? i + 4 * w : -1, x > 0 ? i - 4 : -1, y > 0 ? i - 4 * w : -1].filter((j) => j >= 0)
    const wall = nb.some((j) => l < 0.6 * lum(j))
    const change = nb.slice(0, 2).some((j) => lum(j) >= BG && lum(j) >= 0.6 * l && (p[j] !== p[i] || p[j + 1] !== p[i + 1] || p[j + 2] !== p[i + 2]))
    if (wall || change) { out.data[i] = 255; out.data[i + 1] = 255; out.data[i + 2] = 255; out.data[i + 3] = 235 }
  }
  return out
}

/** Filled cells from an outline overlay (outlines and any off-tissue fill opaque, cell interiors transparent): every
 *  connected transparent region is one cell and gets its own colour; outlines stay dark, off-tissue stays black. */
function fillOutlines(d: ImageData): ImageData {
  const { width: w, height: h, data: p } = d
  const n = w * h, lab = new Int32Array(n), out = new ImageData(w, h)
  const q = new Int32Array(n)
  let next = 0
  for (let s = 0; s < n; s++) {
    if (lab[s] || p[s * 4 + 3] > 0) continue
    const id = ++next
    let head = 0, tail = 0, touchesEdge = false
    q[tail++] = s; lab[s] = id
    while (head < tail) {
      const i = q[head++], x = i % w, y = (i / w) | 0
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) touchesEdge = true
      for (const j of [x > 0 ? i - 1 : -1, x < w - 1 ? i + 1 : -1, y > 0 ? i - w : -1, y < h - 1 ? i + w : -1]) {
        if (j >= 0 && !lab[j] && p[j * 4 + 3] === 0) { lab[j] = id; q[tail++] = j }
      }
    }
    // a region bigger than half the frame that touches the border is unannotated background, not a cell
    const [r, g, b] = touchesEdge && tail > n / 2 ? [0, 0, 0] : cellRGB(id)
    for (let k = 0; k < tail; k++) { const o = q[k] * 4; out.data[o] = r; out.data[o + 1] = g; out.data[o + 2] = b; out.data[o + 3] = 255 }
  }
  for (let i = 0; i < n; i++) {
    if (lab[i]) continue
    const o = i * 4, outline = p[o + 3] === 255           // opaque = outline; translucent = off-tissue fill
    out.data[o] = outline ? 18 : 0; out.data[o + 1] = outline ? 22 : 0; out.data[o + 2] = outline ? 20 : 0; out.data[o + 3] = 255
  }
  return out
}

/** Outline overlay for a colour-coded label map (Generate's cuts). */
export const useEdges = (labelMap?: string) => useDerived(labelMap, 'edges', edgesOf)
/** Filled, one-colour-per-cell labels from an outline overlay (Segment's expert outlines). */
export const useFilledLabels = (outlines?: string) => useDerived(outlines, 'fill', fillOutlines)
