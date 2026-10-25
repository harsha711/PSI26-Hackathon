import { createContext, useContext, useEffect, useState } from 'react'

/** Live server (server/app.py) when it answers, recorded files otherwise. Checked on load and every 15 s. */
export type ModelInfo = { id: string; owner: string; val_ap: number | null; ready: boolean; channels: string; describe: string; why: string }
export type Health = { ok: true; device: string; models: ModelInfo[]; meshes: { id: string; ready: boolean }[] }
export type Live = { live: false } | ({ live: true } & Health)

export const LiveContext = createContext<Live>({ live: false })
export const useLive = () => useContext(LiveContext)

export function useHealth(): Live {
  const [h, setH] = useState<Live>({ live: false })
  useEffect(() => {
    let alive = true
    const check = () =>
      fetch('/api/health', { signal: AbortSignal.timeout(2500) })
        .then((r) => (r.ok ? r.json() : Promise.reject()))
        .then((j: Health) => alive && setH({ live: true, ...j }))
        .catch(() => alive && setH({ live: false }))
    check()
    const id = setInterval(check, 15000)
    return () => { alive = false; clearInterval(id) }
  }, [])
  return h
}

/** POST and return JSON; a server error becomes an Error carrying the server's plain-language message. */
export async function post<T>(url: string, body: FormData | object, signal?: AbortSignal): Promise<T> {
  const isForm = body instanceof FormData
  const r = await fetch(url, {
    method: 'POST', signal,
    headers: isForm ? undefined : { 'content-type': 'application/json' },
    body: isForm ? body : JSON.stringify(body),
  })
  const j = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : `The server answered ${r.status}.`)
  return j as T
}

/** Cancel button: stop waiting, and tell the server to stop the model script so the GPU is free for the next run. */
export function cancelRun(ctl: AbortController | null) {
  ctl?.abort()
  fetch('/api/cancel', { method: 'POST' }).catch(() => {})
}

export type SliceRes = {
  cells: number; empty?: boolean; message?: string; slice_ms: number; render_ms?: number; w: number; h: number
  um_per_px: number; mask: string; polyt?: string; dapi?: string
}

/** POST /api/section, and the recorded files in /data/section/ (same shape). Pixels are working-scale. */
export type SectionCell = { id: number; area: number; c: [number, number]; col: string; p: [number, number][] }
export type SectionRes = {
  source: 'live' | 'recorded' | 'harsha'; run_id?: string; title: string; model: string | null; labels_from: string
  size: [number, number]; um_per_px: number; cells_n: number; scale: number
  seconds?: number; device?: string; paint_ms?: number; recorded?: string
  images: { polyt: string; dapi?: string; labels: string; ids: string; outlines: string; expert?: string; polyt_gen?: string; dapi_gen?: string }
  score?: { ap_strict: number; tp: number; fp: number; fn: number; expert_cells: number; note: string }
  cells: SectionCell[]
}

export type SegRes = {
  model: string; describe: string; device: string; seconds: number; cellpose_seconds: number; cells: number
  size: [number, number]; display_scale: number; um_per_px_display: number
  polyt: string; dapi?: string; outlines: string; expert?: string
  score?: { ap_strict: number; tp: number; fp: number; fn: number; recall_by_size: (number | null)[]; expert_cells: number; note: string }
  advisor?: { grid: number; tiles: { r: number; c: number; unsure: number; f1?: number; rank?: number }[]; spearman_unsure_vs_f1?: number }
  rna?: { molecules: number; same_cell_as_expert: number }
}
