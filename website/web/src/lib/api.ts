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
  cap?: string; corners?: Record<'tl' | 'tr' | 'bl' | 'br', number[]>      // the cut drawn on the 3D cut face
}
