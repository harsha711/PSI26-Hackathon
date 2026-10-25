import { useEffect, useState } from 'react'

const cache = new Map<string, unknown>()

/** Fetch a recorded JSON file from /data (cached). Returns null while loading, an Error on failure. */
export function useJSON<T>(url: string): T | null | Error {
  const [v, setV] = useState<T | null | Error>(() => (cache.get(url) as T) ?? null)
  useEffect(() => {
    if (cache.has(url)) return setV(cache.get(url) as T)
    let live = true
    fetch(url)
      .then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json() })
      .then((j) => { cache.set(url, j); if (live) setV(j) })
      .catch((e) => live && setV(e))
    return () => { live = false }
  }, [url])
  return v
}

export const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)} %`
export const ap = (x: number) => x.toFixed(3)
