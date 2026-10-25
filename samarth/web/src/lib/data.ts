import { useEffect, useState } from 'react'

const cache = new Map<string, unknown>()

/** Fetch a recorded JSON file from /data (cached). Returns null while loading, an Error on failure. When `url`
 *  changes, the previous file's value is never returned for the new url. */
export function useJSON<T>(url: string): T | null | Error {
  const [s, setS] = useState<{ url: string; v: T | null | Error }>(() => ({ url, v: (cache.get(url) as T) ?? null }))
  useEffect(() => {
    if (cache.has(url)) return setS({ url, v: cache.get(url) as T })
    let live = true
    fetch(url)
      .then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json() })
      .then((j) => { cache.set(url, j); if (live) setS({ url, v: j }) })
      .catch((e) => live && setS({ url, v: e }))
    return () => { live = false }
  }, [url])
  return s.url === url ? s.v : ((cache.get(url) as T) ?? null)
}

export const pct = (x: number, d = 0) => `${(x * 100).toFixed(d)} %`
export const ap = (x: number) => x.toFixed(3)
