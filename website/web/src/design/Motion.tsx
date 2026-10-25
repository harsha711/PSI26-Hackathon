import { useEffect, useRef, useState } from 'react'

const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

/** A number that counts from its previous value to the new one (ease-out, ~0.9 s). */
export function CountUp({ value, decimals = 0, duration = 900 }: { value: number; decimals?: number; duration?: number }) {
  const [v, setV] = useState(reduced() ? value : 0)
  const from = useRef(v)
  useEffect(() => {
    if (reduced()) return setV(value)
    const a = from.current, t0 = performance.now()
    let id = 0
    const tick = (t: number) => {
      const k = Math.min(1, (t - t0) / duration), e = 1 - Math.pow(1 - k, 3)
      const x = a + (value - a) * e
      from.current = x
      setV(x)
      if (k < 1) id = requestAnimationFrame(tick)
    }
    id = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(id)
  }, [value, duration])
  return <>{decimals ? v.toFixed(decimals) : Math.round(v).toLocaleString()}</>
}

/** The Wallflower mark: five petals around a PolyT-pink centre. Petals bloom open on load, then turn slowly. */
export function Logo({ size = 30 }: { size?: number }) {
  const petal = 'M16 15.2C11.6 11.6 11.9 5 16 2.6c4.1 2.4 4.4 9 0 12.6z'
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <g className="logo__petals">
        {[0, 72, 144, 216, 288].map((r, i) => (
          <g key={r} transform={`rotate(${r} 16 16)`}>
            <path d={petal} style={{ animationDelay: `${100 + i * 80}ms` }}
              fill="var(--mint)" fillOpacity={0.22} stroke="var(--mint)" strokeWidth={1.4} strokeLinejoin="round" />
          </g>
        ))}
      </g>
      <circle className="logo__core" cx="16" cy="16" r="2.9" fill="var(--polyt)" />
    </svg>
  )
}
