import type { CSSProperties } from 'react'

/** A greyscale microscope image shown in its stain colour. The tint is a colour filter on the image itself, so a photo
 *  that hasn't loaded shows nothing (the old multiply overlay showed a flat sheet of colour). */
export type StainColor = 'polyt' | 'dapi' | 'gray'
const RGB: Record<StainColor, [number, number, number]> = {
  polyt: [1, 0.31, 0.847],     // #FF4FD8, = --polyt
  dapi: [0.298, 0.553, 1],     // #4C8DFF, = --dapi
  gray: [1, 1, 1],
}

/** Mount once (App): the SVG filters the Stain images refer to. */
export function StainFilters() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden="true">
      {(Object.keys(RGB) as StainColor[]).map((k) => {
        const [r, g, b] = RGB[k]
        return (
          <filter key={k} id={`tint-${k}`} colorInterpolationFilters="sRGB">
            <feColorMatrix type="matrix" values={`${r} 0 0 0 0  ${g} 0 0 0 0  ${b} 0 0 0 0  0 0 0 1 0`} />
          </filter>
        )
      })}
    </svg>
  )
}

export function Stain({ src, color, alt = '', style, fit }: { src: string; color: StainColor; alt?: string; style?: CSSProperties; fit?: 'cover' | 'contain' }) {
  return (
    <div className="chan" style={style}>
      <img src={src} alt={alt} style={{ filter: `url(#tint-${color})`, ...(fit ? { objectFit: fit } : {}) }} />
    </div>
  )
}
