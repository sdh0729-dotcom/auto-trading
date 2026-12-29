// Korean convention: up = red, down = blue.
export const UP = '#c9252b'
export const DOWN = '#2f5fc4'

export const won = (n: number | null | undefined) =>
  n == null ? '–' : `${Math.round(n).toLocaleString('ko-KR')}원`

export const pct = (r: number | null | undefined, digits = 2) =>
  r == null ? '–' : `${r > 0 ? '+' : ''}${(r * 100).toFixed(digits)}%`

export const signedWon = (n: number | null | undefined) =>
  n == null ? '–' : `${n > 0 ? '+' : ''}${Math.round(n).toLocaleString('ko-KR')}원`

export const tone = (n: number | null | undefined) =>
  n == null || n === 0 ? undefined : n > 0 ? UP : DOWN
