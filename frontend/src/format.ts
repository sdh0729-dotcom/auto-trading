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

/** 1,000주 (fractional US shares keep up to 6 digits). */
export const shares = (n: number | null | undefined) =>
  n == null ? '–' : `${n.toLocaleString('ko-KR', { maximumFractionDigits: 6 })}주`

/** Market cap / turnover: 400조, 1.2조, 3,200억. */
export function capKrw(n: number | null | undefined) {
  if (n == null) return '–'
  if (n >= 1e12) {
    const t = n / 1e12
    return `${t >= 100 ? Math.round(t).toLocaleString('ko-KR') : (Math.round(t * 10) / 10).toLocaleString('ko-KR')}조`
  }
  return `${Math.round(n / 1e8).toLocaleString('ko-KR')}억`
}

/** Index levels: thousands separator, two decimals. Text values pass through. */
export const indexLevel = (v: number | string | null | undefined) =>
  v == null ? '–' : typeof v === 'number' ? v.toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) : v

/** Exchange rate, always two decimals. */
export const fx = (n: number | null | undefined) =>
  n == null ? '–' : n.toLocaleString('ko-KR', { minimumFractionDigits: 2, maximumFractionDigits: 2 })

/** A drawdown stored as a positive fraction, shown as a negative percent (-3.2%). */
export const drawdown = (d: number | null | undefined) => (d == null ? '–' : `${d > 0 ? '-' : ''}${(Math.abs(d) * 100).toFixed(1)}%`)

/** Timestamp: time only for today, "MM-DD HH:MM" for any other day (the date is never dropped). */
export function stamp(iso: string | null | undefined) {
  if (!iso) return '–'
  const day = iso.slice(0, 10), hm = iso.slice(11, 16)
  const t = new Date()
  const today = `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, '0')}-${String(t.getDate()).padStart(2, '0')}`
  return day === today ? hm : `${iso.slice(5, 10)} ${hm}`
}

/** "1234567" -> "1,234,567" (digits only; anything else is dropped). */
export const commas = (digits: string) => {
  const d = digits.replace(/\D/g, '')
  return d === '' ? '' : Number(d).toLocaleString('ko-KR')
}

/** Won in Korean units for a hint under an input: 5000000 -> "500만 원", 120000000 -> "1억 2,000만 원". */
export function wonWords(n: number | null | undefined) {
  if (n == null || !Number.isFinite(n) || n <= 0) return ''
  const v = Math.floor(n)
  const eok = Math.floor(v / 1e8), man = Math.floor((v % 1e8) / 1e4), rest = v % 1e4
  const parts: string[] = []
  if (eok) parts.push(`${eok.toLocaleString('ko-KR')}억`)
  if (man) parts.push(`${man.toLocaleString('ko-KR')}만`)
  if (rest) parts.push(rest.toLocaleString('ko-KR'))
  return `${parts.join(' ')} 원`
}
