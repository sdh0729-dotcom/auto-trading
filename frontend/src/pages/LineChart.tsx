import { useEffect, useRef, useState } from 'react'
import { DOWN, UP, won } from '../format'

export type Series = {
  key: string; label: string; color: string; points: { d: string; v: number }[]
  /** SVG dash pattern: short-term accounts are drawn dashed so ten lines stay apart */
  dash?: string
}

const GRID = '#e6e9ef', AXIS = '#525c70'

/** Ten colours that stay apart (swing accounts solid, short-term accounts the same colours dashed). */
export const PALETTE = ['#2563eb', '#16a34a', '#d97706', '#7c3aed', '#0891b2', '#db2777', '#65a30d', '#b45309', '#475569', '#0d9488']

/** A "nice" step (1, 2, 2.5, 5 x 10^n) so the y axis reads 0%, 1%, 2% instead of 0.83%. */
function niceStep(raw: number) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)))
  const f = raw / p
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p
}
const fmtPct = (v: number, step: number) => (Math.abs(v) < 1e-9 ? '0%' : `${v > 0 ? '+' : ''}${v.toFixed(Number.isInteger(step) ? 0 : 1)}%`)
/** 0 is neutral: "0.00%", never a red "+0.00%". */
const sign = (r: number) => (Math.abs(r) < 0.005 ? '0.00%' : `${r > 0 ? '+' : ''}${r.toFixed(2)}%`)
const neutral = (r: number) => Math.abs(r) < 0.005
/** Compact won for the axis: 1.2억, 3,500만, 8,000. */
function axisKrw(v: number) {
  const a = Math.abs(v)
  if (a >= 1e8) return `${(Math.round(v / 1e7) / 10).toLocaleString('ko-KR')}억`
  if (a >= 1e4) return `${Math.round(v / 1e4).toLocaleString('ko-KR')}만`
  return Math.round(v).toLocaleString('ko-KR')
}

/** Lines over days. mode "pct": return rate, 0% at each series' first day. mode "krw": the real amounts
 * (account value, a stock's closes). Drawn at the real pixel width so text stays readable on a phone;
 * hover or touch shows every series' value for that day. */
export default function LineChart({ series: given, mode = 'pct', unit = '' }: { series: Series[]; mode?: 'pct' | 'krw'; unit?: string }) {
  const box = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(720)
  const [hover, setHover] = useState<number | null>(null)
  const clearTimer = useRef(0)

  const series = given.filter((s) => s.points.length > 0)
  const days = Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.d)))).sort()
  const ready = days.length >= 2
  useEffect(() => {
    const el = box.current
    if (!el) return
    const set = () => setW(Math.max(260, Math.round(el.clientWidth)))
    set()
    const ro = new ResizeObserver(set)
    ro.observe(el)
    return () => ro.disconnect()
  }, [ready])
  useEffect(() => () => window.clearTimeout(clearTimer.current), [])

  if (!ready) {
    return <p style={{ color: 'var(--color-text-secondary)', margin: 0 }}>
      선을 그리려면 최소 이틀치 기록이 필요합니다.</p>
  }
  const krw = mode === 'krw'
  const phone = w < 520
  const H = phone ? 240 : 340
  const rebased = series.map((s) => {
    const base = s.points[0]?.v || 1
    return { ...s, pts: s.points.map((p) => ({ d: p.d, v: krw ? p.v : (p.v / base - 1) * 100 })) }
  })
  const all = rebased.flatMap((s) => s.pts.map((p) => p.v))
  if (!krw) all.push(0)
  const rawLo = Math.min(...all), rawHi = Math.max(...all)
  const span = Math.max(rawHi - rawLo, krw ? Math.max(Math.abs(rawHi) * 0.01, 1) : 0.5)
  const step = niceStep(span / (phone ? 3 : 4))
  let lo = Math.floor(rawLo / step) * step, hi = Math.ceil(rawHi / step) * step
  if (hi <= lo) hi = lo + step
  if (!krw && hi === 0) hi = step
  const ticks: number[] = []
  for (let t = lo; t <= hi + step / 2; t += step) ticks.push(Math.round(t * 1000) / 1000)
  const tickLabel = (t: number) => (krw ? axisKrw(t) : fmtPct(t, step))
  // the left margin follows the widest axis label
  const widest = Math.max(...ticks.map((t) => tickLabel(t).length))
  const PAD = { l: Math.max(phone ? 44 : 52, Math.ceil(widest * 7.6) + 14), r: phone ? 10 : 16, t: 14, b: 28 }

  const iw = w - PAD.l - PAD.r
  const x = (i: number) => PAD.l + (i / (days.length - 1)) * iw
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b)
  const di = (d: string) => days.indexOf(d)
  const labelAt = [0, Math.floor((days.length - 1) / 2), days.length - 1]
  const hoverDay = hover == null ? null : days[hover]
  const line = (s: (typeof rebased)[number]) => s.pts.map((p) => `${x(di(p.d))},${y(p.v)}`).join(' ')
  const show = (v: number) => (krw ? `${won(v)}${unit}` : sign(v))
  const color = (v: number) => (krw ? '#14213d' : neutral(v) ? '#3d4b69' : v > 0 ? UP : DOWN)

  const move = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect()
    const i = Math.round(((clientX - r.left - PAD.l) / iw) * (days.length - 1))
    setHover(Math.max(0, Math.min(days.length - 1, i)))
  }

  // the tooltip is kept inside the card: clamped to the chart width and its height
  const TIP_W = krw ? 190 : 160
  const tipRows = hoverDay
    ? rebased.map((s) => ({ s, p: s.pts.find((q) => q.d === hoverDay) })).filter((r) => r.p)
        .sort((a, b) => (b.p!.v) - (a.p!.v))
    : []
  const tipLeft = hover == null ? 0 : (() => {
    const right = x(hover) + 12 + TIP_W <= w
    return Math.max(0, right ? x(hover) + 12 : x(hover) - 12 - TIP_W)
  })()
  const last = (s: (typeof rebased)[number]) => s.pts[s.pts.length - 1]

  return (
    <div ref={box} style={{ width: '100%' }}>
      <div style={{ position: 'relative', touchAction: 'pan-y' }}>
        <svg width={w} height={H} role="img" aria-label={`${krw ? '추이' : '계좌별 수익률 추이'} (${days[0]} ~ ${days[days.length - 1]}): ${rebased.map((s) => `${s.label} ${show(last(s).v)}`).join(', ')}`} style={{ display: 'block' }}
          onPointerLeave={(e) => { if (e.pointerType !== 'touch') setHover(null) }}
          onPointerMove={(e) => move(e.clientX, e.currentTarget)}
          onPointerDown={(e) => { window.clearTimeout(clearTimer.current); move(e.clientX, e.currentTarget) }}
          // a finger leaves no hover: let go and the readout clears itself after a moment
          onPointerUp={(e) => { if (e.pointerType === 'touch') clearTimer.current = window.setTimeout(() => setHover(null), 2500) }}
          onPointerCancel={() => setHover(null)}>
          {ticks.map((t, k) => (
            <g key={k}>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(t)} y2={y(t)} stroke={!krw && t === 0 ? '#aeb5c2' : GRID}
                strokeWidth={!krw && t === 0 ? 1.5 : 1} />
              <text x={PAD.l - 8} y={y(t) + 4} fontSize="12.5" textAnchor="end" fill={AXIS}>{tickLabel(t)}</text>
            </g>
          ))}
          {labelAt.map((i, k) => (
            <text key={k} x={x(i)} y={H - 6} fontSize="12.5" fill={AXIS}
              textAnchor={k === 0 ? 'start' : k === 2 ? 'end' : 'middle'}>{days[i].slice(5).replace('-', '/')}</text>
          ))}
          {rebased.length === 1 && (
            <polygon fill={rebased[0].color} fillOpacity="0.09"
              points={`${x(di(rebased[0].pts[0].d))},${y(Math.max(lo, krw ? lo : 0))} ${line(rebased[0])} ${x(di(last(rebased[0]).d))},${y(Math.max(lo, krw ? lo : 0))}`} />
          )}
          {rebased.map((s) => (
            <polyline key={s.key} fill="none" stroke={s.color} strokeWidth={phone ? 2.5 : 3} strokeDasharray={s.dash}
              strokeLinejoin="round" strokeLinecap="round" points={line(s)} />
          ))}
          {rebased.map((s) => {
            const p = last(s)
            return <circle key={s.key} cx={x(di(p.d))} cy={y(p.v)} r={4.5} fill="#fff" stroke={s.color} strokeWidth={2.5} />
          })}
          {hoverDay && (
            <g>
              <line x1={x(hover!)} x2={x(hover!)} y1={PAD.t} y2={H - PAD.b} stroke="#aeb5c2" strokeDasharray="3 3" />
              {tipRows.map(({ s, p }) => (
                <circle key={s.key} cx={x(hover!)} cy={y(p!.v)} r={5} fill={s.color} stroke="#fff" strokeWidth={2} />
              ))}
            </g>
          )}
        </svg>
        {hoverDay && (
          <div style={{
            position: 'absolute', top: PAD.t, left: tipLeft, width: TIP_W, boxSizing: 'border-box', pointerEvents: 'none',
            background: '#fff', borderRadius: 12, boxShadow: '0 6px 24px rgba(20,33,61,.16)', padding: '8px 10px',
            fontSize: rebased.length > 5 ? 12 : 13, maxHeight: H - PAD.t - 6, overflow: 'hidden',
          }}>
            <div style={{ color: AXIS, marginBottom: 2 }}>{hoverDay}</div>
            {tipRows.map(({ s, p }) => (
              <div key={s.key} style={{ display: 'flex', justifyContent: 'space-between', gap: 8, lineHeight: rebased.length > 5 ? 1.45 : 1.6 }}>
                <span style={{ whiteSpace: 'nowrap' }}><span style={{ color: s.color }}>●</span> {s.label}</span>
                <b style={{ color: color(p!.v) }}>{show(p!.v)}</b>
              </div>
            ))}
          </div>
        )}
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
        {rebased.map((s) => {
          const at = hoverDay ? s.pts.find((p) => p.d === hoverDay) : last(s)
          return (
            <span key={s.key} style={{
              display: 'inline-flex', alignItems: 'center', gap: 6, background: '#f2f4f8', borderRadius: 999,
              padding: '5px 12px', fontSize: 13.5, whiteSpace: 'nowrap',
            }}>
              <svg width="18" height="8" aria-hidden="true"><line x1="0" x2="18" y1="4" y2="4" stroke={s.color} strokeWidth="3" strokeDasharray={s.dash} /></svg>
              {s.label}
              <b style={{ color: !at ? undefined : color(at.v) }}>{at ? show(at.v) : '–'}</b>
            </span>
          )
        })}
      </div>
    </div>
  )
}
