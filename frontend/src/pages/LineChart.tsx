import { useEffect, useRef, useState } from 'react'
import { DOWN, UP } from '../format'

export type Series = { key: string; label: string; color: string; points: { d: string; v: number }[] }

const GRID = '#e6e9ef', AXIS = '#5b6475'

/** A "nice" step (1, 2, 2.5, 5 x 10^n) so the y axis reads 0%, 1%, 2% instead of 0.83%. */
function niceStep(raw: number) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)))
  const f = raw / p
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p
}
const fmt = (v: number, step: number) => `${v > 0 ? '+' : ''}${v.toFixed(Number.isInteger(step) ? 0 : 1)}%`
const sign = (r: number) => `${r >= 0 ? '+' : ''}${r.toFixed(2)}%`

/** Return-rate lines (0% at each account's first day). Drawn at the real pixel width so text stays
 * readable on a phone; hover or touch shows every account's value for that day. */
export default function LineChart({ series }: { series: Series[] }) {
  const box = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(720)
  const [hover, setHover] = useState<number | null>(null)

  useEffect(() => {
    const el = box.current
    if (!el) return
    const set = () => setW(Math.max(260, Math.round(el.clientWidth)))
    set()
    const ro = new ResizeObserver(set)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const days = Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.d)))).sort()
  if (days.length < 2) {
    return <p style={{ color: 'var(--color-text-secondary)', margin: 0 }}>
      선을 그리려면 최소 이틀치 기록이 필요합니다.</p>
  }
  const phone = w < 520
  const H = phone ? 240 : 340
  const PAD = { l: phone ? 44 : 52, r: phone ? 10 : 16, t: 14, b: 28 }
  const rebased = series.map((s) => {
    const base = s.points[0]?.v || 1
    return { ...s, pts: s.points.map((p) => ({ d: p.d, v: (p.v / base - 1) * 100 })) }
  })
  const all = rebased.flatMap((s) => s.pts.map((p) => p.v)).concat(0)
  const rawLo = Math.min(...all), rawHi = Math.max(...all)
  const step = niceStep(Math.max(rawHi - rawLo, 0.5) / (phone ? 3 : 4))
  const lo = Math.floor(rawLo / step) * step, hi = Math.ceil(rawHi / step) * step || step
  const ticks: number[] = []
  for (let t = lo; t <= hi + step / 2; t += step) ticks.push(Math.round(t * 1000) / 1000)

  const iw = w - PAD.l - PAD.r
  const x = (i: number) => PAD.l + (i / (days.length - 1)) * iw
  const y = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b)
  const di = (d: string) => days.indexOf(d)
  const labelAt = [0, Math.floor((days.length - 1) / 2), days.length - 1]
  const hoverDay = hover == null ? null : days[hover]
  const line = (s: (typeof rebased)[number]) => s.pts.map((p) => `${x(di(p.d))},${y(p.v)}`).join(' ')

  const move = (clientX: number, el: Element) => {
    const r = el.getBoundingClientRect()
    const i = Math.round(((clientX - r.left - PAD.l) / iw) * (days.length - 1))
    setHover(Math.max(0, Math.min(days.length - 1, i)))
  }

  // tooltip sits left of the cursor in the right half so it never leaves the card
  const tipRight = hover != null && hover > (days.length - 1) / 2
  const tipRows = hoverDay
    ? rebased.map((s) => ({ s, p: s.pts.find((q) => q.d === hoverDay) })).filter((r) => r.p)
        .sort((a, b) => (b.p!.v) - (a.p!.v))
    : []

  return (
    <div ref={box} style={{ width: '100%' }}>
      <div style={{ position: 'relative', touchAction: 'pan-y' }}>
        <svg width={w} height={H} role="img" aria-label={`계좌별 수익률 추이 (${days[0]} ~ ${days[days.length - 1]}): ${rebased.map((s) => `${s.label} ${sign(s.pts[s.pts.length - 1].v)}`).join(', ')}`} style={{ display: 'block' }}
          onPointerLeave={() => setHover(null)}
          onPointerMove={(e) => move(e.clientX, e.currentTarget)}
          onPointerDown={(e) => move(e.clientX, e.currentTarget)}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={PAD.l} x2={w - PAD.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? '#aeb5c2' : GRID}
                strokeWidth={t === 0 ? 1.5 : 1} />
              <text x={PAD.l - 8} y={y(t) + 4} fontSize="12.5" textAnchor="end" fill={AXIS}>{fmt(t, step)}</text>
            </g>
          ))}
          {labelAt.map((i, k) => (
            <text key={i} x={x(i)} y={H - 6} fontSize="12.5" fill={AXIS}
              textAnchor={k === 0 ? 'start' : k === 2 ? 'end' : 'middle'}>{days[i].slice(5).replace('-', '/')}</text>
          ))}
          {rebased.length === 1 && (
            <polygon fill={rebased[0].color} fillOpacity="0.09"
              points={`${x(di(rebased[0].pts[0].d))},${y(Math.max(lo, 0))} ${line(rebased[0])} ${x(di(rebased[0].pts[rebased[0].pts.length - 1].d))},${y(Math.max(lo, 0))}`} />
          )}
          {rebased.map((s) => (
            <polyline key={s.key} fill="none" stroke={s.color} strokeWidth={phone ? 2.5 : 3}
              strokeLinejoin="round" strokeLinecap="round" points={line(s)} />
          ))}
          {rebased.map((s) => {
            const p = s.pts[s.pts.length - 1]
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
            position: 'absolute', top: PAD.t, pointerEvents: 'none', background: '#fff', borderRadius: 12,
            boxShadow: '0 6px 24px rgba(20,33,61,.16)', padding: '10px 12px', fontSize: 13, minWidth: 148,
            ...(tipRight ? { right: w - x(hover!) + 12 } : { left: x(hover!) + 12 }),
          }}>
            <div style={{ color: AXIS, marginBottom: 4 }}>{hoverDay}</div>
            {tipRows.map(({ s, p }) => (
              <div key={s.key} style={{ display: 'flex', justifyContent: 'space-between', gap: 14, lineHeight: 1.6 }}>
                <span><span style={{ color: s.color }}>●</span> {s.label}</span>
                <b style={{ color: p!.v >= 0 ? UP : DOWN }}>{sign(p!.v)}</b>
              </div>
            ))}
          </div>
        )}
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
        {rebased.map((s) => {
          const at = hoverDay ? s.pts.find((p) => p.d === hoverDay) : s.pts[s.pts.length - 1]
          return (
            <span key={s.key} style={{
              display: 'inline-flex', alignItems: 'center', gap: 6, background: '#f2f4f8', borderRadius: 999,
              padding: '5px 12px', fontSize: 13.5, whiteSpace: 'nowrap',
            }}>
              <span style={{ width: 9, height: 9, borderRadius: 9, background: s.color }} />
              {s.label}
              <b style={{ color: !at ? undefined : at.v >= 0 ? UP : DOWN }}>{at ? sign(at.v) : '–'}</b>
            </span>
          )
        })}
      </div>
    </div>
  )
}
