import { useState } from 'react'
import { DOWN, UP } from '../format'

export type Series = { key: string; label: string; color: string; points: { d: string; v: number }[] }

const W = 720, H = 260, PAD = { l: 44, r: 12, t: 12, b: 24 }

/** Lines rebased to 100 at their first day. Plain SVG: no chart library. */
export default function LineChart({ series }: { series: Series[] }) {
  const [hover, setHover] = useState<number | null>(null)
  const days = Array.from(new Set(series.flatMap((s) => s.points.map((p) => p.d)))).sort()
  if (days.length < 2) {
    return <p style={{ color: 'var(--color-text-secondary)', margin: 0 }}>
      선을 그리려면 최소 이틀치 기록이 필요합니다.</p>
  }
  const rebased = series.map((s) => {
    const base = s.points[0]?.v || 1
    return { ...s, pts: s.points.map((p) => ({ d: p.d, v: (p.v / base) * 100 })) }
  })
  const all = rebased.flatMap((s) => s.pts.map((p) => p.v)).concat(100)
  const lo = Math.min(...all), hi = Math.max(...all)
  const span = Math.max(hi - lo, 1), min = lo - span * 0.1, max = hi + span * 0.1
  const x = (d: string) => PAD.l + (days.indexOf(d) / (days.length - 1)) * (W - PAD.l - PAD.r)
  const y = (v: number) => PAD.t + (1 - (v - min) / (max - min)) * (H - PAD.t - PAD.b)
  const ticks = [0, 1, 2, 3].map((i) => min + ((max - min) * i) / 3)
  const hoverDay = hover == null ? null : days[hover]

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="계좌별 수익률 추이"
        onPointerLeave={() => setHover(null)}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect()
          const px = ((e.clientX - r.left) / r.width) * W
          const i = Math.round(((px - PAD.l) / (W - PAD.l - PAD.r)) * (days.length - 1))
          setHover(Math.max(0, Math.min(days.length - 1, i)))
        }}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} stroke="#eceef2" />
            <text x={PAD.l - 6} y={y(t) + 4} fontSize="12" textAnchor="end" fill="#6b7280">{t.toFixed(0)}</text>
          </g>
        ))}
        <line x1={PAD.l} x2={W - PAD.r} y1={y(100)} y2={y(100)} stroke="#9ca3af" strokeDasharray="4 3" />
        <text x={PAD.l} y={H - 6} fontSize="12" fill="#6b7280">{days[0].slice(5)}</text>
        <text x={W - PAD.r} y={H - 6} fontSize="12" textAnchor="end" fill="#6b7280">{days[days.length - 1].slice(5)}</text>
        {rebased.length === 1 && (
          <polygon fill={rebased[0].color} fillOpacity="0.1"
            points={`${x(rebased[0].pts[0].d)},${y(min)} ${rebased[0].pts.map((p) => `${x(p.d)},${y(p.v)}`).join(' ')} ${x(rebased[0].pts[rebased[0].pts.length - 1].d)},${y(min)}`} />
        )}
        {rebased.map((s) => (
          <polyline key={s.key} fill="none" stroke={s.color} strokeWidth="2.5" strokeLinejoin="round" strokeLinecap="round"
            points={s.pts.map((p) => `${x(p.d)},${y(p.v)}`).join(' ')} />
        ))}
        {hoverDay && <line x1={x(hoverDay)} x2={x(hoverDay)} y1={PAD.t} y2={H - PAD.b} stroke="#9ca3af" />}
      </svg>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', fontSize: 13 }}>
        {rebased.map((s) => {
          const at = hoverDay ? s.pts.find((p) => p.d === hoverDay) : s.pts[s.pts.length - 1]
          const rate = at ? at.v - 100 : null
          return (
            <span key={s.key}>
              <span style={{ color: s.color }}>●</span> {s.label}{' '}
              <b style={{ color: rate == null ? undefined : rate >= 0 ? UP : DOWN }}>
                {rate == null ? '–' : `${rate >= 0 ? '+' : ''}${rate.toFixed(2)}%`}
              </b>
            </span>
          )
        })}
        {hoverDay && <span style={{ color: '#6b7280' }}>{hoverDay}</span>}
      </div>
    </div>
  )
}
