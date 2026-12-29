import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'
import { apiGet, apiPost, type V } from '../api'
import { PIN_MSG, pinOk } from '../mode'
import ModeBadge from '../ModeBadge'

const field: React.CSSProperties = { padding: '10px 12px', fontSize: 16, width: '100%', boxSizing: 'border-box',
  border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }
const Note = ({ children }: { children: React.ReactNode }) => <Text type="supporting" color="secondary">{children}</Text>
const LIMITS: [string, string][] = [
  ['total_invested', '총 투입 한도(원)'], ['per_order', '1회 매수 한도(원)'], ['daily_buys', '하루 매수 한도(원)'],
  ['max_positions', '동시 보유 종목 수'], ['daily_loss', '하루 손실 한도(원)'],
]

/** 실전 설정: 켜기·끄기, 한도, 손절·익절, 비상 정지 해제. 위험한 변경은 모두 PIN이 필요하다. */
export default function Live({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [v, setV] = useState<V>(null)
  const [pin, setPin] = useState('')
  const [limits, setLimits] = useState<Record<string, string>>({})
  const [rates, setRates] = useState({ stop: '', take: '' })
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const [lock, setLock] = useState(0)   // seconds of PIN lock left, counted down here
  const load = () => apiGet('/api/live/settings').then((r) => {
    setV(r.body)
    if (r.body?.limits) setLimits(Object.fromEntries(Object.entries(r.body.limits).map(([k, x]) => [k, String(x)])))
    if (r.body) setRates({ stop: r.body.stop, take: r.body.take })
  }).then(() => setFailed(false)).catch(() => setFailed(true))
  useEffect(() => { if (state === 'ready') load() }, [state])
  useEffect(() => { setLock(Number(v?.pin_locked_for) || 0) }, [v])
  useEffect(() => {
    if (lock <= 0) return
    const t = window.setTimeout(() => { if (lock <= 1) load(); setLock(lock - 1) }, 1000)
    return () => window.clearTimeout(t)
  }, [lock])

  const act = async (path: string, fields: Record<string, string | undefined>, done: string, needPin = true) => {
    if (busy) return
    if (needPin && lock > 0) { setMsg({ ok: false, text: `PIN이 잠겨 있습니다. ${lock}초 뒤에 다시 시도해 주십시오` }); return }
    if (needPin && !pinOk(pin)) { setMsg({ ok: false, text: PIN_MSG }); return }
    setMsg(null); setBusy(true)
    let r: Awaited<ReturnType<typeof apiPost>>
    try { r = await apiPost(path, needPin ? { ...fields, pin } : fields) }
    catch { setBusy(false); setMsg({ ok: false, text: '서버에 연결하지 못했습니다. 처리됐는지 화면을 새로 고쳐 확인해 주십시오' }); return }
    setBusy(false)
    if (r.body?.ok) { setMsg({ ok: true, text: done }); setPin(''); load() }
    else setMsg({ ok: false, text: r.body?.error ?? '처리하지 못했습니다' })
  }

  if (state !== 'ready') return <Stack className="pg"><Text color="secondary">{state === 'error' ? '서버에 연결하지 못했습니다.' : '확인하는 중입니다'}</Text></Stack>
  if (!v) return <Stack className="pg"><Heading level={1}>실전 설정</Heading>{failed ? <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" endContent={<Button label="다시 시도" onClick={load} />} /> : <Text color="secondary">불러오는 중입니다</Text>}</Stack>

  return (
    <Stack className="pg" gap={4}>
      <Stack gap={1}><ModeBadge kind="live-order" /><Heading level={1}>실전 설정</Heading></Stack>
      {msg && <Banner role={msg.ok ? 'status' : 'alert'} status={msg.ok ? 'success' : 'error'} title={msg.text} />}
      {!v.pin_set && <Banner status="warning" title="PIN이 아직 없습니다."
        description="Mac 터미널에서 `uv run lab app set-pin --mode live`로 6자리 PIN을 정해야 켜거나 한도를 바꿀 수 있습니다." />}
      {lock > 0 && <Banner role="alert" status="error" title={`PIN을 여러 번 틀려 잠겼습니다. ${lock}초 뒤에 다시 시도할 수 있습니다.`} />}

      <div className="panel"><Stack gap={3}>
        <Heading level={2}>PIN</Heading>
        <Note>켜기, 한도·손절·익절 변경, 비상 정지 해제, 모든 실전 주문에 필요합니다. 끄기는 PIN 없이 됩니다.</Note>
        <input style={field} type="password" inputMode="numeric" maxLength={6} autoComplete="off" value={pin}
          onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} aria-label="PIN 6자리" placeholder="PIN 6자리" />
      </Stack></div>

      <div className="panel"><Stack gap={3}>
        <Heading level={2}>실전 매매 {v.enabled ? '켜짐' : '꺼짐'}</Heading>
        {v.enabled && !v.first_order_done && <Banner status="warning" title="첫 실전 주문은 1주만 가능합니다. 체결과 보호 매도 등록이 확인되면 풀립니다." />}
        {v.stopped && <Banner role="alert" status="error" title="비상 정지가 켜져 있어 새 매수를 받지 않습니다." />}
        {v.enabled
          ? <Button label="실전 매매 끄기" variant="destructive" isDisabled={busy} onClick={() => act('/api/live/disable', {}, '실전 매매를 껐습니다.', false)} />
          : <Button label="실전 매매 켜기" variant="primary" isDisabled={!v.limits || busy} onClick={() => act('/api/live/enable', {}, '실전 매매를 켰습니다.')} />}
        {!v.enabled && !v.limits && <Note>아래 한도를 먼저 정해야 켤 수 있습니다.</Note>}
        {v.stopped && <Button label="비상 정지 해제" isDisabled={busy} onClick={() => act('/api/live/resume', {}, '비상 정지를 해제했습니다.')} />}
      </Stack></div>

      <div className="panel"><Stack gap={3}>
        <Heading level={2}>매수 한도</Heading>
        {v.limits_error && <Banner status="warning" title={v.limits_error} />}
        <Note>모두 정해야 매수가 열립니다. 자체 체결 기록으로 계산하며 증권사 평가액이 아닙니다.</Note>
        {LIMITS.map(([k, label]) => (
          <div key={k}><Note>{label}</Note>
            <input style={field} inputMode="numeric" value={limits[k] ?? ''}
              onChange={(e) => setLimits({ ...limits, [k]: e.target.value.replace(/[^0-9,]/g, '') })} aria-label={label} /></div>
        ))}
        <Button label="한도 저장" variant="primary" isDisabled={busy} onClick={() => act('/api/live/limits', limits, '한도를 저장했습니다.')} />
      </Stack></div>

      <div className="panel"><Stack gap={3}>
        <Heading level={2}>손절·익절 비율</Heading>
        {v.rates_error && <Banner role="alert" status="error" title={v.rates_error} />}
        <Note>새로 사는 것부터 적용합니다. 손절 1~10%, 익절 2~30%. 손절은 지정가라 갭 하락에서는 체결되지 않거나 손실이 더 클 수 있습니다.</Note>
        <Note>손절(%)</Note><input style={field} inputMode="decimal" value={rates.stop} onChange={(e) => setRates({ ...rates, stop: e.target.value })} aria-label="손절 %" />
        <Note>익절(%)</Note><input style={field} inputMode="decimal" value={rates.take} onChange={(e) => setRates({ ...rates, take: e.target.value })} aria-label="익절 %" />
        <Button label="비율 저장" variant="primary" isDisabled={busy} onClick={() => act('/api/live/rates', rates, '비율을 저장했습니다.')} />
      </Stack></div>
    </Stack>
  )
}
