import { goto } from '../base'
import { useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'
import { apiPost, toApp, type V } from '../api'
import { PIN_MSG, pinOk, useMode } from '../mode'
import { DOWN, UP, won } from '../format'

const SIDE: Record<string, string> = { BUY: '매수', SELL: '매도' }
function Line({ label, children, color }: { label: string; children: React.ReactNode; color?: string }) {
  return (
    <Stack direction="horizontal" justify="between" align="center" gap={3}>
      <Text color="secondary">{label}</Text><Text weight="semibold"><span style={{ color }}>{children}</span></Text>
    </Stack>
  )
}

/** The review screen of an order or the cancel of a protective sell (what the server kept
 *  under a one-time token). Sending is a second, deliberate press: POST /api/orders/confirm. */
export default function Confirm({ view, onBack }: { view: V; onBack: () => void }) {
  const live = useMode() === 'live'
  const [pin, setPin] = useState('')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const send = async () => {
    if (busy) return
    if (live && !pinOk(pin)) { setErr(PIN_MSG); return }
    setBusy(true); setErr(null)
    let r: Awaited<ReturnType<typeof apiPost>>
    try { r = await apiPost('/api/orders/confirm', { token: view.token, pin: live ? pin : undefined }) }
    catch { setBusy(false); setErr('서버에 연결하지 못했습니다. 주문이 나갔는지 미체결 주문과 보유 종목에서 확인해 주십시오'); return }
    setBusy(false)
    if (r.body?.redirect) goto(toApp(r.body.redirect))
    else setErr(r.body?.error ?? '보내지 못했습니다. 미체결 주문과 보유 종목을 확인해 주십시오')
  }

  if (view.kind === 'cancel') {
    const c = view.cancelled
    return (
      <div className="panel"><form onSubmit={(e) => { e.preventDefault(); send() }}><Stack gap={3}>
        <Heading level={2}>보호 매도 취소 확인</Heading>
        <Text weight="semibold">{view.stock_name} <Text color="secondary">{c.symbol}</Text></Text>
        <Text>매도 {c.remaining}주 · 지정가 {won(c.price)}</Text>
        <Banner status="warning" title="보호 매도(손절·익절) 주문입니다. 취소하면 보호가 풀립니다."
          description="가격이 감시 가격 범위 안이면 엔진이 보호 매도를 다시 겁니다." />
        {err && <Banner role="alert" status="error" title={err} />}
        {live && <input type="password" inputMode="numeric" maxLength={6} autoComplete="off" value={pin}
          onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} aria-label="PIN 6자리" placeholder="PIN 6자리"
          style={{ padding: '10px 12px', fontSize: 16, borderRadius: 8, border: '1px solid #d1d5db' }} />}
        <Stack direction="horizontal" gap={2}>
          <Button label="보호 매도 주문 취소하기" type="submit" variant="destructive" isLoading={busy} />
          <Button label="돌아가기" type="button" variant="ghost" onClick={onBack} />
        </Stack>
      </Stack></form></div>
    )
  }

  const o = view.order, e = view.estimate
  const buy = o.side === 'BUY'
  return (
    <div className="panel"><form onSubmit={(e) => { e.preventDefault(); send() }}><Stack gap={3}>
      <Heading level={2}>{live ? '실전' : '모의'} {SIDE[o.side]} 확인</Heading>
      <Text weight="semibold">{view.stock_name} <Text color="secondary">{o.symbol}</Text></Text>
      <Line label="주문 방식">{o.order_type === 'LIMIT' ? '지정가' : '시장가'}</Line>
      <Line label="수량">{o.qty.toLocaleString('ko-KR')}주</Line>
      <Line label="현재가">{won(view.quote)}</Line>
      <Line label={o.order_type === 'LIMIT' ? '지정가' : '예상 체결가(슬리피지 포함)'}>{won(e.unit)}</Line>
      <Line label="예상 주문 금액">{won(e.gross)}</Line>
      <Line label="수수료">{won(e.commission)}</Line>
      {!buy && <Line label="세금">{won(e.tax)}</Line>}
      <Line label={buy ? '예상 필요 금액' : '예상 받을 금액'}>{won(e.total)}</Line>
      {buy ? (e.protection ? (
        <>
          <Line label={`익절 감시 가격(+${view.take_percent}%)`} color={UP}>{won(e.protection.take_trigger)}</Line>
          <Line label={`손절 감시 가격(−${view.stop_percent}%)`} color={DOWN}>{won(e.protection.stop_trigger)}</Line>
          <Line label="손절 주문가">{won(e.protection.stop_price)}</Line>
          <Text type="supporting" color="secondary">실제 보호 매도 가격은 체결 평균가로 다시 계산합니다.</Text>
        </>
      ) : <Banner status="warning" title="이 가격에서는 익절·손절 가격을 정할 수 없습니다." />
      ) : (
        <>
          <Text type="supporting" color="secondary">걸려 있는 보호 매도를 먼저 풀고 팝니다. 남는 수량에는 다시 겁니다.</Text>
          {view.protective_open && <Banner status="warning" title="발동된 보호 매도 주문이 열려 있습니다. 먼저 미체결 주문에서 취소해야 팔 수 있습니다." />}
        </>
      )}
      {err && <Banner role="alert" status="error" title={err} />}
      {live && <input type="password" inputMode="numeric" maxLength={6} autoComplete="off" value={pin}
        onChange={(e) => setPin(e.target.value.replace(/\D/g, ''))} aria-label="PIN 6자리" placeholder="PIN 6자리"
        style={{ padding: '10px 12px', fontSize: 16, borderRadius: 8, border: '1px solid #d1d5db' }} />}
      <Stack direction="horizontal" gap={2}>
        <Button label={`${live ? '실전' : '모의'} ${SIDE[o.side]} 보내기`} type="submit" variant={buy ? 'primary' : 'destructive'} isLoading={busy} isDisabled={!buy && !!view.protective_open} />
        <Button label="돌아가기" type="button" variant="ghost" onClick={onBack} />
      </Stack>
    </Stack></form></div>
  )
}
