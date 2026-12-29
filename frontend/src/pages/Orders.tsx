import { goto, appPath } from '../base'
import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import Table from '../DataTable'
import { Text } from '@astryxdesign/core/Text'
import { apiGet, apiPost, type OrderResult, type OrdersData, type OrderStock, type ApiAnswer, type ReviewAnswer, type Review } from '../api'
import { DOWN, UP, pct, signedWon, tone, won } from '../format'
import Confirm from './Confirm'
import ModeBadge from '../ModeBadge'
import AmountInput from '../AmountInput'
import { KeyValueRow } from '../PageState'
import { useMode } from '../mode'

const field: React.CSSProperties = { padding: '10px 12px', fontSize: 16, width: '100%', boxSizing: 'border-box',
  border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }
const STATUS: Record<string, string> = { PENDING: '미체결', PARTIAL_FILLED: '일부 체결', FILLED: '체결', CANCELED: '취소', REJECTED: '거절' }
const SIDE: Record<string, string> = { BUY: '매수', SELL: '매도' }

const Fig = KeyValueRow

function Result({ handle }: { handle: string }) {
  const live = useMode() === 'live'
  const [v, setV] = useState<OrderResult | null>(null)
  useEffect(() => {
    let live = true, timer = 0
    const load = async () => {
      let r: Awaited<ReturnType<typeof apiGet<OrderResult>>>
      try { r = await apiGet<OrderResult>(`/api/orders/result/${encodeURIComponent(handle)}`) }
      catch { if (live) timer = window.setTimeout(load, 5000); return }   // network blip: keep looking
      if (!live) return
      setV(r.body)
      if (r.body?.refresh) timer = window.setTimeout(load, 3000)   // still running: look again
    }
    load()
    return () => { live = false; window.clearTimeout(timer) }
  }, [handle])
  if (!v) return <Text color="secondary">불러오는 중입니다</Text>
  if (!v.done && v.ok === undefined) return <Banner role="alert" status="error" title={v.error ?? '결과를 읽지 못했습니다. 미체결 주문과 보유 종목에서 확인해 주십시오'} />
  const d = v.done
  return (
    <div className="panel"><Stack gap={3}>
      <Heading level={2}>주문 결과</Heading>
      <Banner role={v.ok ? 'status' : 'alert'} status={v.ok ? 'success' : 'error'} title={v.text} />
      {d && (
        <>
          <Text weight="semibold">{v.stock_name} <Text color="secondary">{d.symbol}</Text></Text>
          <Fig label={`${SIDE[d.side]} ${d.quantity}주`}>{d.price == null ? '시장가' : `지정가 ${won(d.price)}`}</Fig>
          <Fig label="상태"><b>{STATUS[d.status] ?? d.status}</b></Fig>
          {d.filled_quantity ? <Fig label={`체결 ${d.filled_quantity}주`}>평균 {won(v.done_average)}</Fig> : null}
        </>
      )}
      <Stack direction="horizontal" gap={2}>
        <Button label={live ? '실전 주문 현황' : '모의 계좌'} variant="primary" onClick={() => goto('/app/paper')} />
        <Button label="주문 화면" onClick={() => goto('/app/orders')} />
      </Stack>
    </Stack></div>
  )
}

function Picker({ v, q, setQ }: { v: OrdersData; q: string; setQ: (s: string) => void }) {
  const [text, setText] = useState(q)
  return (
    <Stack gap={4} className="panel">
      <Heading level={2}>어떤 종목을 살까요?</Heading>
      {v.unknown_symbol && <Banner role="alert" status="error" title="종목을 찾을 수 없습니다. 이름이나 코드로 다시 찾아 주십시오" />}
      {v.stock?.delisted && <Banner role="alert" status="error" title="상장폐지된 종목은 주문할 수 없습니다" />}
      <form onSubmit={(e) => { e.preventDefault(); setQ(text.trim()) }}>
        <Stack direction="horizontal" gap={2}>
          <input style={{ ...field, flex: 1 }} value={text} onChange={(e) => setText(e.target.value)} maxLength={20}
            placeholder="종목 이름 또는 코드 (예: 삼성전자)" aria-label="종목 이름 또는 코드" autoComplete="off" />
          <Button label="찾기" type="submit" variant="primary" />
        </Stack>
      </form>
      {q && (
        <Table data={v.found ?? []} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">{v.found === null ? '확인 불가: 종목 목록을 읽지 못했습니다' : '검색 결과가 없습니다'}</Text>}
          columns={[{ key: 'n', header: '종목', renderCell: (s) => <a href={`/app/orders?symbol=${s.symbol}`}>{s.name}</a> },
                    { key: 'c', header: '코드', renderCell: (s) => <Text color="secondary">{s.symbol}</Text> }]} />
      )}
      {v.held.length > 0 && (
        <Stack gap={2}><Heading level={3}>보유 종목</Heading>
          {v.held.map((s) => <Stack key={s.symbol} direction="horizontal" justify="between">
            <a href={`/app/orders?symbol=${s.symbol}`}>{s.name} <Text color="secondary">{s.symbol} · {s.qty}주</Text></a>
            <a href={`/app/orders?symbol=${s.symbol}&side=SELL`}>매도</a></Stack>)}
        </Stack>
      )}
      {v.wanted.length > 0 && (
        <Stack gap={2}><Heading level={3}>관심 바구니</Heading>
          {v.wanted.map((s) => <a key={s.symbol} href={`/app/orders?symbol=${s.symbol}`}>{s.name} <Text color="secondary">{s.symbol}</Text></a>)}
        </Stack>
      )}
    </Stack>
  )
}

function Form({ v, onReview }: { v: OrdersData; onReview: (r: ReviewAnswer) => void }) {
  const live = useMode() === 'live'
  const e = v.entered
  const m: Partial<NonNullable<OrdersData['market']>> = v.market ?? {}
  const [side, setSide] = useState<'BUY' | 'SELL'>(v.side)
  const [type, setType] = useState<'LIMIT' | 'MARKET'>(e.order_type ?? 'LIMIT')
  const digits = (x: unknown) => String(x ?? '').replace(/\D/g, '')
  const [price, setPrice] = useState('price' in e ? digits(e.price) : m.price ? String(m.price) : '')
  const [amount, setAmount] = useState<string>(digits(e.amount))
  const [qty, setQty] = useState(e.quantity ?? '')
  const [busy, setBusy] = useState(false)
  const tick = Number(v.tick) || 0
  const step = (d: number) => { const p = Number(price.replace(/,/g, '')) || m.price || 0; if (tick) setPrice(String(Math.max(tick, p + d * tick))) }
  const submit = async (ev: React.FormEvent) => {
    ev.preventDefault()
    if (busy) return
    setBusy(true)
    try {
      const r = await apiPost<ReviewAnswer>('/api/orders/review', {
        kind: 'order', symbol: v.stock?.symbol ?? '', side, order_type: type,
        price: type === 'LIMIT' ? price : '', amount, quantity: qty })
      onReview(r.body)
    } catch { onReview({ error: '서버에 연결하지 못했습니다. 다시 시도해 주십시오' }) }
    finally { setBusy(false) }
  }
  const hintText = v.hints.length ? `지금 사면: ${v.hints.map((h) => `${h.amount / 10000}만 원 → ${h.qty}주`).join(' · ')}`
    : m.price == null ? '금액별 수량은 현재가를 받으면 표시됩니다'
    : v.cash != null && v.cash < 100000 ? '예수금이 10만 원보다 적어 금액별 수량을 표시하지 않습니다' : '이 가격에서는 10만 원으로 1주도 살 수 없습니다'
  const radio = <K extends string>(name: string, val: K, cur: K, set: (s: K) => void, label: string) =>
    <label style={{ marginRight: 16 }}><input type="radio" name={name} checked={cur === val} onChange={() => set(val)} /> {label}</label>
  const sell = side === 'SELL'
  const fee = v.fee
  // live preview from what is typed: the unit price is the typed limit price (or the quote), the share count is typed
  // or what the amount buys. Only the commission rate comes from the server (no tax rate is sent), so only the amount
  // and the commission are shown here; the tax is on the confirm screen, where the server works it out.
  const unit = type === 'LIMIT' ? Number(price) || Number(m.price) || 0 : Number(m.price) || 0
  const nQty = Number(qty) || (!sell && unit > 0 && Number(amount) > 0 ? Math.floor(Number(amount) / (unit * (1 + fee))) : 0)
  const preview = fee > 0 && unit > 0 && nQty > 0 ? { qty: nQty, gross: unit * nQty, commission: Math.round(unit * nQty * fee) } : null
  const noSellable = !(Number(v.sellable) > 0)
  return (
    <div className="panel">
      <form onSubmit={submit}><Stack gap={3}>
        <Heading level={2}>{live ? '실전 주문' : '모의 주문'}</Heading>
        <div>{radio('side', 'BUY', side, setSide, '매수')}{radio('side', 'SELL', side, (s) => { setSide(s); setAmount('') }, '매도')}</div>
        <div>{radio('type', 'LIMIT', type, setType, '지정가')}{radio('type', 'MARKET', type, setType, '시장가')}</div>
        {type === 'LIMIT' && (
          <Stack gap={1}>
            <Text type="supporting" color="secondary">가격(원) · 비우면 현재가{tick ? ` · 호가 단위 ${tick}원` : ''}</Text>
            <Stack direction="horizontal" gap={2}>
              <Button label="−" type="button" onClick={() => step(-1)} />
              <div style={{ flex: 1 }}><AmountInput value={price} onChange={setPrice} label="가격" words={false} /></div>
              <Button label="＋" type="button" onClick={() => step(1)} />
            </Stack>
          </Stack>
        )}
        {!sell && (
          <Stack gap={1}>
            <Text type="supporting" color="secondary">금액(원) · 수량을 비우면 이 금액 안에서 살 수 있는 만큼 삽니다</Text>
            <AmountInput value={amount} onChange={(d) => { setAmount(d); if (d) setQty('') }} placeholder="예: 500,000" label="금액" />
            <Text type="supporting" color="secondary">{hintText}</Text>
            <Stack direction="horizontal" gap={2} wrap="wrap">
              {[['10만', '100000'], ['50만', '500000'], ['100만', '1000000']].map(([l, a]) =>
                <Button key={a} label={l} size="sm" type="button" onClick={() => { setAmount(a); setQty('') }} />)}
              <Button label="최대" size="sm" type="button" onClick={() => { setAmount(v.cash != null ? String(Math.floor(v.cash)) : ''); setQty('') }} />
            </Stack>
          </Stack>
        )}
        <Stack gap={1}>
          <Text type="supporting" color="secondary">수량(주){v.sellable ? ` · 매도 가능 ${v.sellable}주` : ''}</Text>
          <input style={field} inputMode="numeric" maxLength={6} value={qty} onChange={(ev) => { setQty(ev.target.value); if (ev.target.value) setAmount('') }} aria-label="수량" />
          {sell && <Stack direction="horizontal" gap={2} wrap="wrap"><Button label="전량" size="sm" type="button" isDisabled={noSellable} onClick={() => { setAmount(''); setQty(String(v.sellable)) }} />{noSellable && <Text type="supporting" color="secondary">매도할 수 있는 수량이 없습니다</Text>}</Stack>}
        </Stack>
        <Fig label="예수금"><b>{won(v.cash)}</b></Fig>
        {preview && (
          <div className="preview" aria-live="polite">
            <Fig label={sell ? '예상 매도 금액' : '예상 매수 금액'}><b>약 {won(preview.gross)}</b></Fig>
            <Fig label={`예상 수수료 (${(fee * 100).toFixed(3).replace(/\.?0+$/, '')}%)`}>약 {won(preview.commission)}</Fig>
            <Text type="supporting" color="secondary">{preview.qty.toLocaleString('ko-KR')}주 기준, 수수료만 반영한 값입니다. 세금과 슬리피지가 들어간 정확한 금액은 확인 화면에 나옵니다.</Text>
          </div>
        )}
        <Button label="주문 확인" type="submit" variant="primary" isLoading={busy} />
        <Text type="supporting" color="secondary">확인 화면에서 수수료와 예상 금액을 한 번 더 보고 주문합니다.</Text>
      </Stack></form>
    </div>
  )
}

function Quote({ v, stock }: { v: OrdersData; stock: OrderStock }) {
  const m: Partial<NonNullable<OrdersData['market']>> = v.market ?? {}
  return (
    <div className="panel"><Stack gap={2}>
      <Text weight="semibold" size="lg">{stock.name} <Text color="secondary">{stock.symbol}</Text></Text>
      <Text size="3xl" weight="bold">{m.price == null ? '현재가 확인 불가' : won(m.price)}</Text>
      <span style={{ color: tone(m.change) }}>전일 대비 {signedWon(m.change)} ({pct(m.rate)})</span>
      <Fig label="전일 종가">{won(m.prev_close)}</Fig><Fig label="시가">{won(m.open)}</Fig>
      <Fig label="고가" color={UP}>{won(m.high)}</Fig><Fig label="저가" color={DOWN}>{won(m.low)}</Fig>
      <Fig label="상한가">{won(m.upper)}</Fig><Fig label="하한가">{won(m.lower)}</Fig>
      <Fig label="거래량">{m.volume == null ? '확인 불가' : `${m.volume.toLocaleString('ko-KR')}주`}</Fig>
      {m.warnings === null ? <Text color="secondary">유의 종목 여부는 확인하지 못했습니다</Text>
        : m.warnings?.map((w: string) => <Banner key={w} status="warning" title={w} />)}
      <Text type="supporting" color="secondary"><a href={`/app/stocks/${stock.symbol}`}>종목 정보·공시</a> · <a href="/app/orders">다른 종목</a></Text>
      {v.holding && <>
        <Fig label={`내 보유 ${v.holding.qty}주`}>평균 {won(v.holding.avg)}</Fig>
        <Fig label="평가 손익(비용 반영)" color={tone(v.holding.pnl)}>{signedWon(v.holding.pnl)}</Fig></>}
    </Stack></div>
  )
}

export default function Orders({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const path = appPath()
  const handle = path.match(/^\/app\/orders\/result\/([^/]+)/)?.[1]
  const params = new URLSearchParams(window.location.search)
  const symbol = params.get('symbol') ?? '', side = params.get('side') ?? ''
  const [q, setQ] = useState(params.get('q') ?? '')
  const [v, setV] = useState<OrdersData | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [cancelErr, setCancelErr] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState(false)
  const [loadErr, setLoadErr] = useState(false)
  const [reviewErr, setReviewErr] = useState<string | null>(null)
  const live = useMode() === 'live'

  const load = () => apiGet<OrdersData>(`/api/orders?${new URLSearchParams({ symbol, side, q })}`).then((r) => { setV(r.body); setLoadErr(false) }).catch(() => setLoadErr(true))
  useEffect(() => { if (state === 'ready' && !handle) load() }, [state, symbol, side, q])

  // an error answer from /api/orders/review (no stock, no market) must not replace the page: show it and keep the form
  const onReview = (b: ReviewAnswer) => {
    if (b.kind === 'order') { setReviewErr(null); setReview(b) }
    // a refused review answers with the whole order page (stock, market, entered values): that replaces the view
    else if (b.kind === undefined && (b.stock || b.picker)) { setReviewErr(null); setV(b as OrdersData) }
    else setReviewErr(b.error ?? '주문을 확인하지 못했습니다. 입력한 값을 다시 확인해 주십시오')
  }
  const cancel = async (id: string) => {
    if (cancelling) return
    setCancelErr(null); setCancelling(true)
    let r: ApiAnswer<ReviewAnswer>
    try { r = await apiPost<ReviewAnswer>('/api/orders/cancel', { order_id: id }) }
    catch { setCancelling(false); setCancelErr('서버에 연결하지 못했습니다. 취소됐는지 미체결 주문을 새로 고쳐 확인해 주십시오'); return }
    setCancelling(false)
    if (r.body?.redirect) goto(`/app${r.body.redirect}`)
    else if (r.body?.kind === 'cancel') setReview(r.body)
    else setCancelErr(r.body?.error ?? '취소하지 못했습니다')
  }

  if (state !== 'ready') return <Stack className="pg"><Text color="secondary">{state === 'error' ? '서버에 연결하지 못했습니다.' : '확인하는 중입니다'}</Text></Stack>
  return (
    <Stack className="pg" gap={5}>
      <Stack gap={1}><ModeBadge kind={live ? 'live-order' : 'paper-mine'} /><Heading level={1}>{live ? '실전 주문' : '모의 주문'}</Heading></Stack>
      {handle ? <Result handle={handle} /> : !v ? (loadErr ? <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" endContent={<Button label="다시 시도" onClick={load} />} /> : <Text color="secondary">불러오는 중입니다</Text>) : (
        <>
          {v.stop && <Banner role="alert" status="error" title={`비상 정지 중: ${v.stop.reason}`} description={live ? '새 매수를 막았습니다. 해제는 "실전 설정"에서 PIN으로 합니다.' : '새 매수를 막았습니다. 해제는 Mac에서 uv run lab app resume 로만 합니다.'} />}
          {v.note && <Banner role="alert" status="error" title={v.note} description={live ? '주문을 받을 수 없습니다.' : '모의 주문을 받을 수 없습니다.'} />}
          {v.ledger_error && <Banner role="alert" status="error" title={v.ledger_error} />}
          {v.error && <Banner role="alert" status="error" title={v.error} />}
          {cancelErr && <Banner role="alert" status="error" title={cancelErr} />}
          {reviewErr && <Banner role="alert" status="error" title={reviewErr} isDismissable onDismiss={() => setReviewErr(null)} />}
          {review ? <Confirm view={review} onBack={() => setReview(null)} /> : v.picker ? <Picker v={v} q={q} setQ={setQ} /> : (
            <>
              {v.stock ? <Quote v={v} stock={v.stock} /> : <Banner role="alert" status="error" title="종목 정보를 읽지 못했습니다" endContent={<Button label="다시 시도" onClick={load} />} />}
              {v.stock && v.live ? <Form key={JSON.stringify(v.entered)} v={v} onReview={onReview} />
                : v.stock ? <Banner status="warning" title="지금은 주문을 받을 수 없습니다. 시세만 볼 수 있습니다." /> : null}
            </>
          )}
          {!review && (
            <Stack gap={2} className="panel">
              <Heading level={3}>미체결 주문</Heading>
              <Table data={v.pending ?? []} idKey="id" density="compact"
                emptyState={<Text color="secondary">{v.pending === null ? '확인 불가' : '미체결 주문이 없습니다'}</Text>}
                columns={[
                  { key: 'n', header: '종목', renderCell: (o) => <Text>{o.name}{o.protective ? ' (보호 주문)' : ''}</Text> },
                  { key: 'd', header: '구분', renderCell: (o) => <span style={{ color: o.side === 'BUY' ? UP : DOWN }}>{SIDE[o.side]}</span> },
                  { key: 'q', header: '남은', align: 'end', renderCell: (o) => <Text>{o.remaining}주</Text> },
                  { key: 'p', header: '가격', align: 'end', renderCell: (o) => <Text>{o.price == null ? '시장가' : won(o.price)}</Text> },
                  { key: 'a', header: '', align: 'end', renderCell: (o) => v.live ? <Button label="취소" size="sm" isDisabled={cancelling} onClick={() => cancel(o.id)} /> : null },
                ]} />
            </Stack>
          )}
        </>
      )}
    </Stack>
  )
}
