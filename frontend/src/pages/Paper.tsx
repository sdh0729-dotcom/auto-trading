import { goto } from '../base'
import { useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import Table from '../DataTable'
import { Text } from '@astryxdesign/core/Text'
import { apiPost, emergencyStop, getPaper, toApp, type PaperData, type Review, type ReviewAnswer } from '../api'
import Confirm from './Confirm'
import { DOWN, UP, pct, shares, signedWon, tone, won } from '../format'
import ModeBadge from '../ModeBadge'
import PageState, { RefreshBar } from '../PageState'
import { usePollingJson } from '../usePolling'
import { useMode } from '../mode'

const SIDE = { BUY: ['매수', UP], SELL: ['매도', DOWN] } as const
const stateText = (h: NonNullable<PaperData['holdings']>[number]) =>
  h.status === 'protected' ? `보호 중 · 익절 ${won(h.take)} / 손절 ${won(h.stop)}`
  : h.status === 'stop_unfilled' ? '손절 주문 미체결 (먼저 손절 주문을 취소해야 팔 수 있습니다)'
  : h.status === 'exiting' ? '보호 매도 진행 중'
  : h.status === 'partially_protected' ? `일부만 보호됨 · 익절 ${won(h.take)} / 손절 ${won(h.stop)}`
  : `보호 없음${h.label && h.status !== 'unprotected' ? ` · ${h.label}` : ''}`

/** A thin bar: `ratio` 0..1 of a limit (amber from 80%, red when full). */
function Bar({ ratio, label }: { ratio: number | null; label: string }) {
  if (ratio == null || !Number.isFinite(ratio)) return null
  const r = Math.max(0, Math.min(1, ratio))
  return <div className={`bar ${r >= 1 ? 'is-full' : r >= 0.8 ? 'is-warn' : ''}`} role="progressbar" aria-label={label}
    aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(r * 100)}><i style={{ width: `${r * 100}%` }} /></div>
}
const ratio = (now: number | null | undefined, max: number | undefined) => now == null || !max ? null : now / max

function Kpi({ label, value, color, sub }: { label: string; value: string; color?: string; sub?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ color }}>{value}</div>
      {sub && <div className="kpi-sub" style={{ color }}>{sub}</div>}
    </div>
  )
}

export default function Paper({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const isLive = useMode() === 'live'
  const title = isLive ? '실전 주문' : '모의 계좌'
  const resume = isLive ? '해제는 "실전 설정"에서 PIN으로 합니다.' : '해제는 Mac에서 `uv run lab app resume`로만 합니다.'
  const { data: d, failed, reload: load, updatedAt, refreshing } = usePollingJson<PaperData>(getPaper, 30_000, state === 'ready')
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [done, setDone] = useState<{ ok: boolean; message: string } | null>(null)
  const [review, setReview] = useState<Review | null>(null)
  const [actionErr, setActionErr] = useState<string | null>(null)
  const [acting, setActing] = useState(false)
  // one dangerous action at a time: a second press while one is in flight is ignored
  const once = async (fn: () => Promise<void>) => {
    if (acting) return
    setActing(true); setActionErr(null)
    try { await fn() } catch { setActionErr('서버에 연결하지 못했습니다. 처리됐는지 화면을 새로 고쳐 확인해 주십시오') } finally { setActing(false) }
  }

  const stop = async () => {
    if (busy) return
    setBusy(true)
    try { setDone(await emergencyStop()) } catch { setDone({ ok: false, message: '서버에 연결하지 못했습니다. 비상 정지 상태를 확인해 주십시오' }) }
    setBusy(false); setConfirming(false); load()
  }

  // a one-time review of a sale (kept on the server until confirmed); nothing is sent here
  const askSell = (kind: 'sell_now' | 'answer', symbol: string) => once(async () => {
    const r = await apiPost<ReviewAnswer>('/api/orders/review', { kind, symbol })
    if (r.body?.kind === 'order') setReview(r.body); else setActionErr(r.body?.error ?? '확인 화면을 만들지 못했습니다')
  })
  const keep = (symbol: string) => once(async () => {
    const r = await apiPost('/api/paper/answer', { symbol })
    if (r.body?.redirect) goto(toApp(r.body.redirect)); else setActionErr('처리하지 못했습니다')
  })
  const cancelOrder = (id: string) => once(async () => {
    const r = await apiPost<ReviewAnswer>('/api/orders/cancel', { order_id: id })
    if (r.body?.redirect) goto(toApp(r.body.redirect))
    else if (r.body?.kind === 'cancel') setReview(r.body)
    else setActionErr(r.body?.error ?? '취소하지 못했습니다')
  })

  if (review) return <Stack className="pg" gap={4}><Heading level={1}>{title}</Heading><Confirm view={review} onBack={() => setReview(null)} /></Stack>
  if (state === 'error' || failed || !d) return <PageState title={title} state={state} failed={failed} onRetry={load} />
  const s = d.summary

  return (
    <Stack className="pg" gap={5}>
      <Stack direction="horizontal" justify="between" align="center" gap={3}>
        <Stack gap={1}>
          <ModeBadge kind={isLive ? 'live-order' : 'paper-mine'} />
          <Heading level={1}>{title}</Heading>
          <Text type="supporting" color="secondary">{isLive ? '실제 돈으로 주문하는 화면입니다. 주문은 PIN이 필요합니다.' : '가상 돈입니다. 실제 주문이 아닙니다.'}</Text>
          <RefreshBar updatedAt={updatedAt} onRefresh={load} busy={refreshing} />
        </Stack>
        {!d.stop && !confirming && <Button label="비상 정지" variant="destructive" onClick={() => setConfirming(true)} />}
      </Stack>

      {confirming && (
        <Banner status="warning" title="비상 정지를 켤까요?"
          description={`새 매수를 모두 막고 미체결 매수를 취소${isLive ? '합니다' : '하며 AI 계좌 매수도 끕니다'}. 보호 매도(손절·익절)는 남습니다. ${resume}`}
          endContent={<Stack direction="horizontal" gap={2}>
            <Button label="비상 정지 켜기" variant="destructive" isLoading={busy} onClick={stop} />
            <Button label="취소" variant="ghost" onClick={() => setConfirming(false)} />
          </Stack>} />
      )}
      {done && <Banner role={done.ok ? 'status' : 'alert'} status={done.ok ? 'success' : 'error'} title={done.message} isDismissable onDismiss={() => setDone(null)} />}
      {d.stop && <Banner role="alert" status="error" title={`비상 정지 중: ${d.stop.reason}`}
        description={`새 매수를 막았습니다. 보호 매도(손절·익절)는 남아 있습니다. ${isLive ? resume : '해제는 Mac에서 uv run lab app resume 로 합니다.'}`} />}
      {d.note && <Banner role="alert" status="error" title={d.note} description={isLive ? '주문을 받을 수 없습니다.' : '모의 주문을 받을 수 없습니다.'} />}
      {d.ledger_error && <Banner role="alert" status="error" title={d.ledger_error} />}
      {d.alerts.length > 0 && <Banner status="warning" title="확인이 필요합니다" description={d.alerts.join(' / ')} />}
      {d.questions.map((q) => (
        <Banner key={q.symbol} status="warning" title={`지금 팔까요? ${q.name}`} description={q.text}
          endContent={<Stack direction="horizontal" gap={2}>
            <Button label="지금 팔기" variant="destructive" isDisabled={acting} onClick={() => askSell('answer', q.symbol)} />
            <Button label="팔지 않기" isDisabled={acting} onClick={() => keep(q.symbol)} />
          </Stack>} />
      ))}
      {actionErr && <Banner role="alert" status="error" title={actionErr} isDismissable onDismiss={() => setActionErr(null)} />}
      {d.buying && <Text type="supporting" color="secondary">자동 매수 켜짐</Text>}

      {s && (
        <div className="kpis">
          <Kpi label="평가금액" value={won(s.value)} />
          <Kpi label="예수금" value={won(s.cash)} />
          <Kpi label="평가손익" value={signedWon(s.open_pnl)} color={tone(s.open_pnl)} sub={pct(s.open_rate)} />
          <Kpi label="오늘 손익" value={signedWon(s.pnl)} color={tone(s.pnl)} />
        </div>
      )}

      <Stack gap={2} className="panel">
        <Heading level={2}>보유 종목{d.holdings ? ` (${d.holdings.length})` : ''}</Heading>
        <Table data={d.holdings ?? []} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">{d.holdings === null ? '확인 불가' : '보유 종목이 없습니다'}</Text>}
          columns={[
            { key: 'n', header: '종목', renderCell: (h) => <a href={`/app/stocks/${h.symbol}`}>{h.name}</a> },
            { key: 'q', header: '보유', align: 'end', renderCell: (h) => <Text>{shares(h.quantity)}</Text> },
            { key: 'v', header: '평가금액', align: 'end', renderCell: (h) => <Text>{won(h.value)}</Text> },
            { key: 'p', header: '평가손익', align: 'end', renderCell: (h) => <span style={{ color: tone(h.pnl) }}>{signedWon(h.pnl)} {h.pnl_rate != null && `(${pct(h.pnl_rate)})`}</span> },
            { key: 's', header: '상태', renderCell: (h) => <Text color={h.status === 'protected' ? 'secondary' : 'primary'}>{stateText(h)}{h.auto ? ' · 자동 매도 켜짐' : ''}</Text> },
            { key: 'a', header: '', align: 'end', renderCell: (h) => !d.live ? null : <Stack direction="horizontal" gap={1} justify="end">
              {h.sellable > 0 && !['stop_unfilled', 'exiting'].includes(h.status) && <Button label="매도" size="sm" variant="ghost" isDisabled={acting} onClick={() => goto(`/app/orders?symbol=${h.symbol}&side=SELL`)} />}
              {h.can_sell && <Button label="지금 팔기" size="sm" variant="destructive" isDisabled={acting} onClick={() => askSell('sell_now', h.symbol)} />}
            </Stack> },
          ]} />
        <Text type="supporting" color="secondary">팔기는 먼저 확인 화면이 나오고 한 번 더 눌러야 보내집니다. 일반 미체결 주문의 취소는 바로 처리되고, 보호 주문(손절·익절)의 취소만 확인 화면을 거칩니다.</Text>
      </Stack>

      <Stack gap={2} className="panel">
        <Heading level={2}>미체결 주문{d.pending ? ` (${d.pending.length})` : ''}</Heading>
        <Table data={d.pending ?? []} idKey="id" density="compact"
          emptyState={<Text color="secondary">미체결 주문이 없습니다</Text>}
          columns={[
            { key: 'n', header: '종목', renderCell: (o) => <Text>{o.name}{o.protective ? ' (보호 주문)' : ''}</Text> },
            { key: 'd', header: '구분', renderCell: (o) => <span style={{ color: SIDE[o.side][1] }}>{SIDE[o.side][0]}</span> },
            { key: 'q', header: '남은 수량', align: 'end', renderCell: (o) => <Text>{o.remaining}/{o.quantity}</Text> },
            { key: 'p', header: '가격', align: 'end', renderCell: (o) => <Text>{o.price == null ? '시장가' : won(o.price)}</Text> },
            { key: 'a', header: '', align: 'end', renderCell: (o) => d.live ? <Button label="주문 취소" size="sm" isDisabled={acting} onClick={() => cancelOrder(o.id)} /> : null },
          ]} />
      </Stack>

      {d.portfolio && d.holdings && d.holdings.length > 0 && (
        <Stack gap={2} className="panel">
          <Heading level={2}>포트폴리오 평가</Heading>
          <Text>총 평가손익(가격 기준) <span style={{ color: tone(d.portfolio.total_pnl) }}>{signedWon(d.portfolio.total_pnl)} {d.portfolio.total_rate != null && `(${pct(d.portfolio.total_rate)})`}</span></Text>
          <Heading level={3}>업종 비중</Heading>
          {[...d.portfolio.sectors, { name: '현금', weight: d.portfolio.cash_weight }].map((x) => (
            <div key={x.name}><Stack direction="horizontal" justify="between"><Text>{x.name}</Text><Text color="secondary">{x.weight}%</Text></Stack>
              <Bar ratio={x.weight / 100} label={`${x.name} 비중`} /></div>
          ))}
          {d.portfolio.rows.length > 0 && <>
            <Heading level={3}>종목 비중</Heading>
            {d.portfolio.rows.map((x) => (
              <div key={x.symbol}><Stack direction="horizontal" justify="between"><Text>{x.name} <Text color="secondary">{x.sector}</Text></Text>
                <Text color="secondary">{x.weight}%{x.rate != null ? ` · 수익률 ${pct(x.rate)}` : ''}</Text></Stack>
                <Bar ratio={x.weight / 100} label={`${x.name} 비중`} /></div>
            ))}</>}
          {d.portfolio.warnings.map((w) => <Banner key={w} status="warning" title={w} />)}
        </Stack>
      )}

      <Stack gap={2} className="panel">
        <Heading level={2}>{isLive ? '오늘 체결' : '오늘 모의 체결'}</Heading>
        <Table data={(d.fills ?? []).map((f, i) => ({ ...f, id: String(i) }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">오늘 체결된 내역이 없습니다</Text>}
          columns={[
            { key: 't', header: '시각', renderCell: (f) => <Text>{f.at.slice(11, 19)}</Text> },
            { key: 'n', header: '종목', renderCell: (f) => <Text>{f.name}</Text> },
            { key: 'd', header: '구분', renderCell: (f) => <span style={{ color: SIDE[f.side][1] }}>{SIDE[f.side][0]}</span> },
            { key: 'q', header: '수량', align: 'end', renderCell: (f) => <Text>{f.quantity}</Text> },
            { key: 'p', header: '가격', align: 'end', renderCell: (f) => <Text>{won(f.price)}</Text> },
            { key: 'c', header: '비용', align: 'end', renderCell: (f) => <Text>{won(f.costs)}</Text> },
          ]} />
      </Stack>

      {d.usage && (
        <Stack gap={2} className="panel">
          <Heading level={2}>한도 사용</Heading>
          {d.usage.error ? <Banner role="alert" status="error" title={d.usage.error} /> : d.usage.limits && (
            <Table data={[
              { k: 'a', label: '총 투입', now: won(d.usage.invested), max: won(d.usage.limits.total_invested), use: ratio(d.usage.invested, d.usage.limits.total_invested) },
              { k: 'b', label: '오늘 매수', now: won(d.usage.bought), max: won(d.usage.limits.daily_buys), use: ratio(d.usage.bought, d.usage.limits.daily_buys) },
              { k: 'c', label: '보유 종목', now: `${d.usage.positions}종목`, max: `${d.usage.limits.max_positions}종목`, use: ratio(d.usage.positions, d.usage.limits.max_positions) },
              { k: 'd', label: '오늘 손실', now: won(d.usage.loss), max: won(d.usage.limits.daily_loss), use: ratio(d.usage.loss, d.usage.limits.daily_loss) },
              { k: 'e', label: '1회 매수', now: '–', max: `${won(d.usage.limits.per_order)}까지`, use: null },
            ]} idKey="k" density="compact" columns={[
              { key: 'l', header: '항목', renderCell: (r) => <Text>{r.label}</Text> },
              { key: 'n', header: '지금', align: 'end', renderCell: (r) => <Text>{r.now}</Text> },
              { key: 'm', header: '한도', align: 'end', renderCell: (r) => <Text>{r.max}</Text> },
              { key: 'u', header: '사용률', renderCell: (r) => r.use == null ? null
                : <div style={{ minWidth: 110 }}><Text type="supporting" color="secondary">{Math.round(r.use * 100)}%</Text><Bar ratio={r.use} label={`${r.label} 한도 사용률`} /></div> },
            ]} />
          )}
          <Text type="supporting" color="secondary">총 투입과 오늘 매수에는 미체결 매수가 들어 있습니다.</Text>
        </Stack>
      )}

      <div className="panel">
        <Stack gap={2}>
          <Heading level={3}>주문과 자동 매매</Heading>
          <Text color="secondary">주문은 확인 화면(수수료·예상 금액·한도 확인)을 거쳐 한 번 더 눌러야 보내집니다.</Text>
          <Stack direction="horizontal" gap={2} wrap="wrap">
            <Button label="주문하기" variant="primary" onClick={() => goto('/app/orders')} />
            <Button label="자동 매매 설정" onClick={() => goto('/app/auto')} />
          </Stack>
        </Stack>
      </div>
    </Stack>
  )
}
