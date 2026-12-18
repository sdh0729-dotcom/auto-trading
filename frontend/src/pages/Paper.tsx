import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Card } from '@astryxdesign/core/Card'
import { Grid } from '@astryxdesign/core/Grid'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { emergencyStop, getPaper, type PaperData } from '../api'
import { DOWN, UP, pct, signedWon, tone, won } from '../format'

const SIDE = { BUY: ['매수', UP], SELL: ['매도', DOWN] } as const
const stateText = (h: NonNullable<PaperData['holdings']>[number]) =>
  h.status === 'protected' ? `보호 중 · 익절 ${won(h.take)} / 손절 ${won(h.stop)}`
  : h.status === 'stop_unfilled' ? '손절 주문 미체결 (먼저 손절 주문을 취소해야 팔 수 있습니다)'
  : h.status === 'exiting' ? '보호 매도 진행 중'
  : h.status === 'partially_protected' ? `일부만 보호됨 · 익절 ${won(h.take)} / 손절 ${won(h.stop)}`
  : `보호 없음${h.label && h.status !== 'unprotected' ? ` · ${h.label}` : ''}`

function Kpi({ label, value, color, sub }: { label: string; value: string; color?: string; sub?: string }) {
  return (
    <Card><Stack gap={1}>
      <Text type="supporting" color="secondary">{label}</Text>
      <Text size="2xl" weight="bold"><span style={{ color }}>{value}</span></Text>
      {sub && <Text type="supporting" color="secondary">{sub}</Text>}
    </Stack></Card>
  )
}

export default function Paper({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [d, setD] = useState<PaperData | null>(null)
  const [failed, setFailed] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [done, setDone] = useState<{ ok: boolean; message: string } | null>(null)

  const load = () => getPaper()
    .then((x) => { if (x === null) window.location.assign('/login'); else { setD(x); setFailed(false) } })
    .catch(() => setFailed(true))
  useEffect(() => {
    if (state !== 'ready') return
    load()
    const t = window.setInterval(load, 30_000)
    return () => window.clearInterval(t)
  }, [state])

  const stop = async () => {
    setBusy(true)
    setDone(await emergencyStop())
    setBusy(false); setConfirming(false); load()
  }

  if (state === 'error' || failed) return <Stack padding={6}><Heading level={1}>모의 계좌</Heading><Text color="secondary">서버에 연결하지 못했습니다. 잠시 뒤 다시 열어 주십시오.</Text></Stack>
  if (!d) return <Stack padding={6}><Heading level={1}>모의 계좌</Heading><Text color="secondary">불러오는 중입니다</Text></Stack>
  const s = d.summary

  return (
    <Stack padding={6} gap={5}>
      <Stack direction="horizontal" justify="between" align="center" gap={3}>
        <Stack gap={1}>
          <Heading level={1}>모의 계좌</Heading>
          <Text type="supporting" color="secondary">가상 돈입니다. 실제 주문이 아닙니다.</Text>
        </Stack>
        {!d.stop && !confirming && <Button label="비상 정지" variant="destructive" onClick={() => setConfirming(true)} />}
      </Stack>

      {confirming && (
        <Banner status="warning" title="비상 정지를 켤까요?"
          description="새 매수를 모두 막고 미체결 매수를 취소하며 AI 계좌 매수도 끕니다. 보호 매도(손절·익절)는 남습니다. 해제는 Mac에서 `uv run lab app resume`로만 합니다."
          endContent={<Stack direction="horizontal" gap={2}>
            <Button label="비상 정지 켜기" variant="destructive" isLoading={busy} onClick={stop} />
            <Button label="취소" variant="ghost" onClick={() => setConfirming(false)} />
          </Stack>} />
      )}
      {done && <Banner status={done.ok ? 'success' : 'error'} title={done.message} isDismissable onDismiss={() => setDone(null)} />}
      {d.stop && <Banner status="error" title={`비상 정지 중: ${d.stop.reason}`}
        description="새 매수를 막았습니다. 보호 매도(손절·익절)는 남아 있습니다. 해제는 Mac에서 uv run lab app resume 로 합니다." />}
      {d.note && <Banner status="error" title={d.note} description="모의 주문을 받을 수 없습니다." />}
      {d.ledger_error && <Banner status="error" title={d.ledger_error} />}
      {d.alerts.length > 0 && <Banner status="warning" title="확인이 필요합니다" description={d.alerts.join(' / ')} />}
      {d.questions.map((q) => (
        <Banner key={q.symbol} status="warning" title={`지금 팔까요? ${q.name}`} description={q.text}
          endContent={<Button label="이전 화면에서 답하기" onClick={() => window.location.assign('/paper')} />} />
      ))}
      {d.buying && <Text type="supporting" color="secondary">자동 매수 켜짐</Text>}

      {s && (
        <Grid columns={{ minWidth: 150, max: 4 }} gap={4}>
          <Kpi label="평가금액" value={won(s.value)} />
          <Kpi label="예수금" value={won(s.cash)} />
          <Kpi label="평가손익" value={signedWon(s.open_pnl)} color={tone(s.open_pnl)} sub={pct(s.open_rate)} />
          <Kpi label="오늘 손익" value={signedWon(s.pnl)} color={tone(s.pnl)} />
        </Grid>
      )}

      <Stack gap={2}>
        <Heading level={2}>보유 종목{d.holdings ? ` (${d.holdings.length})` : ''}</Heading>
        <Table data={d.holdings ?? []} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">{d.holdings === null ? '확인 불가' : '보유 종목이 없습니다'}</Text>}
          columns={[
            { key: 'n', header: '종목', renderCell: (h) => <a href={`/app/stocks/${h.symbol}`}>{h.name}</a> },
            { key: 'q', header: '보유', align: 'end', renderCell: (h) => <Text>{h.quantity.toLocaleString('ko-KR')}주</Text> },
            { key: 'v', header: '평가금액', align: 'end', renderCell: (h) => <Text>{won(h.value)}</Text> },
            { key: 'p', header: '평가손익', align: 'end', renderCell: (h) => <span style={{ color: tone(h.pnl) }}>{signedWon(h.pnl)} {h.pnl_rate != null && `(${pct(h.pnl_rate)})`}</span> },
            { key: 's', header: '상태', renderCell: (h) => <Text color={h.status === 'protected' ? 'secondary' : 'primary'}>{stateText(h)}{h.auto ? ' · 자동 매도 켜짐' : ''}</Text> },
          ]} />
        <Text type="supporting" color="secondary">팔기·취소 등 주문은 아래 "주문과 자동 매매" 화면에서 합니다(확인 절차는 그대로입니다).</Text>
      </Stack>

      <Stack gap={2}>
        <Heading level={2}>미체결 주문{d.pending ? ` (${d.pending.length})` : ''}</Heading>
        <Table data={d.pending ?? []} idKey="id" density="compact"
          emptyState={<Text color="secondary">미체결 주문이 없습니다</Text>}
          columns={[
            { key: 'n', header: '종목', renderCell: (o) => <Text>{o.name}{o.protective ? ' (보호 주문)' : ''}</Text> },
            { key: 'd', header: '구분', renderCell: (o) => <span style={{ color: SIDE[o.side][1] }}>{SIDE[o.side][0]}</span> },
            { key: 'q', header: '남은 수량', align: 'end', renderCell: (o) => <Text>{o.remaining}/{o.quantity}</Text> },
            { key: 'p', header: '가격', align: 'end', renderCell: (o) => <Text>{o.price == null ? '시장가' : won(o.price)}</Text> },
          ]} />
      </Stack>

      {d.portfolio && d.holdings && d.holdings.length > 0 && (
        <Stack gap={2}>
          <Heading level={2}>포트폴리오 평가</Heading>
          <Text>총 평가손익(가격 기준) <span style={{ color: tone(d.portfolio.total_pnl) }}>{signedWon(d.portfolio.total_pnl)} {d.portfolio.total_rate != null && `(${pct(d.portfolio.total_rate)})`}</span></Text>
          <Text color="secondary">업종 비중: {d.portfolio.sectors.map((x) => `${x.name} ${x.weight}%`).join(' · ')} · 현금 {d.portfolio.cash_weight}%</Text>
          {d.portfolio.warnings.map((w) => <Banner key={w} status="warning" title={w} />)}
        </Stack>
      )}

      <Stack gap={2}>
        <Heading level={2}>오늘 모의 체결</Heading>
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
        <Stack gap={2}>
          <Heading level={2}>한도 사용</Heading>
          {d.usage.error ? <Banner status="error" title={d.usage.error} /> : d.usage.limits && (
            <Table data={[
              { k: 'a', label: '총 투입', now: won(d.usage.invested), max: won(d.usage.limits.total_invested) },
              { k: 'b', label: '오늘 매수', now: won(d.usage.bought), max: won(d.usage.limits.daily_buys) },
              { k: 'c', label: '보유 종목', now: `${d.usage.positions}종목`, max: `${d.usage.limits.max_positions}종목` },
              { k: 'd', label: '오늘 손실', now: won(d.usage.loss), max: won(d.usage.limits.daily_loss) },
              { k: 'e', label: '1회 매수', now: '–', max: `${won(d.usage.limits.per_order)}까지` },
            ]} idKey="k" density="compact" columns={[
              { key: 'l', header: '한도', renderCell: (r) => <Text>{r.label}</Text> },
              { key: 'n', header: '지금', align: 'end', renderCell: (r) => <Text>{r.now}</Text> },
              { key: 'm', header: '한도', align: 'end', renderCell: (r) => <Text>{r.max}</Text> },
            ]} />
          )}
          <Text type="supporting" color="secondary">총 투입과 오늘 매수에는 미체결 매수가 들어 있습니다.</Text>
        </Stack>
      )}

      <Card>
        <Stack gap={2}>
          <Heading level={3}>주문과 자동 매매</Heading>
          <Text color="secondary">주문하기, 지금 팔기, 미체결 취소, 자동 매수·매도 설정은 확인 절차(검토 → 확인 → 결과)와 한도가 그대로인 이전 화면에서 합니다.</Text>
          <Stack direction="horizontal" gap={2} wrap="wrap">
            <Button label="주문하기" variant="primary" onClick={() => window.location.assign('/orders')} />
            <Button label="자동 매매 설정" onClick={() => window.location.assign('/auto')} />
            <Button label="이전 모의 화면" variant="ghost" onClick={() => window.location.assign('/paper')} />
          </Stack>
        </Stack>
      </Card>
    </Stack>
  )
}
