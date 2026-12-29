import { goto } from '../base'
import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { getJson, type V } from '../api'
import { DOWN, UP, fx, pct, shares, signedWon, tone, won } from '../format'
import LineChart from './LineChart'
import ModeBadge from '../ModeBadge'
import { useMode } from '../mode'

const KIND: Record<string, string> = { KR: '국내', US: '미국' }
const price = (n: number | null | undefined, cur: string) =>
  n == null ? '–' : cur === 'USD' ? `$${n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 3 })}` : won(n)
const kst = (iso: string, full = true) => (full ? iso.slice(0, 19).replace('T', ' ') : iso.slice(5, 16).replace('T', ' '))

/** The real Toss account, view only: the four figures, holdings, today's fills, value history. */
export default function Real({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [d, setD] = useState<V>(null)
  const [failed, setFailed] = useState(false)
  const live = useMode() === 'live'
  useEffect(() => {
    if (state !== 'ready') return
    const load = () => getJson<V>('/api/home')
      .then((x) => { if (x === null) goto('/login'); else { setD(x); setFailed(false) } })
      .catch(() => setFailed(true))
    load()
    const t = window.setInterval(load, 60_000)
    return () => window.clearInterval(t)
  }, [state])

  if (state === 'error' || failed) return <Stack className="pg"><Heading level={1}>내 계좌</Heading><Banner role="alert" status="error" title="서버에 연결하지 못했습니다" /></Stack>
  if (!d) return <Stack className="pg"><Heading level={1}>내 계좌</Heading><Text color="secondary">불러오는 중입니다</Text></Stack>

  const s = d.snapshot, c = d.cards
  const up = (n: number | null | undefined) => (n == null || n === 0 ? '' : n > 0 ? 'up' : 'down')
  return (
    <Stack gap={6} className="pg">
      <Stack gap={1}>
        <ModeBadge kind="live-view" />
        <Heading level={1}>내 계좌</Heading>
        <Text type="supporting" color="secondary">{live ? '토스증권 실계좌 · 이 화면은 보기만 합니다(주문은 "실전 주문"에서 합니다)' : '토스증권 실계좌 · 보기만 합니다(주문은 모의 계좌에서만 합니다)'}</Text>
      </Stack>
      {s === null && (d.loading
        ? <Banner status="info" title="아직 계좌 정보를 불러오는 중입니다" />
        : <Banner role="alert" status="error" title={`계좌 정보를 가져오지 못했습니다: ${d.reason}`} />)}
      {s && d.reason && <Banner status="warning" title={`새 데이터를 가져오지 못했습니다: ${d.reason}. 아래는 ${kst(s.taken_at)} 기준 데이터입니다.`} />}
      {s && !d.reason && d.old && <Banner status="info" title={`${kst(s.taken_at)} 기준 데이터입니다. 새 데이터를 불러오는 중입니다.`} />}
      {s && s.problems.length > 0 && <Banner status="warning" title="일부 정보를 가져오지 못했습니다" description={s.problems.join(' / ')} />}

      <div className="hero">
        <div>
          <div className="label">총 평가금액</div>
          <div className="big">{s ? won(s.total_krw) : '–'}</div>
          <div className={`delta ${up(s?.day_pnl_krw)}`}>{s ? `오늘 ${signedWon(s.day_pnl_krw)}` : '확인 불가'}</div>
        </div>
        <div className="side">
          <div><span className="label">현금(매수 가능)</span><b>{s ? won(s.cash_krw) : '–'}</b></div>
          <div><span className="label">평가손익</span><b className={up(c?.pnl)}>{c ? `${signedWon(c.pnl)} (${pct(c.pnl_rate)})` : '–'}</b></div>
          <div><span className="label">매입금액</span><b>{c ? won(c.bought) : '–'}</b></div>
        </div>
      </div>

      <Stack gap={3} className="panel">
        <Heading level={2}>보유 종목{s?.holdings.length ? ` ${s.holdings.length}` : ''}</Heading>
        <Table data={s?.holdings ?? []} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">{s ? '보유 종목이 없습니다' : '확인 불가'}</Text>}
          columns={[
            { key: 'n', header: '종목', renderCell: (h: V) => <Text weight="semibold">{h.name} <Text color="secondary">{h.symbol} · {KIND[h.market] ?? h.market}</Text></Text> },
            { key: 'q', header: '보유', align: 'end', renderCell: (h: V) => <Text>{shares(h.quantity)}</Text> },
            { key: 'a', header: '평균 단가', align: 'end', renderCell: (h: V) => <Text>{price(h.avg_price, h.currency)}</Text> },
            { key: 'p', header: '현재가', align: 'end', renderCell: (h: V) => <Text>{price(h.last_price, h.currency)}</Text> },
            { key: 'v', header: '평가금액', align: 'end', renderCell: (h: V) => <Text>{won(h.value_krw)}</Text> },
            { key: 'l', header: '평가손익', align: 'end', renderCell: (h: V) => <span style={{ color: tone(h.pnl_krw) }}>{signedWon(h.pnl_krw)} ({pct(h.pnl_rate)})</span> },
          ]} />
        {s?.usd_krw != null && <Text type="supporting" color="secondary">달러 금액은 1달러당 {fx(s.usd_krw)}원으로 환산했습니다.</Text>}
      </Stack>

      <Stack gap={3} className="panel">
        <Heading level={2}>오늘 체결</Heading>
        {s === null || s.fills === null ? <Text color="secondary">확인 불가</Text> : (
          <Table data={s.fills.map((f: V, i: number) => ({ ...f, id: String(i) }))} idKey="id" density="compact"
            emptyState={<Text color="secondary">이날 주문한 것 중 체결된 내역이 없습니다</Text>}
            columns={[
              { key: 'n', header: '종목', renderCell: (f: V) => <Text>{f.name}</Text> },
              { key: 's', header: '구분', renderCell: (f: V) => <span style={{ color: f.side === 'BUY' ? UP : DOWN }}>{f.side === 'BUY' ? '매수' : '매도'}</span> },
              { key: 'q', header: '수량', align: 'end', renderCell: (f: V) => <Text>{shares(f.quantity)}</Text> },
              { key: 'p', header: '평균 체결가', align: 'end', renderCell: (f: V) => <Text>{price(f.avg_price, f.currency)}</Text> },
              { key: 't', header: '체결', align: 'end', renderCell: (f: V) => <Text>{kst(f.filled_at, false)}</Text> },
            ]} />
        )}
      </Stack>

      <div className="panel">
        <Stack gap={3}>
          <Heading level={2}>평가금액 추이 (입출금 포함)</Heading>
          {(d.history ?? []).length >= 2
            ? <LineChart mode="krw" series={[{ key: 'real', label: '평가금액', color: '#14213d', points: d.history }]} />
            : <Text color="secondary">기록이 이틀 이상 쌓이면 그래프가 표시됩니다.</Text>}
        </Stack>
      </div>
      <Text type="supporting" color="secondary">
        갱신 {s ? kst(s.taken_at).slice(11) : '–'} · 60초마다 자동으로 갱신합니다 · 수익을 보장하지 않는 도구입니다
      </Text>
    </Stack>
  )
}
