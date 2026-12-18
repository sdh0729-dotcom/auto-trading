import { useEffect, useMemo, useState } from 'react'
import { Badge } from '@astryxdesign/core/Badge'
import { Card } from '@astryxdesign/core/Card'
import { Grid } from '@astryxdesign/core/Grid'
import { Heading } from '@astryxdesign/core/Heading'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { getDashboard, type Account, type Dashboard as Data } from '../api'
import { pct, signedWon, tone, won } from '../format'
import LineChart from './LineChart'

const COLORS = ['#2563eb', '#16a34a', '#d97706', '#7c3aed', '#0891b2']
const PERIODS = [['7', '1주'], ['30', '1개월'], ['0', '전체']] as const

function Kpi({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <Card>
      <Stack gap={1}>
        <Text type="supporting" color="secondary">{label}</Text>
        <Text size="2xl" weight="bold"><span style={{ color }}>{value}</span></Text>
        {sub && <Text type="supporting" color="secondary">{sub}</Text>}
      </Stack>
    </Card>
  )
}

export default function Dashboard({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [data, setData] = useState<Data | null>(null)
  const [failed, setFailed] = useState(false)
  const [period, setPeriod] = useState('0')
  const [tab, setTab] = useState('ai1')

  useEffect(() => {
    if (state !== 'ready') return
    const load = () => getDashboard()
      .then((d) => { if (d === null) window.location.assign('/login'); else { setData(d); setFailed(false) } })
      .catch(() => setFailed(true))
    load()
    const t = window.setInterval(load, 60_000)
    return () => window.clearInterval(t)
  }, [state])

  const accounts = data?.accounts ?? []
  const series = useMemo(() => accounts.map((a, i) => {
    const n = Number(period)
    return { key: a.name, label: a.title.split(' ')[0], color: COLORS[i % COLORS.length],
             points: n > 0 ? a.curve.slice(-n) : a.curve }
  }).filter((s) => s.points.length > 0), [accounts, period])

  if (state === 'error' || failed) {
    return <Stack padding={6}><Heading level={1}>성적</Heading>
      <Text color="secondary">서버에 연결하지 못했습니다. 잠시 뒤 다시 열어 주십시오.</Text></Stack>
  }
  if (!data) {
    return <Stack padding={6}><Heading level={1}>성적</Heading><Text color="secondary">불러오는 중입니다</Text></Stack>
  }

  const started = accounts.filter((a) => a.curve.length > 0)
  const priced = accounts.every((a) => a.value != null)   // a missing quote must not look like a loss
  const total = accounts.reduce((s, a) => s + (a.value ?? 0), 0)
  const startTotal = data.start * accounts.length
  const todayPnl = started.reduce((s, a) => {
    const c = a.curve
    return c.length >= 2 ? s + (c[c.length - 1].v - c[c.length - 2].v) : s
  }, 0)
  const ranked = [...accounts].sort((a, b) => (b.rate ?? -9) - (a.rate ?? -9))
  const current: Account = accounts.find((a) => a.name === tab) ?? accounts[0]
  const problems = accounts.filter((a) => a.broken).length
  const missed = accounts.reduce((s, a) => s + a.missed.length, 0)
  const trades = accounts.flatMap((a) => a.trades.map((t) => ({ ...t, acct: a.title.split(' ')[0] })))
    .sort((a, b) => b.at.localeCompare(a.at)).slice(0, 12)
  const judged = Math.max(0, ...accounts.map((a) => a.sessions))

  return (
    <Stack padding={6} gap={6}>
      <Stack gap={1}>
        <Heading level={1}>성적</Heading>
        <Text type="supporting" color="secondary">
          AI 모의 계좌 {accounts.length}개 · 거래 {judged}일째 (판단은 {data.judge_after}거래일 이후) · 모의 돈이며 실제 주문이 아닙니다
        </Text>
      </Stack>

      <Grid columns={{ minWidth: 150, max: 4 }} gap={4}>
        <Kpi label="AI 총자산" value={priced ? won(total) : '–'}
             sub={priced ? `시작 ${won(startTotal)} · ${pct(total / startTotal - 1)}` : '현재가를 받지 못해 합계를 내지 않았습니다'}
             color={priced ? tone(total - startTotal) : undefined} />
        <Kpi label="오늘 손익(전일 대비)" value={priced && started.length ? signedWon(todayPnl) : '–'}
             color={priced ? tone(todayPnl) : undefined} />
        <Kpi label="최고 수익률 계좌" value={data.best ? data.best.title.split(' ')[0] : '–'}
             sub={data.best ? pct(data.best.rate) : '아직 거래 없음'} color={tone(data.best?.rate)} />
        <Kpi label="시스템 상태" value={problems ? `점검 필요 ${problems}` : '정상'}
             sub={`켜진 계좌 ${accounts.filter((a) => a.on).length}개 · 놓친 날 ${missed}회`}
             color={problems ? '#e5484d' : undefined} />
      </Grid>

      <Card>
        <Stack gap={3}>
          <Stack direction="horizontal" justify="between" align="center">
            <Heading level={2}>수익률 추이 (시작=100)</Heading>
            <SegmentedControl label="기간" value={period} onChange={setPeriod} size="sm">
              {PERIODS.map(([v, l]) => <SegmentedControlItem key={v} value={v} label={l} />)}
            </SegmentedControl>
          </Stack>
          <LineChart series={series} />
        </Stack>
      </Card>

      <Stack gap={3}>
        <Heading level={2}>계좌 순위</Heading>
        <Table
          data={ranked} idKey="name" density="compact"
          columns={[
            { key: 'title', header: '계좌', renderCell: (a: Account) => <Text>{a.title.split(' ')[0]}</Text> },
            { key: 'state', header: '상태', renderCell: (a: Account) =>
              <Badge label={a.broken ? '오류' : a.on ? '켜짐' : '꺼짐'} variant={a.broken ? 'error' : a.on ? 'success' : 'neutral'} /> },
            { key: 'value', header: '평가', align: 'end', renderCell: (a: Account) => <Text>{won(a.value)}</Text> },
            { key: 'rate', header: '수익률', align: 'end', renderCell: (a: Account) =>
              <span style={{ color: tone(a.rate) }}>{pct(a.rate)}</span> },
            { key: 'dd', header: '낙폭', align: 'end', renderCell: (a: Account) => <Text>{pct(a.drawdown == null ? null : -a.drawdown, 1)}</Text> },
          ]}
        />
        <Text type="supporting" color="secondary">
          비교 기준(코스피 ETF) 변화율: {pct(accounts.find((a) => a.index_rate != null)?.index_rate)}
        </Text>
      </Stack>

      <Stack gap={3}>
        <Heading level={2}>보유 종목</Heading>
        <SegmentedControl label="계좌 선택" value={current.name} onChange={setTab} size="sm">
          {accounts.map((a) => <SegmentedControlItem key={a.name} value={a.name} label={a.title.split(' ')[0]} />)}
        </SegmentedControl>
        <Table
          data={current.holdings} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">보유 종목이 없습니다</Text>}
          columns={[
            { key: 'name', header: '종목', renderCell: (h) => <Text>{h.name}</Text> },
            { key: 'qty', header: '수량', align: 'end', renderCell: (h) => <Text>{h.quantity.toLocaleString('ko-KR')}</Text> },
            { key: 'price', header: '현재가', align: 'end', renderCell: (h) => <Text>{won(h.price)}</Text> },
            { key: 'pnl', header: '평가손익', align: 'end', renderCell: (h) =>
              <span style={{ color: tone(h.pnl) }}>{signedWon(h.pnl)}</span> },
            { key: 'left', header: '남은 거래일', align: 'end', renderCell: (h) => <Text>{h.left == null ? '–' : h.left}</Text> },
          ]}
        />
      </Stack>

      <Stack gap={3}>
        <Heading level={2}>최근 체결</Heading>
        <Table
          data={trades.map((t, i) => ({ ...t, id: `${i}` }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">아직 체결이 없습니다</Text>}
          columns={[
            { key: 'at', header: '시각', renderCell: (t) => <Text>{t.at.slice(5, 16).replace('T', ' ')}</Text> },
            { key: 'acct', header: '계좌', renderCell: (t) => <Text>{t.acct}</Text> },
            { key: 'name', header: '종목', renderCell: (t) => <Text>{t.name}</Text> },
            { key: 'side', header: '구분', renderCell: (t) =>
              <span style={{ color: t.side === 'BUY' ? '#e5484d' : '#3b6fd8' }}>{t.side === 'BUY' ? '매수' : '매도'}</span> },
            { key: 'qty', header: '수량', align: 'end', renderCell: (t) => <Text>{t.quantity.toLocaleString('ko-KR')}</Text> },
            { key: 'price', header: '가격', align: 'end', renderCell: (t) => <Text>{won(t.price)}</Text> },
          ]}
        />
      </Stack>
    </Stack>
  )
}
