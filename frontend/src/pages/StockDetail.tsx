import { useEffect, useState } from 'react'
import { Badge } from '@astryxdesign/core/Badge'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Card } from '@astryxdesign/core/Card'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { apiPost, changeList, getJson, type StockData } from '../api'
import { DOWN, UP, pct, signedWon, tone, won } from '../format'

function PriceChart({ closes }: { closes: [string, number][] }) {
  if (closes.length < 2) return <Text color="secondary">가격이 이틀 이상 저장되면 그래프가 표시됩니다.</Text>
  const W = 720, H = 200, P = { l: 56, r: 10, t: 10, b: 22 }
  const vs = closes.map((c) => c[1]), lo = Math.min(...vs), hi = Math.max(...vs)
  const x = (i: number) => P.l + (i / (closes.length - 1)) * (W - P.l - P.r)
  const y = (v: number) => P.t + (1 - (v - lo) / Math.max(hi - lo, 1)) * (H - P.t - P.b)
  const up = vs[vs.length - 1] >= vs[0]
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="일봉 종가 그래프">
      {[lo, (lo + hi) / 2, hi].map((t) => (
        <g key={t}><line x1={P.l} x2={W - P.r} y1={y(t)} y2={y(t)} stroke="#e5e7eb" />
          <text x={P.l - 6} y={y(t) + 4} fontSize="11" textAnchor="end" fill="#6b7280">{Math.round(t).toLocaleString('ko-KR')}</text></g>
      ))}
      <text x={P.l} y={H - 5} fontSize="11" fill="#6b7280">{closes[0][0].slice(5)}</text>
      <text x={W - P.r} y={H - 5} fontSize="11" textAnchor="end" fill="#6b7280">{closes[closes.length - 1][0].slice(5)}</text>
      <polyline fill="none" stroke={up ? UP : DOWN} strokeWidth="2" strokeLinejoin="round"
        points={closes.map((c, i) => `${x(i)},${y(c[1])}`).join(' ')} />
    </svg>
  )
}

export default function StockDetail({ symbol }: { symbol: string }) {
  const [d, setD] = useState<StockData | null | undefined>(undefined)
  const [missing, setMissing] = useState(false)
  const [failed, setFailed] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [asking, setAsking] = useState(false)
  const [askNote, setAskNote] = useState<string | null>(null)
  const load = () => getJson<StockData>(`/api/stocks/${encodeURIComponent(symbol)}`)
    .then((x) => { if (x === null) window.location.assign('/login'); else if (x === undefined) setMissing(true); else setD(x) })
    .catch(() => setFailed(true))
  useEffect(() => { load() }, [symbol])
  const toggle = async (list: 'watchlist' | 'basket', on: boolean) => {
    setErr(null); const why = await changeList(list, symbol, on ? 'remove' : 'add'); if (why) setErr(why); else load()
  }
  const ask = async () => {
    setAsking(true); setAskNote(null)
    const r = await apiPost(`/api/stocks/${encodeURIComponent(symbol)}/summary`, {})
    setAsking(false)
    setAskNote(r.body.result === 'ok' ? '요약을 만들었습니다' : r.body.result === 'stopped' ? '요약을 만들 수 없는 상태입니다' : '요약 실패')
    load()
  }
  const back = <a href="/app/stocks">← 종목 목록</a>
  if (missing) return <Stack padding={6} gap={3}>{back}<Text>종목을 찾을 수 없습니다</Text></Stack>
  if (failed) return <Stack padding={6} gap={3}>{back}<Banner status="error" title="서버에 연결하지 못했습니다" /></Stack>
  if (!d) return <Stack padding={6} gap={3}>{back}<Text color="secondary">불러오는 중입니다</Text></Stack>
  const s = d.stock, sig = d.signal
  return (
    <Stack padding={6} gap={5}>
      {back}
      <Stack gap={1}>
        <Stack direction="horizontal" gap={3} align="center"><Heading level={1}>{s.name}</Heading>{s.delisted && <Badge label="상장폐지" variant="error" />}</Stack>
        <Text color="secondary">{s.symbol}</Text>
      </Stack>
      {err && <Banner status="error" title={err} />}
      <Card>
        <Stack gap={2}>
          <Text size="3xl" weight="bold">{won(d.price)}</Text>
          {d.quote && <span style={{ color: tone(d.quote.change) }}>{signedWon(d.quote.change)} ({pct(d.quote.rate)})</span>}
          {s.price_at && <Text type="supporting" color="secondary">{s.price_at.slice(0, 16).replace('T', ' ')} 기준</Text>}
          {d.toss_failed && <Text color="secondary">시세를 받지 못했습니다</Text>}
          <Stack direction="horizontal" gap={2} wrap="wrap">
            {!s.delisted && <Button label="모의 매수" variant="primary" onClick={() => window.location.assign(`/app/orders?symbol=${s.symbol}`)} />}
            <Button label={d.in_basket ? '바구니에서 빼기' : '바구니에 담기'} onClick={() => toggle('basket', d.in_basket)} />
            <Button label={d.in_watchlist ? '★ 관심 종목에서 빼기' : '☆ 관심 종목에 담기'} onClick={() => toggle('watchlist', d.in_watchlist)} />
          </Stack>
        </Stack>
      </Card>
      <Stack gap={2}>
        <Heading level={3}>일봉 종가{d.closes?.length ? ` (최근 ${d.closes.length}거래일)` : ''}</Heading>
        {d.closes ? <PriceChart closes={d.closes} /> : <Text color="secondary">확인 불가: 저장된 가격을 읽지 못했습니다</Text>}
        <Text type="supporting" color="secondary">{d.session_note}</Text>
      </Stack>
      <Stack gap={2}>
        <Heading level={3}>매수 유의사항</Heading>
        {s.warnings === null ? <Text color="secondary">확인 불가</Text> : s.warnings.length === 0 ? <Text>매수 유의사항이 없습니다</Text> :
          s.warnings.map((w) => <Banner key={w} status="warning" title={w} />)}
      </Stack>
      <Stack gap={2}>
        <Heading level={3}>참고 지표</Heading>
        <Text type="supporting" color="secondary">{d.signal_warning}</Text>
        {d.toss_failed ? <Text color="secondary">시세를 받지 못했습니다</Text> : !sig || sig.status !== 'ok' ? <Text color="secondary">데이터 부족: 일봉이 60일 이상 있어야 계산합니다{sig?.have != null ? ` (지금 ${sig.have}일)` : ''}</Text> : (
          <>
            <Text weight="semibold">일곱 지표 합산: {sig.verdict} (점수 {(sig.score ?? 0) > 0 ? '+' : ''}{sig.score} · 기준일 {sig.date})</Text>
            <Text>{sig.comment}</Text>
            <Table data={(sig.items ?? []).map((i) => ({ ...i, id: i.label }))} idKey="id" density="compact"
              columns={[{ key: 'l', header: '지표', renderCell: (i) => <Text>{i.label} <Text color="secondary">{i.detail}</Text></Text> },
                        { key: 'k', header: '판정', align: 'end', renderCell: (i) => <span style={{ color: i.kind === 'bull' ? UP : i.kind === 'bear' ? DOWN : undefined }}>{({ bull: '강세', bear: '약세', neu: '중립' })[i.kind]}</span> }]} />
          </>
        )}
      </Stack>
      <Stack gap={2}>
        <Heading level={3}>공시</Heading>
        {d.summaries === null ? <Text color="secondary">확인 불가</Text> : d.summaries.length === 0 ? <Text color="secondary">저장된 공시가 없습니다</Text> : (
          <Table data={d.summaries.map((x, i) => ({ ...x, id: String(i) }))} idKey="id" density="compact"
            columns={[{ key: 'd', header: '날짜', renderCell: (x) => <Text>{x.filed_date ?? '–'}</Text> },
                      { key: 't', header: '제목', renderCell: (x) => <Text>{x.title}{x.summary ? <Text color="secondary"> — {x.summary.label}: {x.summary.line}</Text> : null}</Text> }]} />
        )}
        {d.ai && (d.ai.can_ask
          ? <Button label={`요약 만들기 (${d.ai.missing}건, 오늘 ${d.ai.left}건 남음)`} isLoading={asking} onClick={ask} />
          : <Text color="secondary">요약 없음: {d.ai.why}</Text>)}
        {askNote && <Banner status={askNote === '요약을 만들었습니다' ? 'success' : 'warning'} title={askNote} />}
        <Text type="supporting" color="secondary">{d.disclaimer}</Text>
      </Stack>
    </Stack>
  )
}
