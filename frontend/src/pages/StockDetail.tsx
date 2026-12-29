import { goto } from '../base'
import { useEffect, useState } from 'react'
import { Badge } from '@astryxdesign/core/Badge'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { apiPost, changeList, getJson, type StockData } from '../api'
import { DOWN, UP, pct, signedWon, stamp, tone, won } from '../format'
import LineChart from './LineChart'
import { useMode } from '../mode'

/** Daily closes through the shared chart (won axis, mouse and touch readout). */
function PriceChart({ closes }: { closes: [string, number][] }) {
  const up = closes.length > 0 && closes[closes.length - 1][1] >= closes[0][1]
  return <LineChart mode="krw" series={[{ key: 'close', label: '종가', color: up ? UP : DOWN, points: closes.map(([d, v]) => ({ d, v })) }]} />
}

export default function StockDetail({ symbol }: { symbol: string }) {
  const live = useMode() === 'live'
  const [d, setD] = useState<StockData | null | undefined>(undefined)
  const [missing, setMissing] = useState(false)
  const [failed, setFailed] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [asking, setAsking] = useState(false)
  const [toggling, setToggling] = useState(false)
  const [askNote, setAskNote] = useState<string | null>(null)
  const load = () => getJson<StockData>(`/api/stocks/${encodeURIComponent(symbol)}`)
    .then((x) => { if (x === null) goto('/login'); else if (x === undefined) setMissing(true); else setD(x) })
    .catch(() => setFailed(true))
  useEffect(() => { load() }, [symbol])
  const toggle = async (list: 'watchlist' | 'basket', on: boolean) => {
    if (toggling) return
    setErr(null); setToggling(true)
    try { const why = await changeList(list, symbol, on ? 'remove' : 'add'); if (why) setErr(why); else load() }
    catch { setErr('서버에 연결하지 못했습니다') }
    finally { setToggling(false) }
  }
  const ask = async () => {
    if (asking) return
    setAsking(true); setAskNote(null)
    try {
      const r = await apiPost(`/api/stocks/${encodeURIComponent(symbol)}/summary`, {})
      const why = r.body?.error ?? r.body?.reason ?? r.body?.message
      setAskNote(r.body?.result === 'ok' ? '요약을 만들었습니다' : r.body?.result === 'stopped' ? '요약을 만들 수 없는 상태입니다' : `요약 실패${why ? `: ${why}` : ''}`)
    } catch { setAskNote('요약 실패: 서버에 연결하지 못했습니다') }
    finally { setAsking(false) }
    load()
  }
  const back = <a href="/app/stocks">← 종목 목록</a>
  if (missing) return <Stack className="pg" gap={3}>{back}<Text>종목을 찾을 수 없습니다</Text></Stack>
  if (failed) return <Stack className="pg" gap={3}>{back}<Banner role="alert" status="error" title="서버에 연결하지 못했습니다" /></Stack>
  if (!d) return <Stack className="pg" gap={3}>{back}<Text color="secondary">불러오는 중입니다</Text></Stack>
  const s = d.stock, sig = d.signal
  return (
    <Stack className="pg" gap={5}>
      {back}
      <Stack gap={1}>
        <Stack direction="horizontal" gap={3} align="center"><Heading level={1}>{s.name}</Heading>{s.delisted && <Badge label="상장폐지" variant="error" />}</Stack>
        <Text color="secondary">{s.symbol}</Text>
      </Stack>
      {err && <Banner role="alert" status="error" title={err} />}
      <div className="panel">
        <Stack gap={2}>
          <Text size="3xl" weight="bold">{won(d.price)}</Text>
          {d.quote && <span style={{ color: tone(d.quote.change) }}>{signedWon(d.quote.change)} ({pct(d.quote.rate)})</span>}
          {s.price_at && <Text type="supporting" color="secondary">{stamp(s.price_at)} 기준</Text>}
          {d.toss_failed && <Text color="secondary">시세를 받지 못했습니다</Text>}
          <Stack direction="horizontal" gap={2} wrap="wrap">
            {!s.delisted && <Button label={live ? '매수' : '모의 매수'} variant="primary" onClick={() => goto(`/app/orders?symbol=${s.symbol}`)} />}
            <Button label={d.in_basket ? '바구니에서 빼기' : '바구니에 담기'} isDisabled={toggling} onClick={() => toggle('basket', d.in_basket)} />
            <Button label={d.in_watchlist ? '★ 관심 종목에서 빼기' : '☆ 관심 종목에 담기'} isDisabled={toggling} onClick={() => toggle('watchlist', d.in_watchlist)} />
          </Stack>
        </Stack>
      </div>
      <Stack gap={2} className="panel">
        <Heading level={3}>일봉 종가{d.closes?.length ? ` (최근 ${d.closes.length}거래일)` : ''}</Heading>
        {d.closes ? <PriceChart closes={d.closes} /> : <Text color="secondary">확인 불가: 저장된 가격을 읽지 못했습니다</Text>}
        <Text type="supporting" color="secondary">{d.session_note}</Text>
      </Stack>
      <Stack gap={2} className="panel">
        <Heading level={3}>매수 유의사항</Heading>
        {s.warnings === null ? <Text color="secondary">확인 불가</Text> : s.warnings.length === 0 ? <Text>매수 유의사항이 없습니다</Text> :
          s.warnings.map((w) => <Banner key={w} status="warning" title={w} />)}
      </Stack>
      <Stack gap={2} className="panel">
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
      <Stack gap={2} className="panel">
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
