import { goto } from '../base'
import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'
import { Stack } from '@astryxdesign/core/Stack'
import Table from '../DataTable'
import { Text } from '@astryxdesign/core/Text'
import { changeList, getJson, type ListRow, type Reading, type StocksData } from '../api'
import { UP, DOWN, capKrw, indexLevel, pct, shares, tone, won } from '../format'
import { useMode } from '../mode'
import { RefreshBar } from '../PageState'
import { StockLink } from '../StockLink'

const TABS = [['stocks', '종목'], ['watchlist', '관심'], ['basket', '바구니'], ['signals', '신호']] as const
const name = (r: { symbol: string; name: string }) => <StockLink symbol={r.symbol} name={r.name} />

function useJson<T>(url: string, deps: unknown[] = []) {
  const [data, setData] = useState<T | null | undefined>(undefined)
  const [failed, setFailed] = useState(false)
  const [n, setN] = useState(0)
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  useEffect(() => {
    let live = true
    setRefreshing(true)
    getJson<T>(url).then((d) => {
      if (!live) return
      if (d === null) goto('/login'); else { setData(d); setFailed(false); setUpdatedAt(new Date()) }
    }).catch(() => live && setFailed(true)).finally(() => live && setRefreshing(false))
    return () => { live = false }
  }, [url, n, ...deps])
  return { data, failed, updatedAt, refreshing, reload: () => setN((x) => x + 1) }
}

function Verdict({ r }: { r: Reading | null }) {
  if (!r || r.status !== 'ok') return <Text color="secondary">데이터 부족</Text>
  const c = r.verdict === '강세' ? UP : r.verdict === '약세' ? DOWN : undefined
  return <span style={{ color: c, fontWeight: 600 }}>{r.verdict}</span>
}

function Search({ rank, board, q }: { rank: string; board: string; q: string }) {
  const [text, setText] = useState(q)
  const url = `/api/stocks?${new URLSearchParams({ q, rank, board })}`
  const { data, failed, updatedAt, refreshing, reload } = useJson<StocksData>(url)
  const go = (p: Record<string, string>) => goto(`/app/stocks?${new URLSearchParams({ rank, board, ...p })}`)
  return (
    <Stack gap={4}>
      <form onSubmit={(e) => { e.preventDefault(); go({ q: text.trim() }) }}>
        <Stack direction="horizontal" gap={2}>
          <div className="input-clear">
            <input value={text} onChange={(e) => setText(e.target.value)} maxLength={40} aria-label="종목 이름 또는 코드"
              placeholder="종목 이름 또는 코드" autoComplete="off"
              style={{ flex: 1, padding: '10px 12px', fontSize: 16, border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }} />
            {text && <button type="button" aria-label="검색어 지우기" onClick={() => { setText(''); if (q) go({ q: '' }) }}>×</button>}
          </div>
          <Button label="검색" type="submit" variant="primary" />
        </Stack>
      </form>
      {failed && <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" />}
      {!data ? <Text color="secondary">불러오는 중입니다</Text> : (
        <>
          <RefreshBar updatedAt={updatedAt} onRefresh={reload} busy={refreshing} />
          <Stack direction="horizontal" gap={5} wrap="wrap">
            {data.indices.map((i) => <Text key={i.name}><Text color="secondary">{i.name}</Text> <b>{indexLevel(i.value)}</b></Text>)}
          </Stack>
          {data.q ? (
            <Stack gap={2}>
              <Heading level={2}>검색 결과</Heading>
              <Table data={data.results ?? []} idKey="symbol" density="compact"
                emptyState={<Text color="secondary">{data.results === null ? '종목 목록을 읽지 못했습니다' : '검색 결과가 없습니다'}</Text>}
                columns={[{ key: 'n', header: '종목', renderCell: (r) => name(r) },
                          { key: 's', header: '코드', renderCell: (r) => <Text color="secondary">{r.symbol}{r.delisted ? ' · 상장폐지' : ''}</Text> }]} />
              {data.more && <Text type="supporting" color="secondary">처음 일부만 보여 드립니다. 검색어를 더 입력해 주십시오.</Text>}
            </Stack>
          ) : (
            <Stack gap={3}>
              <SegmentedControl label="순위 기준" value={data.rank} onChange={(v) => go({ rank: v })} size="sm">
                {Object.entries(data.ranks).map(([k, l]) => <SegmentedControlItem key={k} value={k} label={l} />)}
              </SegmentedControl>
              {data.rank === 'cap' && (
                <>
                  <SegmentedControl label="시장" value={data.board} onChange={(v) => go({ board: v })} size="sm">
                    {data.boards.map((b) => <SegmentedControlItem key={b} value={b} label={b} />)}
                  </SegmentedControl>
                  <Table data={data.top ?? []} idKey="symbol" density="compact"
                    emptyState={<Text color="secondary">{data.top === null ? '확인 불가: 잠시 뒤 새로 고쳐 주십시오' : '표시할 종목이 없습니다'}</Text>}
                    columns={[{ key: 'n', header: '종목', renderCell: (r) => name(r) },
                              { key: 'p', header: '현재가', align: 'end', renderCell: (r) => <Text>{won(r.price)}</Text> },
                              { key: 'c', header: '시가총액', align: 'end', renderCell: (r) => <Text>{capKrw(r.cap)}</Text> }]} />
                </>
              )}
              {data.rank === 'volume' && (
                <Table data={data.hot?.rows ?? []} idKey="symbol" density="compact"
                  emptyState={<Text color="secondary">시세를 받지 못했습니다</Text>}
                  columns={[{ key: 'n', header: '종목', renderCell: (r) => <span>{r.rank}. {name(r)}</span> },
                            { key: 'p', header: '현재가', align: 'end', renderCell: (r) => <Text>{won(r.price)}</Text> },
                            { key: 'v', header: '거래량', align: 'end', renderCell: (r) => <Text>{shares(Math.round(r.volume))}</Text> },
                            { key: 'r', header: '등락', align: 'end', renderCell: (r) => <span style={{ color: tone(r.rate) }}>{pct(r.rate)}</span> }]} />
              )}
              {['up', 'down', 'value'].includes(data.rank) && (
                data.ready === false ? <Text color="secondary">계산 중입니다. 잠시 뒤 새로 고쳐 주십시오.</Text> :
                data.moves === null ? <Text color="secondary">저장된 일봉을 읽지 못했습니다</Text> : (
                  <>
                    <Text type="supporting" color="secondary">저장된 일봉 {data.moves.date} 기준(실시간이 아닙니다). 코스피·코스닥 보통주.</Text>
                    <Table data={data.moves.rows} idKey="symbol" density="compact"
                      columns={[{ key: 'n', header: '종목', renderCell: (r) => name(r) },
                                { key: 'p', header: '종가', align: 'end', renderCell: (r) => <Text>{won(r.close)}</Text> },
                                ...(data.rank === 'value' ? [{ key: 'v', header: '거래대금(추정)', align: 'end' as const, renderCell: (r: { value: number }) => <Text>{capKrw(r.value)}</Text> }] : []),
                                { key: 'c', header: '등락', align: 'end', renderCell: (r) => <span style={{ color: tone(r.change) }}>{pct(r.change)}</span> }]} />
                  </>
                ))}
            </Stack>
          )}
        </>
      )}
    </Stack>
  )
}

function Lists({ list }: { list: 'watchlist' | 'basket' }) {
  const { data, failed, reload, updatedAt, refreshing } = useJson<{ rows: ListRow[] | null; limit: number; note?: string }>(`/api/${list}`)
  const live = useMode() === 'live'
  const [err, setErr] = useState<string | null>(null)
  const remove = async (symbol: string) => {
    setErr(null)
    try { const why = await changeList(list, symbol, 'remove'); if (why) setErr(why); else reload() }
    catch { setErr('서버에 연결하지 못했습니다') }
  }
  if (failed) return <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" />
  if (!data) return <Text color="secondary">불러오는 중입니다</Text>
  const title = list === 'watchlist' ? '관심 종목' : '자동 매수 바구니'
  return (
    <Stack gap={3}>
      <Heading level={2}>{title}{data.rows ? ` (${data.rows.length})` : ''}</Heading>
      <RefreshBar updatedAt={updatedAt} onRefresh={reload} busy={refreshing} />
      {err && <Banner role="alert" status="error" title={err} />}
      {data.rows === null ? <Text color="secondary">확인 불가: 목록 파일을 읽지 못했습니다</Text> : (
        <Table data={data.rows} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">담은 종목이 없습니다. 종목 화면에서 담아 주십시오.</Text>}
          columns={[{ key: 'n', header: '종목', renderCell: (r) => name(r) },
                    { key: 'p', header: '현재가', align: 'end', renderCell: (r) => <Text>{r.price == null ? '시세 대기' : won(r.price)}</Text> },
                    ...(list === 'basket' ? [{ key: 'c', header: '전일 대비', align: 'end' as const, renderCell: (r: ListRow) => <span style={{ color: tone(r.change) }}>{pct(r.change)}</span> }] : []),
                    { key: 'a', header: '', align: 'end', renderCell: (r) => <Stack direction="horizontal" gap={1} justify="end">
                      {list === 'basket' && <Button label={live ? '매수' : '모의 매수'} size="sm" variant="ghost" onClick={() => goto(`/app/orders?symbol=${r.symbol}`)} />}
                      <Button label="빼기" size="sm" onClick={() => remove(r.symbol)} /></Stack> }]} />
      )}
      <Text type="supporting" color="secondary">최대 {data.limit}종목.{data.note ? ` ${data.note}.` : ''} 가격은 토스 시세이며 이 화면에서만 씁니다. 관심 종목과 바구니는 따로 저장됩니다.</Text>
    </Stack>
  )
}

function Board() {
  const [pick, setPick] = useState<string>('전체')
  const { data, failed, reload, updatedAt, refreshing } = useJson<{
    rows: (ListRow & { source: string; failed: boolean; reading: Reading | null })[]
    counts: Record<string, number>; warning: string; note: string; cap: number
  }>('/api/signals')
  if (failed) return <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" />
  if (!data) return <Text color="secondary">불러오는 중입니다 (종목마다 일봉을 받아 시간이 걸릴 수 있습니다)</Text>
  return (
    <Stack gap={3}>
      <Heading level={2}>참고 지표 모아보기</Heading>
      <Banner status="warning" title={data.warning} />
      <RefreshBar updatedAt={updatedAt} onRefresh={reload} busy={refreshing} />
      <div className="chips" role="group" aria-label="신호 거르기">
        {(['전체', '강세', '중립', '약세'] as const).map((k) => (
          <button key={k} type="button" className="chip" aria-pressed={pick === k} onClick={() => setPick(k)}>
            {k} {k === '전체' ? data.rows.length : data.counts[k] ?? 0}
          </button>
        ))}
      </div>
      <Table data={pick === '전체' ? data.rows : data.rows.filter((r) => !r.failed && r.reading?.status === 'ok' && r.reading.verdict === pick)} idKey="symbol" density="compact"
        emptyState={<Text color="secondary">{pick === '전체' ? '바구니나 관심 종목에 종목을 담으면 여기에 나옵니다' : `${pick} 신호인 종목이 없습니다`}</Text>}
        columns={[{ key: 'n', header: '종목', renderCell: (r) => name(r) },
                  { key: 's', header: '출처', renderCell: (r) => <Text color="secondary">{r.source}</Text> },
                  { key: 'v', header: '판정', renderCell: (r) => r.failed ? <Text color="secondary">시세 못 받음</Text> : <Verdict r={r.reading} /> },
                  { key: 'p', header: '점수', align: 'end', renderCell: (r) => <Text>{r.reading?.status === 'ok' ? `${(r.reading.score ?? 0) > 0 ? '+' : ''}${r.reading.score}` : '–'}</Text> }]} />
      <Text type="supporting" color="secondary">{data.note}. 토스 일봉으로 계산한 참고 정보이며 어떤 주문과도 연결되어 있지 않습니다. 최대 {data.cap}종목.</Text>
    </Stack>
  )
}

export default function Stocks({ state, tab }: { state: 'loading' | 'ready' | 'error'; tab: string }) {
  const params = new URLSearchParams(window.location.search)
  if (state === 'error') return <Stack className="pg"><Text color="secondary">서버에 연결하지 못했습니다.</Text></Stack>
  if (state === 'loading') return <Stack className="pg"><Text color="secondary">확인하는 중입니다</Text></Stack>
  return (
    <Stack className="pg" gap={5}>
      <Heading level={1}>종목</Heading>
      <SegmentedControl label="종목 메뉴" value={tab} onChange={(v) => goto(v === 'stocks' ? '/app/stocks' : `/app/${v}`)}>
        {TABS.map(([v, l]) => <SegmentedControlItem key={v} value={v} label={l} />)}
      </SegmentedControl>
      <div className="panel">
      {tab === 'stocks' && <Search rank={params.get('rank') ?? 'cap'} board={params.get('board') ?? ''} q={params.get('q') ?? ''} />}
      {(tab === 'watchlist' || tab === 'basket') && <Lists list={tab} />}
      {tab === 'signals' && <Board />}
      </div>
    </Stack>
  )
}
