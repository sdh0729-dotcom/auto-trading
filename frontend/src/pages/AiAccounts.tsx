import { goto } from '../base'
import { useEffect, useState } from 'react'
import { Badge } from '@astryxdesign/core/Badge'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { getAi, switchAi, type AiAccount, type AiData } from '../api'
import { DOWN, UP, drawdown, pct, shares, signedWon, stamp, tone, won } from '../format'
import AccountPicker, { isShort } from './AccountPicker'
import Fold from './Fold'
import ModeBadge from '../ModeBadge'

const ABOUT: Record<string, string> = {
  ai1: '모델 점수 순서대로 삽니다.',
  ai2: '모델 상위 20곳의 공시를 읽고 Claude가 고른 곳만 삽니다.',
  ai3: '매수와 매도를 모두 Claude가 정하고 코드가 한도를 확인해 냅니다. 산 값보다 25% 내려가거나 30거래일째가 되면 코드가 팝니다(꺼져 있거나 비상 정지 중에도).',
  ai4: '최근 5거래일 거래량이 그 앞 60거래일 평균의 3배 이상이고 기관·외국인이 둘 다 순매수한 종목을 거래량 배수·순매수 비중 순위대로 삽니다. Claude는 쓰지 않습니다. 앞으로의 기록으로만 보며 조건 숫자는 결과를 보고 바꾸지 않습니다.',
  ai5: 'AI-1과 같은 순위·같은 규칙으로 사고, 산 값보다 15% 내려간 종목은 20거래일을 기다리지 않고 장중에 팝니다(꺼져 있거나 비상 정지 중에도). 익절은 없습니다.',
  d1: '[단타] AI-4와 같은 거래량 급증·기관·외국인 순매수 종목이 09:15 이후 처음 시초 15분 고가를 넘고 거래량이 평소 하루치의 10% 이상이면 삽니다. 조건이 맞으면 하루 중 여러 번 사고팝니다(동시 3종목·하루 10번, 같은 종목은 판 뒤 15분 지나야 다시). 손절 −2%, 익절 +3%, 11:50 전량 청산. 조건 숫자는 결과를 보고 바꾸지 않습니다.',
  d2: '[단타] 장 시작 전 좋은 공시(공급계약·자사주·무상증자 등)가 난 종목이 +3% 오른 뒤 VWAP 근처까지 눌렸다가 다시 올라서면 삽니다. 손절 −2%, 익절 +3%, 11:50 전량 청산(손절한 종목은 그날 다시 사지 않음).',
  d3: '[단타] 대형주 중 전날 5% 이상 떨어졌는데 기관+외국인이 순매수한 종목이 시초 이후 저점에서 1% 반등하고 시초가를 넘으면 삽니다. 손절 −2%, 익절 +3%, 11:50 전량 청산.',
  d4: '[단타] 뮤즈가 09:00 전에 로그에 남긴 종목(최대 3)을 시초에 삽니다. 시초가가 전일보다 5% 넘게 오르면 사지 않습니다. 같은 종목은 한 번만 사고, 손절 −2%, 익절 +3%, 11:50 전량 청산.',
  d5: '[단타] Claude가 뮤즈와 같은 아침 자료를 읽고 고른 종목(최대 3)을 d4와 같은 방식으로 삽니다. 손절 −2%, 익절 +3%, 11:50 전량 청산.',
}
// What leaves this machine when the account is on (copied from the old page; shown before turning on).
const SENDS: Record<string, string> = {
  ai2: '켜져 있는 동안 매일 작업이 Claude에게 후보 회사 이름·종목코드·공시 제목과 날짜, 가진 종목을 보냅니다. 시세·점수·금액은 보내지 않습니다. Claude Code가 계정 이메일, 날짜, 임시 폴더 경로, OS 정보를 자동으로 붙이며 끌 수 없습니다. 받는 곳은 Anthropic입니다.',
  ai3: '켜져 있는 동안 매일 작업이 Claude(Sonnet)에게 하루 한 번 후보 회사 이름·종목코드·공시 제목과 날짜·공시 읽기 결과, 가진 종목과 보유 거래일을 보냅니다. 시세·점수·금액·평가손익은 보내지 않습니다. Claude Code가 계정 이메일, 날짜, 임시 폴더 경로, OS 정보를 자동으로 붙이며 끌 수 없습니다. 받는 곳은 Anthropic입니다. 하루 비용 한도는 0.2달러입니다.',
  d5: '켜져 있는 동안 매일 아침 Claude에게 뮤즈가 남긴 아침 시장 자료 본문을 보냅니다. 토스 시세 원본·키는 보내지 않습니다. Claude Code가 계정 이메일, 날짜, 임시 폴더 경로, OS 정보를 자동으로 붙이며 끌 수 없습니다. 받는 곳은 Anthropic입니다.',
}

function Line({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <Stack direction="horizontal" justify="between" align="center">
      <Text color="secondary">{label}</Text><Text weight="semibold">{children}</Text>
    </Stack>
  )
}

function Detail({ a, stop, judgeAfter, reload }: {
  a: AiAccount; stop: boolean; judgeAfter: number; reload: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [asking, setAsking] = useState(false)
  const m = a.summary
  const flip = async (action: 'on' | 'off') => {
    if (busy) return
    setBusy(true); setErr(null); setAsking(false)
    try {
      const why = await switchAi(a.name, action)
      if (why) setErr(why); else reload()
    } catch { setErr('서버에 연결하지 못했습니다. 바뀌었는지 화면을 새로 고쳐 확인해 주십시오') }
    finally { setBusy(false) }
  }
  const canOn = a.ready && !stop
  return (
    <Stack gap={5}>
      <div className="panel">
        <Stack gap={3}>
          <Stack direction="horizontal" gap={3} align="center">
            <Heading level={2}>{a.title}</Heading>
            <Badge label={a.on ? '켜짐' : '꺼짐'} variant={a.on ? 'success' : 'neutral'} />
          </Stack>
          <Text color="secondary">{ABOUT[a.name]}</Text>
          {a.on && a.from_day && <Text>{a.from_day}부터 삽니다.</Text>}
          {[a.error, a.broken, a.tripped].filter(Boolean).map((t) => (
            <Banner key={t} status="error" title={t as string} />
          ))}
          {err && <Banner role="alert" status="error" title={err} />}
          {!a.ready && <Text color="secondary">매매 엔진이 없어 지금은 바꿀 수 없습니다.</Text>}
          {SENDS[a.name] && !a.on && <Fold summary="켜면 Claude에게 보내는 내용 보기"><Text type="supporting" color="secondary">{SENDS[a.name]}</Text></Fold>}
          <Stack direction="horizontal" gap={2}>
            {(!a.on || a.tripped) && !asking && (
              <Button label={a.tripped ? '다시 켜기' : '켜기'} variant="primary" isDisabled={!canOn || busy}
                onClick={() => (SENDS[a.name] ? setAsking(true) : flip('on'))} />
            )}
            {asking && (
              <>
                <Button label="위 내용을 확인했고 켭니다" variant="primary" isLoading={busy} onClick={() => flip('on')} />
                <Button label="취소" variant="ghost" onClick={() => setAsking(false)} />
              </>
            )}
            {a.on && <Button label="끄기" isDisabled={!a.ready || busy} isLoading={busy} onClick={() => flip('off')} />}
          </Stack>
        </Stack>
      </div>

      {m && (
        <div className="panel">
          <Stack gap={2}>
            <Heading level={3}>성과</Heading>
            <Line label="평가금액">{won(m.value)}</Line>
            <Line label="수익률"><span style={{ color: tone(m.rate) }}>{pct(m.rate)}</span></Line>
            <Line label="같은 기간 KODEX200"><span style={{ color: tone(m.index_rate) }}>{pct(m.index_rate)}</span></Line>
            <Line label="최대 낙폭">{m.drawdown == null ? '확인 불가' : drawdown(m.drawdown)}</Line>
            <Line label="예수금">{won(m.cash)}</Line>
            <Line label="첫 매수 뒤">{m.sessions}거래일</Line>
            {m.sessions < judgeAfter && <Text type="supporting" color="secondary">{judgeAfter}거래일 전에는 성과를 판단하지 않습니다.</Text>}
          </Stack>
        </div>
      )}

      <Stack gap={2} className="panel">
        <Heading level={3}>보유 종목</Heading>
        <Table data={a.holdings ?? []} idKey="symbol" density="compact"
          emptyState={<Text color="secondary">보유 종목이 없습니다</Text>}
          columns={[
            { key: 'name', header: '종목', renderCell: (h) => <Text>{h.name}</Text> },
            { key: 'qty', header: '수량', align: 'end', renderCell: (h) => <Text>{shares(h.quantity)}</Text> },
            { key: 'pnl', header: '평가손익', align: 'end', renderCell: (h) => <span style={{ color: tone(h.pnl) }}>{signedWon(h.pnl)}</span> },
            { key: 'left', header: '남은 거래일', align: 'end', renderCell: (h) => <Text>{h.left ?? '–'}</Text> },
          ]} />
      </Stack>

      <Stack gap={2} className="panel">
        <Heading level={3}>판단 기록</Heading>
        <Table data={a.records.map((r, i) => ({ ...r, id: String(i) }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">기록이 없습니다</Text>}
          columns={[
            { key: 'at', header: '시각', renderCell: (r) => <Text>{stamp(r.at)}</Text> },
            { key: 'name', header: '종목', renderCell: (r) => <Text>{r.name}</Text> },
            { key: 'text', header: '내용', renderCell: (r) => <Text color="secondary">{r.text}</Text> },
          ]} />
      </Stack>

      {a.missed.length > 0 && (
        <Stack gap={2} className="panel">
          <Heading level={3}>못 돈 날 ({a.missed.length})</Heading>
          {a.missed.map(([d, t]) => <Text key={d}>{d} <Text color="secondary">{t}</Text></Text>)}
        </Stack>
      )}

      <Stack gap={2} className="panel">
        <Heading level={3}>최근 거래</Heading>
        <Table data={(a.fills ?? []).map((f, i) => ({ ...f, id: String(i) }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">아직 체결이 없습니다</Text>}
          columns={[
            { key: 'at', header: '시각', renderCell: (f) => <Text>{stamp(f.at)}</Text> },
            { key: 'name', header: '종목', renderCell: (f) => <Text>{f.name}</Text> },
            { key: 'side', header: '구분', renderCell: (f) => <span style={{ color: f.side === 'BUY' ? UP : DOWN }}>{f.side === 'BUY' ? '매수' : '매도'}</span> },
            { key: 'q', header: '수량', align: 'end', renderCell: (f) => <Text>{shares(f.quantity)}</Text> },
            { key: 'p', header: '가격', align: 'end', renderCell: (f) => <Text>{won(f.price)}</Text> },
          ]} />
      </Stack>
    </Stack>
  )
}

function Notes({ d }: { d: AiData }) {
  return (
    <Stack gap={5}>
      {d.pick && (
        <Stack gap={2} className="panel">
          <Heading level={3}>Claude의 선택 (AI-2)</Heading>
          <Text type="supporting" color="secondary">{d.pick.asof} 자료 기준 · {d.pick.picked_at}에 {d.pick.model}이 고름. 매수 추천이 아닙니다.</Text>
          {d.pick.buys.map((r) => <Text key={r.symbol}>{r.name} <Text color="secondary">{r.reason}</Text></Text>)}
          {d.pick.skips.length > 0 && <Text color="secondary">거른 곳: {d.pick.skips.map((r) => r.name).join(', ')}</Text>}
        </Stack>
      )}
      {d.plan && (
        <Stack gap={2} className="panel">
          <Heading level={3}>Claude의 계획 (AI-3)</Heading>
          <Text type="supporting" color="secondary">{d.plan.asof} 자료 기준 · {d.plan.planned_at}에 {d.plan.model}이 제안. 다음 거래일에 코드가 한도를 다시 확인해 냅니다. 매수 추천이 아닙니다.</Text>
          {d.plan.orders.map((r) => <Text key={r.symbol}>{r.action === 'buy' ? '매수' : '매도(전량)'} {r.name} <Text color="secondary">{r.reason}</Text></Text>)}
          {d.plan.rejected.length > 0 && <Text color="secondary">코드가 거절한 제안 {d.plan.rejected.length}건: {d.plan.rejected.join(' / ')}</Text>}
        </Stack>
      )}
      {d.ranking && (
        <Stack gap={2} className="panel">
          <Heading level={3}>모델 상위 20</Heading>
          <Text type="supporting" color="secondary">{d.ranking.asof} 자료 기준. 매수 추천이 아닙니다.</Text>
          <Text>{d.ranking.top.map((r, i) => `${i + 1}. ${r.name}`).join('  ·  ')}</Text>
        </Stack>
      )}
    </Stack>
  )
}

export default function AiAccounts({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [data, setData] = useState<AiData | null>(null)
  const [failed, setFailed] = useState(false)
  const [tab, setTab] = useState('ai1')

  const load = () => getAi()
    .then((d) => { if (d === null) goto('/login'); else { setData(d); setFailed(false) } })
    .catch(() => setFailed(true))
  useEffect(() => {
    if (state !== 'ready') return
    load()
    const t = window.setInterval(load, 60_000)
    return () => window.clearInterval(t)
  }, [state])

  if (state === 'error' || failed) {
    return <Stack className="pg"><Heading level={1}>AI 계좌</Heading><Text color="secondary">서버에 연결하지 못했습니다. 잠시 뒤 다시 열어 주십시오.</Text></Stack>
  }
  if (!data) return <Stack className="pg"><Heading level={1}>AI 계좌</Heading><Text color="secondary">불러오는 중입니다</Text></Stack>
  if (data.accounts.length === 0) {
    return <Stack className="pg"><Heading level={1}>AI 계좌</Heading><Text color="secondary">표시할 AI 계좌가 없습니다</Text></Stack>
  }
  const current = data.accounts.find((a) => a.name === tab) ?? data.accounts[0]

  return (
    <Stack className="pg" gap={5}>
      <Stack gap={1}>
        <ModeBadge kind="paper-ai" />
        <Heading level={1}>AI 계좌</Heading>
        <Text type="supporting" color="secondary">
          {isShort(current.name)
            ? `계좌마다 가상 ${won(data.start)}. 단타 계좌는 장중 조건이 맞을 때 여러 번 사고팔고 11:50에 전량 청산합니다(자세한 규칙은 아래 계좌 설명). 실제 돈은 쓰지 않습니다. Mac과 앱이 켜져 있어야 합니다.`
            : `계좌마다 가상 ${won(data.start)}. 10종목, 1종목 200만 원 이하, 하루 3종목, 09:01~10:00에 삽니다. 실제 돈은 쓰지 않습니다. Mac과 앱이 켜져 있어야 합니다.`}
        </Text>
      </Stack>
      {data.stop && <Banner role="alert" status="error" title={`비상 정지 중: ${data.stop.reason}`}
        description="AI 계좌들의 새 매수를 껐습니다. 만기 매도는 계속합니다. 해제해도 다시 켜지지 않습니다." />}
      <AccountPicker accounts={data.accounts} value={current.name} onChange={setTab} />
      <Detail key={current.name} a={current} stop={data.stop != null} judgeAfter={data.judge_after} reload={load} />
      <Notes d={data} />
    </Stack>
  )
}
