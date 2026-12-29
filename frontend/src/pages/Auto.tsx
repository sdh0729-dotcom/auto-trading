import { goto } from '../base'
import { useEffect, useState } from 'react'
import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Table } from '@astryxdesign/core/Table'
import { Text } from '@astryxdesign/core/Text'
import { apiGet, apiPost, type V, type PostAnswer } from '../api'
import { stamp, won } from '../format'
import { useMode } from '../mode'
import { PinInput, usePinGate } from '../PinGate'
import { useToast } from '../Toast'
import Fold from './Fold'
import ModeBadge from '../ModeBadge'

const field: React.CSSProperties = { padding: '10px 12px', fontSize: 16, width: '100%', boxSizing: 'border-box',
  border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }
const kst = (iso: string) => stamp(iso)

/** Long logs show the newest few; the rest opens on demand. */
function useShown<T>(rows: T[], n = 5) {
  const [all, setAll] = useState(false)
  const shown = all ? rows : rows.slice(0, n)
  const toggle = rows.length > n
    ? <Button label={all ? '접기' : `더 보기 (${rows.length - n}건 더)`} size="sm" variant="ghost" onClick={() => setAll(!all)} />
    : null
  return { shown, toggle }
}

function Check({ checked, onChange, children, disabled }: { checked: boolean; onChange: (b: boolean) => void; children: React.ReactNode; disabled?: boolean }) {
  return <label style={{ display: 'block' }}><input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} /> {children}</label>
}
const Note = ({ children }: { children: React.ReactNode }) => <Text type="supporting" color="secondary">{children}</Text>

const MIRROR_NAMES: Record<string, string> = { ai1: 'AI-1 (모델)', ai4: 'AI-4 (거래량 급증)', ai5: 'AI-5 (모델+손절)' }
const MIRROR_MODES: [string, string][] = [['off', '끔'], ['watch', '지켜보기 (주문 없이 기록만)'], ['live', '실제 주문']]

/** Live only: the real account follows what an AI paper account buys and sells. */
function Mirror() {
  const gate = usePinGate()
  const [d, setD] = useState<V>(null)
  const [pick, setPick] = useState<Record<string, string>>({})
  const rec = useShown((d?.records ?? []) as V[], 5)
  const [msg, setMsg] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [busy, setBusy] = useState('')
  const load = () => apiGet('/api/live/mirror').then((r) => {
    setD(r.body)
    setPick(Object.fromEntries(Object.entries(r.body?.accounts ?? {}).map(([a, x]) => [a, (x as V).mode])))
  }).catch(() => setMsg('AI 따라하기 상태를 읽지 못했습니다. 화면을 새로 고쳐 주십시오'))
  useEffect(() => { load() }, [])
  const apply = (account: string) => {
    if (busy) return
    const mode = pick[account]
    setMsg(null); setNote(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(account)
      try {
        const r = await apiPost('/api/live/mirror', { account, mode, pin: pin || undefined })
        if (r.body?.ok) { setNote(r.body.note ?? null); await load(); return null }
        return r.body?.error ?? '바꾸지 못했습니다'
      } finally { setBusy('') }
    }
    // only the real-order mode needs the PIN
    gate.ask({ run, needPin: mode === 'live', fail: setMsg, destructive: mode === 'live', confirmLabel: '적용',
      summary: `${MIRROR_NAMES[account] ?? account} 따라하기를 "${MIRROR_MODES.find(([k]) => k === mode)?.[1]}"(으)로 바꿉니다.` })
  }
  return (
    <Stack gap={2} className="panel">
      <Heading level={3}>AI 따라하기</Heading>
      <Fold summary="AI 따라하기가 하는 일과 위험 (펼쳐서 읽기)"><Note>AI 모의 계좌가 사고판 것을 실계좌에서도 똑같이 합니다. 한 종목에 쓰는 돈은 실계좌 총자산의 10%이고, 한도는 총자산에서 자동으로 정해집니다. 켠 뒤에 AI가 하는 거래만 따라 하고, 이미 가진 종목은 따라 사지 않습니다. 실계좌에 산 종목만 팔며, 직접 산 종목은 건드리지 않습니다. 실제 돈이 사람이 보지 않는 동안 움직이고, 모의와 체결가가 다를 수 있습니다. 비상 정지 중에는 따라 사지 않습니다. 끄거나 지켜보기로 바꿔도 이미 따라 산 종목은 AI가 팔 때 계속 따라 팝니다(새로 사지는 않습니다). 실제 주문으로 켜려면 적용할 때 PIN을 묻습니다.</Note></Fold>
      {msg && <Banner role="alert" status="error" title={msg} />}
      {note && <Banner status="warning" title={note} />}
      {d && !d.available && <Banner status="warning" title={d.error} />}
      {d?.available && d.live_trading_on === false && <Banner status="warning" title="실전 매매 스위치가 꺼져 있습니다. 실제 주문으로 해도 그 스위치를 켜기 전에는 주문이 나가지 않습니다." />}
      {d?.error && d.available && <Banner role="alert" status="error" title={d.error} />}
      {d?.available && Object.keys(d.accounts).map((a) => (
        <Stack key={a} direction="horizontal" gap={2} align="center" wrap="wrap">
          <Text><b>{MIRROR_NAMES[a] ?? a}</b></Text>
          <select style={{ ...field, width: 'auto' }} value={pick[a] ?? 'off'} onChange={(e) => setPick({ ...pick, [a]: e.target.value })} aria-label={`${a} 따라하기`}>
            {MIRROR_MODES.map(([k, label]) => <option key={k} value={k}>{label}</option>)}
          </select>
          <Button label="적용" size="sm" isLoading={busy === a} isDisabled={pick[a] === d.accounts[a].mode} onClick={() => apply(a)} />
          <Text color="secondary">지금: {MIRROR_MODES.find(([k]) => k === d.accounts[a].mode)?.[1]}</Text>
        </Stack>
      ))}
      {d?.available && d.holdings.length > 0 && (
        <Table data={(d.holdings as V[]).map((r) => ({ ...r, id: r.symbol }))} idKey="id" density="compact"
          columns={[{ key: 's', header: '따라 산 종목', renderCell: (r: V) => <Text>{r.symbol}</Text> },
                    { key: 'q', header: '수량', align: 'end', renderCell: (r: V) => <Text>{r.qty}주</Text> },
                    { key: 'o', header: '산 AI', renderCell: (r: V) => <Text>{(r.owners as string[]).map((o) => MIRROR_NAMES[o] ?? o).join(', ')}</Text> }]} />
      )}
      {d?.available && (
        <Table data={rec.shown.map((r, i) => ({ ...r, id: String(i) }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">아직 기록이 없습니다</Text>}
          columns={[{ key: 't', header: '시각', renderCell: (r: V) => <Text>{kst(r.at)}</Text> },
                    { key: 's', header: '종목', renderCell: (r: V) => <Text>{r.symbol || '-'}</Text> },
                    { key: 'x', header: '내용', renderCell: (r: V) => <Text>{r.text}</Text> }]} />
      )}
      {d?.available && rec.toggle}
    </Stack>
  )
}

/** Live only: shares bought in the Toss app are not in the ledger, so no rule sees them until the user adopts them. */
function Adopt({ reload }: { reload: () => void }) {
  const gate = usePinGate()
  const [rows, setRows] = useState<V[] | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState('')
  const load = () => apiGet('/api/live/adoptable').then((r) => { setRows(r.body?.items ?? []); setNote(r.body?.note ?? null) }).catch(() => { setRows([]); setMsg('목록을 읽지 못했습니다. 화면을 새로 고쳐 주십시오') })
  const [out, setOut] = useState<V[]>([])
  const loadOut = () => apiGet('/api/live/reducible').then((r) => setOut(r.body?.items ?? [])).catch(() => undefined)
  useEffect(() => { load(); loadOut() }, [])
  const reduce = (symbol: string) => {
    if (busy) return
    setMsg(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(symbol)
      try {
        const r = await apiPost('/api/live/reduce', { symbol, pin })
        if (r.body?.ok) { await loadOut(); reload(); return null }
        return r.body?.error ?? '반영하지 못했습니다'
      } finally { setBusy('') }
    }
    gate.ask({ run, fail: setMsg, confirmLabel: '장부에서 빼기', summary: `${symbol}: 토스에 있는 수량이 장부보다 적어서, 장부 수량을 토스에 맞춰 줄입니다.` })
  }
  const adopt = (symbol: string) => {
    if (busy) return
    setMsg(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(symbol)
      try {
        const r = await apiPost('/api/live/adopt', { symbol, pin })
        if (r.body?.ok) { await load(); reload(); return null }
        return r.body?.error ?? '가져오지 못했습니다'
      } finally { setBusy('') }
    }
    gate.ask({ run, fail: setMsg, confirmLabel: '가져오기', summary: `${symbol}: 토스 앱에서 산 종목을 장부로 가져옵니다. 토스에 보호 매도(손절·익절 감시)가 실제로 걸리고 자동 매도 규칙도 적용됩니다.` })
  }
  return (
    <Stack gap={2} className="panel">
      <Heading level={3}>토스 앱에서 직접 산 종목 가져오기</Heading>
      <Note>가져오면 이 앱이 그 종목에 보호 매도(손절·익절 감시)를 토스에 실제로 걸고, 자동 매도 규칙도 적용합니다. 누를 때 PIN을 묻습니다. 실전이 켜져 있어야 합니다.</Note>
      {msg && <Banner role="alert" status="error" title={msg} />}
      {note && <Banner status="warning" title={note} />}
      <Table data={(rows ?? []).map((r) => ({ ...r, id: r.symbol }))} idKey="id" density="compact"
        emptyState={<Text color="secondary">{rows === null ? '확인하는 중입니다' : '가져올 종목이 없습니다'}</Text>}
        columns={[{ key: 'n', header: '종목', renderCell: (r: V) => <Text>{r.name} {r.quantity}주</Text> },
                  { key: 'p', header: '평균 단가', align: 'end', renderCell: (r: V) => <Text>{won(r.avg_price)}</Text> },
                  { key: 'b', header: '', renderCell: (r: V) => <Button label="가져오기" size="sm" isLoading={busy === r.symbol} onClick={() => adopt(r.symbol)} /> }]} />
      {out.length > 0 && (
        <Stack gap={2}>
          <Heading level={3}>토스 앱에서 직접 판 수량 반영하기</Heading>
          <Note>장부가 토스보다 많은 종목입니다. 앱 밖에서 판 수량을 장부에서 빼야 새 매수 막힘이 풀립니다. 이미 걸린 보호 매도가 있으면 먼저 끝나야 합니다.</Note>
          <Table data={out.map((r) => ({ ...r, id: r.symbol }))} idKey="id" density="compact"
            columns={[{ key: 'n', header: '종목', renderCell: (r: V) => <Text>{r.name} {r.quantity}주 적음</Text> },
                      { key: 'b', header: '', renderCell: (r: V) => <Button label="장부에서 빼기" size="sm" isLoading={busy === r.symbol} onClick={() => reduce(r.symbol)} /> }]} />
        </Stack>
      )}
    </Stack>
  )
}

/** Live only: US shares bought in the Toss app. One OCO (take-profit + stop) per symbol, put on at the user's say-so. */
function UsProtect() {
  const gate = usePinGate()
  const [rows, setRows] = useState<V[] | null>(null)
  const [note, setNote] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState('')
  const load = () => apiGet('/api/live/us').then((r) => { setRows(r.body?.items ?? []); setNote(r.body?.note ?? null) }).catch(() => { setRows([]); setMsg('목록을 읽지 못했습니다. 화면을 새로 고쳐 주십시오') })
  useEffect(() => { load() }, [])
  const act = (path: string, symbol: string) => {
    if (busy) return
    const cancel = path.endsWith('/cancel')
    setMsg(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(symbol)
      try {
        const r = await apiPost(path, { symbol, pin })
        if (r.body?.ok) { await load(); return null }
        return r.body?.error ?? '처리하지 못했습니다'
      } finally { setBusy('') }
    }
    gate.ask({ run, fail: setMsg, destructive: cancel, confirmLabel: cancel ? '보호 취소' : '손절·익절 걸기',
      summary: cancel ? `${symbol}의 손절·익절 보호를 취소합니다. 취소하면 이 종목은 보호 없이 남습니다.`
        : `${symbol}에 토스 손절·익절 보호 주문(지정가 매도 한 쌍)을 실제로 겁니다.` })
  }
  const usd = (x?: string | null) => (x ? `$${x}` : '-')
  return (
    <Stack gap={2} className="panel">
      <Heading level={3}>해외 보유 종목 손절·익절 걸기</Heading>
      <Fold summary="해외 보호 주문이 하는 일과 위험 (펼쳐서 읽기)"><Note>누르면 토스에 익절·손절 한 쌍(지정가 매도)이 실제로 걸립니다. 앱이 꺼져도 토스가 감시합니다. 해외 주문은 프리마켓·시간외를 포함해 거래 가능한 모든 시간에 발동하므로, 손절이 얇은 호가에서 불리하게 체결될 수 있습니다. 손절 주문가는 손절 가격의 1% 아래입니다. 누를 때 PIN을 묻습니다. 실전이 켜져 있어야 합니다.</Note></Fold>
      {msg && <Banner role="alert" status="error" title={msg} />}
      {note && <Banner status="warning" title={note} />}
      <Table data={(rows ?? []).map((r) => ({ ...r, id: r.symbol }))} idKey="id" density="compact"
        emptyState={<Text color="secondary">{rows === null ? '확인하는 중입니다' : '해외 보유 종목이 없습니다'}</Text>}
        columns={[{ key: 'n', header: '종목', renderCell: (r: V) => <Text>{r.name} ({r.symbol}) {r.quantity}주</Text> },
                  { key: 'p', header: '평균 / 현재', align: 'end', renderCell: (r: V) => <Text>{usd(r.avg_price)} / {usd(r.last_price)}</Text> },
                  { key: 'g', header: '익절 / 손절 가격', align: 'end', renderCell: (r: V) => <Text>{r.protection ? `${usd(r.protection.take)} / ${usd(r.protection.stop)}` : r.plan ? `${usd(r.plan.take_trigger)} / ${usd(r.plan.stop_trigger)}` : '-'}</Text> },
                  { key: 's', header: '상태', renderCell: (r: V) => <Text color="secondary">{r.protection ? (r.protection.source === 'app' ? '이 앱이 건 보호 있음' : '토스 앱에서 건 조건 주문 있음') : (r.problem ?? '보호 없음')}</Text> },
                  { key: 'b', header: '', renderCell: (r: V) => r.protection
                    ? (r.protection.source === 'app' ? <Button label="보호 취소" size="sm" isLoading={busy === r.symbol} onClick={() => act('/api/live/us/cancel', r.symbol)} /> : <Text color="secondary">-</Text>)
                    : <Button label="보호 걸기" size="sm" isDisabled={!r.plan} isLoading={busy === r.symbol} onClick={() => act('/api/live/us/protect', r.symbol)} /> }]} />
    </Stack>
  )
}

function Log({ title, rows, empty }: { title: string; rows: V[]; empty: string }) {
  const { shown, toggle } = useShown(rows ?? [], 5)
  return (
    <Stack gap={2} className="panel">
      <Heading level={3}>{title}</Heading>
      <Table data={shown.map((r, i) => ({ ...r, id: String(i) }))} idKey="id" density="compact"
        emptyState={<Text color="secondary">{empty}</Text>}
        columns={[{ key: 't', header: '시각', renderCell: (r: V) => <Text>{kst(r.at)}</Text> },
                  { key: 'n', header: '종목', renderCell: (r: V) => <Text>{r.name}</Text> },
                  { key: 'x', header: '내용', renderCell: (r: V) => <Text color="secondary">{r.label} · {r.text}</Text> }]} />
      {toggle}
    </Stack>
  )
}

function MoreTable({ title, rows, empty, columns, n = 5 }: { title: string; rows: V[] | null; empty: string; columns: V[]; n?: number }) {
  const { shown, toggle } = useShown(rows ?? [], n)
  return (
    <Stack gap={2} className="panel">
      <Heading level={3}>{title}</Heading>
      <Table data={shown.map((p: V, i: number) => ({ ...p, id: String(i) }))} idKey="id" density="compact"
        emptyState={<Text color="secondary">{rows === null ? '확인 불가' : empty}</Text>} columns={columns} />
      {toggle}
    </Stack>
  )
}

function SellRules({ v, off, reload, askConfirm }: { v: V; off: boolean; reload: () => void; askConfirm: (c: V) => void }) {
  const gate = usePinGate()
  const s = v.autosell.settings
  const [f, setF] = useState({ master: !!s.master, trailing: !!s.trailing, dead_cross: !!s.dead_cross, holding: !!s.holding,
    trail_percent: String(s.trail_percent), hold_days: String(s.hold_days) })
  const [syms, setSyms] = useState<Record<string, boolean>>(Object.fromEntries((v.autosell.holdings ?? []).map((h: V) => [h.symbol, h.on])))
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const save = () => {
    if (busy) return
    // turning anything on needs the PIN in the live app; saving everything off does not
    const turnsOn = f.master || f.trailing || f.dead_cross || f.holding || Object.values(syms).some(Boolean)
    setErr(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(true)
      try {
        const fields: Record<string, string | true | undefined> = { trail_percent: f.trail_percent, hold_days: f.hold_days, pin: pin || undefined }
        for (const k of ['master', 'trailing', 'dead_cross', 'holding'] as const) if (f[k]) fields[k] = true
        for (const [sym, on] of Object.entries(syms)) if (on) fields[`symbol_${sym}`] = true
        const r = await apiPost('/api/auto/sell', fields)
        if (r.body?.redirect) { reload(); return null }
        if (r.body?.view === 'auto_confirm.html') { askConfirm(r.body); return null }
        return r.body?.sell_error ?? r.body?.error ?? '저장하지 못했습니다'
      } finally { setBusy(false) }
    }
    const names = (v.autosell.holdings ?? []).filter((h: V) => syms[h.symbol]).map((h: V) => h.name)
    gate.ask({ run, needPin: turnsOn, fail: setErr, confirmLabel: '저장', title: '자동 매도 저장 확인',
      summary: <>자동 매도 설정을 저장합니다.<ul>
        <li>전체 {f.master ? '켜기' : '끄기'}</li>
        <li>트레일링 {f.trailing ? `켜기 (${f.trail_percent}%)` : '끄기'} · 데드크로스 {f.dead_cross ? '켜기' : '끄기'} · 보유 기간 {f.holding ? `켜기 (${f.hold_days}거래일)` : '끄기'}</li>
        <li>적용 종목: {names.length ? names.join(', ') : '없음'}</li></ul></> })
  }
  return (
    <div className="panel"><Stack gap={3}>
      <Heading level={2}>자동 매도</Heading>
      <Note>처음에는 모두 꺼져 있습니다. 전체, 규칙, 종목을 모두 켜야 동작합니다. 손절·익절은 지금처럼 항상 따로 걸립니다. Mac과 앱이 켜져 있을 때만 동작하며 정규장에서 시장가로 팝니다.</Note>
            {err && <Banner role="alert" status="error" title={err} />}
      {v.autosell.error && <Banner role="alert" status="error" title={v.autosell.error} />}
      {off && <Banner status="warning" title="매매 엔진이 없어 지금은 바꿀 수 없습니다." />}
      <Check disabled={off} checked={f.master} onChange={(b) => setF({ ...f, master: b })}><b>자동 매도 전체 켜기</b></Check>
      <Check disabled={off} checked={f.trailing} onChange={(b) => setF({ ...f, trailing: b })}>트레일링 스탑</Check>
      <Note>켠 뒤 본 최고가에서 몇 % 내리면 팔까요 (2~15). 익절 비율은 계속 적용되므로 익절가에 닿기 전까지만 의미가 있습니다.</Note>
      <input style={field} inputMode="decimal" disabled={off} value={f.trail_percent} onChange={(e) => setF({ ...f, trail_percent: e.target.value })} aria-label="트레일링 %" />
      <Check disabled={off} checked={f.dead_cross} onChange={(b) => setF({ ...f, dead_cross: b })}>데드크로스</Check>
      <Note>저장된 일봉의 5일선이 20일선 아래로 지나면 다음 거래일에 팝니다. 검증 안 됨.</Note>
      <Check disabled={off} checked={f.holding} onChange={(b) => setF({ ...f, holding: b })}>보유 기간</Check>
      <Note>산 날부터 몇 거래일 뒤에 팔까요 (1~60)</Note>
      <input style={field} inputMode="numeric" disabled={off} value={f.hold_days} onChange={(e) => setF({ ...f, hold_days: e.target.value })} aria-label="보유 거래일" />
      <Heading level={3}>적용할 종목</Heading>
      {v.autosell.holdings === null ? <Text color="secondary">확인 불가</Text> : v.autosell.holdings.length === 0 ? <Text color="secondary">보유 종목이 없습니다</Text> : (
        <>
          {v.autosell.holdings.map((h: V) => (
            <Check key={h.symbol} disabled={off} checked={!!syms[h.symbol]} onChange={(b) => setSyms({ ...syms, [h.symbol]: b })}>{h.name} <Text color="secondary">{h.symbol}</Text></Check>
          ))}
          <Note>켠 종목은 추가로 산 주식도 함께 팝니다(보유 기간은 처음 산 날부터 셉니다). 모두 팔았다가 다시 산 종목은 꺼진 상태가 됩니다.</Note>
        </>
      )}
      <Button label="자동 매도 저장" variant="primary" isDisabled={off} isLoading={busy} onClick={save} />
    </Stack></div>
  )
}

function BuyRules({ v, off, reload }: { v: V; off: boolean; reload: () => void }) {
  const gate = usePinGate()
  const b = v.autobuy.settings
  const [f, setF] = useState({ master: !!b.master, reserve: !!b.reserve, golden: !!b.golden, amount: String(b.amount) })
  const [sym, setSym] = useState<string>(v.autobuy.basket[0]?.symbol ?? '')
  const [qty, setQty] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const act = (fields: Record<string, string | true | undefined>, summary: React.ReactNode) => {
    if (busy) return
    setErr(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(true)
      try {
        const r = await apiPost('/api/auto/buy', { ...fields, pin: pin || undefined })
        if (r.body?.redirect) { reload(); return null }
        return r.body?.buy_error ?? r.body?.error ?? '저장하지 못했습니다'
      } finally { setBusy(false) }
    }
    gate.ask({ run, needPin: fields.action !== 'cancel', fail: setErr, confirmLabel: '확인', title: '자동 매수 확인', summary })
  }
  const save = () => act({ action: 'save', amount: f.amount, ...(f.master ? { master: true as const } : {}),
    ...(f.reserve ? { reserve: true as const } : {}), ...(f.golden ? { golden: true as const } : {}) },
    <>자동 매수 설정을 저장합니다.<ul><li>전체 {f.master ? '켜기' : '끄기'} · 예약 매수 {f.reserve ? '켜기' : '끄기'} · 골든크로스 {f.golden ? '켜기' : '끄기'}</li>
      <li>골든크로스 1회 매수 금액: {f.amount}원</li></ul></>)
  return (
    <div className="panel"><Stack gap={3}>
      <Heading level={2}>자동 매수</Heading>
      <Note>처음에는 모두 꺼져 있습니다. 전체와 규칙을 모두 켜야 동작합니다. Mac과 앱이 켜져 있을 때만, 정규장에서 시장가로 삽니다. 산 것에는 손절·익절이 걸리고, 매수 한도·유의 종목 확인·비상 정지는 직접 살 때와 같습니다. 그날 하루만 시도하고 다음 날로 넘기지 않습니다.</Note>
            {err && <Banner role="alert" status="error" title={err} />}
      {v.autobuy.error && <Banner role="alert" status="error" title={v.autobuy.error} />}
      {off && <Banner status="warning" title="매매 엔진이 없어 지금은 바꿀 수 없습니다." />}
      <Check disabled={off} checked={f.master} onChange={(x) => setF({ ...f, master: x })}><b>자동 매수 전체 켜기</b></Check>
      <Note>비상 정지를 켜면 꺼집니다. 정지를 해제해도 직접 다시 켜야 합니다.</Note>
      <Check disabled={off} checked={f.reserve} onChange={(x) => setF({ ...f, reserve: x })}>예약 매수</Check>
      <Note>아래에 예약한 종목을 예약일 장중에 한 번 삽니다.</Note>
      <Check disabled={off} checked={f.golden} onChange={(x) => setF({ ...f, golden: x })}>골든크로스 <b>(검증 안 됨)</b></Check>
      <Note>바구니 종목의 5일선이 20일선 위로 지나면 다음 거래일에 삽니다. 켠 뒤 처음 열리는 장부터, 이미 가진 종목은 빼고 삽니다.</Note>
      <Fold summary="과거 시험이 나빴습니다 · 켜지 않기를 권합니다 (자세히 보기)"><Banner status="warning" title="과거 시험이 나빴습니다."
        description="2020-07~2022-07 국내 거래대금 상위 200종목, 500만 원 10종목: 손절 −6%·익절 +12%로 팔면 -40.4%, 데드크로스로 팔면 -31.7%, 같은 기간 KODEX200 보유는 +14.4%. 켜지 않기를 권합니다." /></Fold>
      <Note>골든크로스 1회 매수 금액(원)</Note>
      <input style={field} inputMode="numeric" disabled={off} value={f.amount} onChange={(e) => setF({ ...f, amount: e.target.value })} aria-label="1회 매수 금액" />
      <Button label="자동 매수 저장" variant="primary" isDisabled={off || busy} onClick={save} />

      <Heading level={3}>예약 매수</Heading>
      {v.autobuy.reservations.length === 0 ? <Text color="secondary">예약이 없습니다</Text> : (
        <>
          {!(b.master && b.reserve) && <Banner status="warning" title="전체 켜기나 예약 매수가 꺼져 있어 지금 설정으로는 사지 않습니다." />}
          {v.autobuy.reservations.map((r: V) => (
            <Stack key={r.id} direction="horizontal" justify="between" align="center">
              <Text>{r.name} {r.qty}주 <Text color="secondary">예약일 {r.day}</Text></Text>
              <Button label="예약 취소" size="sm" isDisabled={off || busy} onClick={() => act({ action: 'cancel', id: r.id }, `${r.name} ${r.qty}주 예약(${r.day})을 취소합니다.`)} />
            </Stack>
          ))}
        </>
      )}
      {v.autobuy.basket.length === 0 ? <Note>바구니가 비어 있습니다. <a href="/app/basket">바구니</a>에 담은 종목만 예약할 수 있습니다.</Note> : (
        <Stack gap={2}>
          <select style={field} disabled={off} value={sym} onChange={(e) => setSym(e.target.value)} aria-label="예약할 종목">
            {v.autobuy.basket.map((s: V) => <option key={s.symbol} value={s.symbol}>{s.name} ({s.symbol})</option>)}
          </select>
          <input style={field} inputMode="numeric" disabled={off} value={qty} onChange={(e) => setQty(e.target.value)} placeholder="수량(주)" aria-label="예약 수량" />
          <Button label="다음 장에 예약" isDisabled={off || busy} onClick={() => act({ action: 'reserve', symbol: sym, quantity: qty }, `${v.autobuy.basket.find((s: V) => s.symbol === sym)?.name ?? sym} ${qty}주를 다음 장에 예약합니다.`)} />
        </Stack>
      )}
    </Stack></div>
  )
}

function Ratios({ v, reload }: { v: V; reload: () => void }) {
  const gate = usePinGate()
  const [stop, setStop] = useState<string>(v.stop_percent)
  const [take, setTake] = useState<string>(v.take_percent)
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const save = () => {
    if (busy) return
    setErr(null)
    const run = async (pin: string): Promise<string | null> => {
      setBusy(true)
      try {
        const r = await apiPost('/api/auto', { stop, take, pin: pin || undefined })
        if (r.body?.redirect) { reload(); return null }
        return r.body?.error ?? '저장하지 못했습니다'
      } finally { setBusy(false) }
    }
    gate.ask({ run, fail: setErr, confirmLabel: '저장', title: '손절·익절 비율 저장 확인',
      summary: <>손절·익절 비율을 저장합니다. 새로 사는 것부터 적용합니다.<ul><li>손절: <b>{stop}%</b></li><li>익절: <b>{take}%</b></li></ul></> })
  }
  return (
    <div className="panel"><Stack gap={3}>
      <Heading level={2}>손절·익절 비율</Heading>
      {v.unusable && <Banner role="alert" status="error" title={v.unusable} />}
            {err && <Banner role="alert" status="error" title={err} />}
      <Note>새로 사는 것에만 적용합니다. 손절 1~10%, 익절 2~30%.</Note>
      {v.live ? (
        <>
          <Note>손절(%)</Note><input style={field} inputMode="decimal" value={stop} onChange={(e) => setStop(e.target.value)} aria-label="손절 %" />
          <Note>익절(%)</Note><input style={field} inputMode="decimal" value={take} onChange={(e) => setTake(e.target.value)} aria-label="익절 %" />
          <Button label="저장" variant="primary" isDisabled={busy} onClick={save} />
        </>
      ) : <Text>손절 <b>{v.stop_percent}%</b> · 익절 <b>{v.take_percent}%</b></Text>}
    </Stack></div>
  )
}

export default function Auto({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const [v, setV] = useState<V>(null)
  const [confirm, setConfirm] = useState<V>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [pin, setPin] = useState('')
  const live = useMode() === 'live'
  const [loadErr, setLoadErr] = useState(false)
  const toast = useToast()
  // after a save the page was reloaded with ?saved=...: say it with a toast, then drop the mark from the address
  useEffect(() => {
    const k = new URLSearchParams(window.location.search).get('saved')
    if (!k) return
    toast(k === 'sell' ? '자동 매도 설정을 저장했습니다.' : k === 'buy' ? '자동 매수 설정을 저장했습니다.' : '저장했습니다. 새로 사는 것부터 적용합니다.')
    window.history.replaceState(null, '', window.location.pathname)
  }, [toast])
  const load = () => apiGet('/api/auto').then((r) => { if (r.status >= 500 || !r.body?.autosell) throw new Error('auto'); setV(r.body); setLoadErr(false) }).catch(() => setLoadErr(true))
  useEffect(() => { if (state === 'ready') load() }, [state])

  if (state !== 'ready') return <Stack className="pg"><Text color="secondary">{state === 'error' ? '서버에 연결하지 못했습니다.' : '확인하는 중입니다'}</Text></Stack>
  if (!v) return <Stack className="pg"><Heading level={1}>자동 매매</Heading>{loadErr ? <Banner role="alert" status="error" title="서버에 연결하지 못했습니다" endContent={<Button label="다시 시도" onClick={load} />} /> : <Text color="secondary">불러오는 중입니다</Text>}</Stack>

  if (confirm) {
    const go = async () => {
      if (busy) return
      if (live && !/^\d{6}$/.test(pin)) { setErr('PIN 6자리 숫자를 먼저 입력해 주십시오'); return }
      setBusy(true); setErr(null)
      const fields: Record<string, string | true | undefined> = { ...confirm.hidden, agreed: confirm.agreed, pin: live ? pin : undefined }
      let r: PostAnswer
      try { r = await apiPost('/api/auto/sell', fields) }
      catch { setBusy(false); setErr('서버에 연결하지 못했습니다. 저장됐는지 화면을 새로 고쳐 확인해 주십시오'); return }
      setBusy(false)
      if (r.body?.redirect) goto(`/app${r.body.redirect}`)
      else setErr(r.body?.sell_error ?? r.body?.error ?? '저장하지 못했습니다')
    }
    return (
      <Stack className="pg" gap={4}>
        <Heading level={1}>{live ? '실전 자동 매도 확인' : '자동 매도 확인'}</Heading>
        <div className="panel"><Stack gap={3}>
          <Heading level={2}>켜면 바로 팔립니다</Heading>
          <Text>아래는 지금 이미 조건에 걸려 있어, 저장하면 정규장에서 곧바로 시장가로 팝니다(장이 닫혀 있으면 다음 정규장).</Text>
          {confirm.rows.map((r: V, i: number) => <Text key={i} weight="semibold">{r.name} <Text color="secondary">{r.label}</Text></Text>)}
          {err && <Banner role="alert" status="error" title={err} />}
          {live && <PinInput value={pin} onChange={setPin} />}
          <Stack direction="horizontal" gap={2}>
            <Button label="알겠습니다. 켜고 팝니다" variant="destructive" isLoading={busy} onClick={go} />
            <Button label="취소" variant="ghost" onClick={() => setConfirm(null)} />
          </Stack>
        </Stack></div>
      </Stack>
    )
  }

  const off = (key: 'autosell' | 'autobuy') => !(v.live && v[key].ready)
  const reloadWith = (kind: string) => () => goto(`/app/auto?saved=${kind}`)
  return (
    <Stack className="pg" gap={5}>
      <Stack gap={1}><ModeBadge kind={live ? 'live-order' : 'paper-mine'} /><Heading level={1}>{live ? '실전 자동 매매' : '자동 매매'}</Heading></Stack>
      {live && (
        <div className="panel"><Stack gap={2}>
          <Banner status="warning" title="실전 자동 규칙은 사람이 보지 않는 동안 실제 돈으로 주문합니다."
            description="규칙을 켜거나 비율·예약을 바꿀 때, 버튼을 누르면 변경 내용을 보여 주고 PIN을 묻습니다. 앱과 Mac이 꺼져 있으면 동작하지 않습니다. 자동 매수는 첫 직접 주문(1주) 뒤에만 동작하고 실전 한도를 따릅니다. 골든크로스는 과거 시험이 나빴습니다(−40%대)." />
        </Stack></div>
      )}
      {v.stop && <Banner role="alert" status="error" title={`비상 정지 중: ${v.stop.reason}`} description={live ? '새 매수를 막았습니다. 해제는 "실전 설정"에서 PIN으로 합니다.' : '새 매수를 막았습니다. 해제는 Mac에서 uv run lab app resume 로만 합니다.'} />}
      {v.note && <Banner role="alert" status="error" title={v.note} />}
      {v.ledger_error && <Banner role="alert" status="error" title={v.ledger_error} />}
      {live && <Adopt reload={load} />}
      {live && <Mirror />}
      {live && <UsProtect />}
      <SellRules v={v} off={off('autosell')} reload={reloadWith('sell')} askConfirm={setConfirm} />
      <Log title="자동 매도 기록" rows={v.autosell.records} empty="자동 매도 기록이 없습니다" />
      <BuyRules v={v} off={off('autobuy')} reload={reloadWith('buy')} />
      <Log title="자동 매수 기록" rows={v.autobuy.records} empty="자동 매수 기록이 없습니다" />
      <Ratios v={v} reload={reloadWith('1')} />
      <Stack gap={2} className="panel">
        <Heading level={3}>매수 한도(보기만)</Heading>
        {v.limits.error ? <Banner role="alert" status="error" title={v.limits.error} /> : (
          <Text>총 투입 {won(v.limits.total_invested)} · 하루 매수 {won(v.limits.daily_buys)} · 보유 {v.limits.max_positions}종목 · 하루 손실 {won(v.limits.daily_loss)} · 1회 매수 {won(v.limits.per_order)}</Text>
        )}
        <Note>{live ? '바꾸려면 "실전 설정"에서 PIN으로 정합니다.' : '바꾸려면 Mac의 data/app/limits.json 파일을 고칩니다.'}</Note>
      </Stack>
      <Stack gap={2} className="panel">
        <Heading level={3}>걸려 있는 보호 매도</Heading>
        <Table data={(v.protections ?? []).map((p: V, i: number) => ({ ...p, id: String(i) }))} idKey="id" density="compact"
          emptyState={<Text color="secondary">{v.protections === null ? '확인 불가' : '걸려 있는 보호 매도가 없습니다'}</Text>}
          columns={[{ key: 'n', header: '종목', renderCell: (p: V) => <Text>{p.name} {p.record.quantity}주</Text> },
                    { key: 't', header: '익절 감시', align: 'end', renderCell: (p: V) => <Text>{won(p.record.first.trigger_price)}</Text> },
                    { key: 's', header: '손절 감시', align: 'end', renderCell: (p: V) => <Text>{won(p.record.second.trigger_price)}</Text> },
                    { key: 'x', header: '상태', renderCell: (p: V) => <Text color="secondary">{p.record.status === 'ORDERED' ? '발동됨' : '감시 중'} · 만료 {p.record.expire_date}</Text> }]} />
      </Stack>
      <MoreTable title="사고 기록" rows={v.incidents} empty="기록된 사고가 없습니다"
        columns={[{ key: 't', header: '시각', renderCell: (i: V) => <Text>{kst(i.at)}</Text> },
                  { key: 'l', header: '종류', renderCell: (i: V) => <Text>{i.label}</Text> },
                  { key: 'd', header: '내용', renderCell: (i: V) => <Text color="secondary">{i.detail}</Text> }]} />
      <MoreTable title="모든 동작 기록(최근 100건)" rows={v.events} empty="기록이 없습니다" n={10}
        columns={[{ key: 't', header: '시각', renderCell: (e: V) => <Text>{kst(e.at)}</Text> },
                  { key: 'l', header: '동작', renderCell: (e: V) => <Text>{e.title}</Text> },
                  { key: 'd', header: '내용', renderCell: (e: V) => <Text color="secondary">{e.name ?? ''}{e.name && e.text ? ' · ' : ''}{e.text}</Text> }]} />
    </Stack>
  )
}
