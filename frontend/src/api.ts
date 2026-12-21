export type Session = { ok: true; csrf: string; mode: 'paper' | 'live' }

/** The signed-in session, or null when the server answers 401 (then go to the login page). */
export async function getSession(): Promise<Session | null> {
  const res = await fetch('/api/session', { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (!res.ok) throw new Error(`session ${res.status}`)
  return (await res.json()) as Session
}

export type Holding = {
  symbol: string; name: string; quantity: number; cost: number | null
  price: number | null; pnl: number | null; left: number | null
}
export type Trade = { name: string; side: 'BUY' | 'SELL'; quantity: number; price: number | null; at: string }
export type Account = {
  name: string; title: string; on: boolean; broken: string | null
  value: number | null; cash: number | null; rate: number | null; index_rate: number | null
  drawdown: number | null; sessions: number
  curve: { d: string; v: number }[]
  holdings: Holding[]; trades: Trade[]; missed: [string, string][]
}
export type Dashboard = {
  ok: true; start: number; judge_after: number; asof: string
  accounts: Account[]; best: { name: string; title: string; rate: number } | null
}

/** The AI accounts' performance; null when the session is gone (401). */
export async function getDashboard(): Promise<Dashboard | null> {
  const res = await fetch('/api/dashboard', { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (!res.ok) throw new Error(`dashboard ${res.status}`)
  return (await res.json()) as Dashboard
}

export type AiSummary = {
  value: number | null; cash: number; rate: number | null; index_rate: number | null
  drawdown: number | null; sessions: number
} | null
export type AiAccount = {
  name: string; title: string; on: boolean; from_day: string | null; tripped: string | null
  error: string | null; broken: string | null; ready: boolean; summary: AiSummary
  holdings: Holding[] | null
  fills: { name: string; side: 'BUY' | 'SELL'; quantity: number; price: number; at: string }[] | null
  records: { at: string; name: string; text: string }[]
  missed: [string, string][]
}
type Picked = { symbol: string; name: string; reason: string }
export type AiData = {
  ok: true; judge_after: number; start: number; stop: { reason: string } | null
  accounts: AiAccount[]
  ranking: { asof: string; top: { symbol: string; name: string }[] } | null
  pick: { asof: string; model: string; picked_at: string; buys: Picked[]; skips: Picked[] } | null
  plan: {
    asof: string; model: string; planned_at: string; cost: number | null
    orders: (Picked & { action: string; amount_won?: number })[]
    holds: Picked[]; rejected: string[]
  } | null
}

export async function getAi(): Promise<AiData | null> {
  const res = await fetch('/api/ai', { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (!res.ok) throw new Error(`ai ${res.status}`)
  return (await res.json()) as AiData
}

/** Flip an AI account. The body is a form (what the server's guard requires) with the
 *  session's csrf token. Returns null when done, else the reason. */
export async function switchAi(account: string, action: 'on' | 'off'): Promise<string | null> {
  const session = await getSession()
  if (session === null) { window.location.assign('/login'); return '로그인이 끝났습니다' }
  const res = await fetch('/api/ai/switch', {
    method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ account, action, csrf: session.csrf }),
  })
  try {
    const body = await res.json()
    return body.ok ? null : String(body.error ?? '바꾸지 못했습니다')
  } catch {
    return '바꾸지 못했습니다'
  }
}

// ---- stock screens -------------------------------------------------------------
export type Row = { symbol: string; name: string }
export type StocksData = {
  q: string; board: string; boards: string[]; rank: string; ranks: Record<string, string>
  indices: { name: string; value: number | string | null }[]
  results: (Row & { delisted?: boolean })[] | null; more: boolean
  top: (Row & { price: number | null; cap: number })[] | null
  hot: { rows: (Row & { rank: number; price: number; volume: number; rate: number })[] | null; note: string; at: string | null } | null
  ready: boolean | null
  moves: { date: string; rows: (Row & { close: number; change: number; value: number })[] } | null
}
export type Reading = {
  status: string; verdict?: string; score?: number; date?: string; comment?: string; have?: number
  items?: { label: string; detail: string; kind: 'bull' | 'bear' | 'neu' }[]
}
export type StockData = {
  stock: Row & { delisted: boolean; currency: string; price_at: string | null; warnings: string[] | null
    filings: { title: string | null; filed_date: string | null; filer: string }[] | null }
  price: number | null; quote: { change: number; rate: number } | null
  closes: [string, number][] | null; toss_failed: boolean; session_note: string
  signal: Reading | null; signal_warning: string; in_basket: boolean; in_watchlist: boolean
  summaries: { title: string | null; filed_date: string | null; summary: { label: string; line: string } | null }[] | null
  ai: { missing: number; can_ask: boolean; why: string; left: number } | null
  disclaimer: string
}
export type ListRow = Row & { price: number | null; change?: number | null }

/** GET json; null on 401 (then go to login), undefined on 404. */
export async function getJson<T>(url: string): Promise<T | null | undefined> {
  const res = await fetch(url, { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (res.status === 404) return undefined
  if (!res.ok) throw new Error(`${url} ${res.status}`)
  return (await res.json()) as T
}

/** Add to / remove from the watchlist or the basket. null = done, else the reason. */
export async function changeList(list: 'watchlist' | 'basket', symbol: string, action: 'add' | 'remove'): Promise<string | null> {
  const session = await getSession()
  if (session === null) { window.location.assign('/login'); return '로그인이 끝났습니다' }
  const res = await fetch(`/api/${list}`, {
    method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ symbol, action, csrf: session.csrf }),
  })
  try {
    const body = await res.json()
    return body.ok ? null : String(body.error ?? '바꾸지 못했습니다')
  } catch { return '바꾸지 못했습니다' }
}

// ---- paper account (view) + emergency stop --------------------------------------
export type PaperData = {
  ok: true; live: boolean; note: string | null; alerts: string[]; buying: boolean
  stop: { reason: string } | null; ledger_error: string | null
  questions: { symbol: string; name: string; text: string }[]
  summary: { value: number | null; cash: number; realized: number; bought: number
    open_pnl: number | null; open_rate: number | null; pnl: number | null } | null
  holdings: { symbol: string; name: string; quantity: number; sellable: number; avg_price: number
    price: number | null; value: number | null; pnl: number | null; pnl_rate: number | null
    status: string; label: string | null; take: number | null; stop: number | null
    auto: boolean; can_sell: boolean }[] | null
  portfolio: { total_pnl: number; total_rate: number | null; cash_weight: number
    sectors: { name: string; weight: number }[]
    rows: { symbol: string; name: string; sector: string; weight: number; rate: number | null }[]
    warnings: string[] } | null
  pending: { id: string; name: string; side: 'BUY' | 'SELL'; remaining: number; quantity: number
    price: number | null; protective: boolean }[] | null
  fills: { name: string; side: 'BUY' | 'SELL'; at: string; quantity: number; price: number; costs: number }[] | null
  usage: { error: string | null
    limits?: { total_invested: number; daily_buys: number; max_positions: number; daily_loss: number; per_order: number }
    invested?: number | null; bought?: number | null; positions?: number; loss?: number | null } | null
}

export async function getPaper(): Promise<PaperData | null> {
  const res = await fetch('/api/paper', { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (!res.ok) throw new Error(`paper ${res.status}`)
  return (await res.json()) as PaperData
}

/** The emergency stop: same server function as the old button. Returns the server's message. */
export async function emergencyStop(): Promise<{ ok: boolean; message: string }> {
  const session = await getSession()
  if (session === null) { window.location.assign('/login'); return { ok: false, message: '로그인이 끝났습니다' } }
  const res = await fetch('/api/paper/stop', {
    method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ csrf: session.csrf }),
  })
  try { return await res.json() } catch { return { ok: false, message: '처리 결과를 읽지 못했습니다. 모의 계좌 화면에서 비상 정지 상태를 확인해 주십시오' } }
}

// ---- orders and auto rules (same server handlers as the old pages; answers as data) -----
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type V = any

export type ApiAnswer = { status: number; body: V }

/** GET an /api path. 401 sends the browser to the login page. */
export async function apiGet(path: string): Promise<ApiAnswer> {
  const res = await fetch(path, { credentials: 'same-origin' })
  if (res.status === 401) { window.location.assign('/login'); return { status: 401, body: {} } }
  return { status: res.status, body: await res.json().catch(() => ({})) }
}

/** POST a form body with the session's csrf token. `fields` may repeat nothing; booleans are
 *  sent as the key alone (a checked box), the way a browser form sends them. */
export async function apiPost(path: string, fields: Record<string, string | true | undefined>): Promise<ApiAnswer> {
  const session = await getSession()
  if (session === null) { window.location.assign('/login'); return { status: 401, body: {} } }
  const body = new URLSearchParams({ csrf: session.csrf })
  for (const [k, v] of Object.entries(fields)) {
    if (v === undefined) continue
    body.set(k, v === true ? 'on' : v)
  }
  const res = await fetch(path, {
    method: 'POST', credentials: 'same-origin',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, body,
  })
  const text = await res.text()
  let parsed: V = {}
  try { parsed = JSON.parse(text) } catch { parsed = { ok: false, error: '서버가 요청을 받지 않았습니다. 화면을 새로 고친 뒤 다시 해 주십시오' } }
  return { status: res.status, body: parsed }
}

/** An old-page address ("/orders/result/x", "/auto?saved=1") as the new screen's address. */
export const toApp = (location: string) => `/app${location}`

/** End the session on every device (the server's /logout), then show the login page. */
export async function logout(): Promise<void> {
  const session = await getSession()
  if (session !== null) {
    await fetch('/logout', {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({ csrf: session.csrf }),
    }).catch(() => undefined)
  }
  window.location.assign('/login')
}
