export type Session = { ok: true; csrf: string }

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
