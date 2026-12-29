import { goto } from './base'
export type Session = { ok: true; csrf: string; mode: 'paper' | 'live' }

const FORM = { 'Content-Type': 'application/x-www-form-urlencoded' }

/** GET json. `body` is undefined when the answer is not json. No redirect on 401: the caller decides. */
async function fetchJson<T>(path: string): Promise<{ status: number; body: T | undefined }> {
  const res = await fetch(path, { credentials: 'same-origin' })
  return { status: res.status, body: await res.json().catch(() => undefined) }
}

/** The signed-in session, or null when the server answers 401 (then go to the login page). */
export async function getSession(): Promise<Session | null> {
  const r = await fetchJson<Session>('/api/session')
  if (r.status === 401) return null
  if (r.status < 200 || r.status >= 300 || !r.body) throw new Error(`session ${r.status}`)
  return r.body
}

/** GET an /api path that must answer ok; null on 401 (then the caller goes to login). */
async function getOk<T>(path: string): Promise<T | null> {
  const r = await fetchJson<T>(path)
  if (r.status === 401) return null
  if (r.status < 200 || r.status >= 300 || r.body === undefined) throw new Error(`${path} ${r.status}`)
  return r.body
}

/** POST a form with the session's csrf token; the server's json answer, or null when there is no session (login is shown). */
async function postForm(path: string, fields: Record<string, string>): Promise<{ status: number; text: string } | null> {
  const session = await getSession()
  if (session === null) { goto('/login'); return null }
  const res = await fetch(path, {
    method: 'POST', credentials: 'same-origin', headers: FORM,
    body: new URLSearchParams({ ...fields, csrf: session.csrf }),
  })
  return { status: res.status, text: await res.text() }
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
export const getDashboard = () => getOk<Dashboard>('/api/dashboard')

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

export const getAi = () => getOk<AiData>('/api/ai')

/** Flip an AI account. The body is a form (what the server's guard requires) with the
 *  session's csrf token. Returns null when done, else the reason. */
export async function switchAi(account: string, action: 'on' | 'off'): Promise<string | null> {
  const r = await apiPost('/api/ai/switch', { account, action })
  return r.status === 401 ? '로그인이 끝났습니다' : r.body.ok ? null : String(r.body.error ?? '바꾸지 못했습니다')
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
  const r = await fetchJson<T>(url)
  if (r.status === 401) return null
  if (r.status === 404) return undefined
  if (r.status < 200 || r.status >= 300 || r.body === undefined) throw new Error(`${url} ${r.status}`)
  return r.body
}

/** Add to / remove from the watchlist or the basket. null = done, else the reason. */
export async function changeList(list: 'watchlist' | 'basket', symbol: string, action: 'add' | 'remove'): Promise<string | null> {
  const r = await apiPost(`/api/${list}`, { symbol, action })
  return r.status === 401 ? '로그인이 끝났습니다' : r.body.ok ? null : String(r.body.error ?? '바꾸지 못했습니다')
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

export const getPaper = () => getOk<PaperData>('/api/paper')

/** The emergency stop: same server function as the old button. Returns the server's message. */
export async function emergencyStop(): Promise<{ ok: boolean; message: string }> {
  const r = await apiPost<{ ok: boolean; message: string }>('/api/paper/stop', {}, null)
  if (r.status === 401) return { ok: false, message: '로그인이 끝났습니다' }
  return r.body ?? { ok: false, message: '처리 결과를 읽지 못했습니다. 화면을 새로 고쳐 비상 정지 상태를 확인해 주십시오' }
}

// ---- typed GET/POST used by every screen ---------------------------------------------
/** What most POST routes answer. Screens read only the fields they know. */
export type ActionReply = {
  ok?: boolean; error?: string; message?: string; redirect?: string; note?: string | null
  sell_error?: string; buy_error?: string
}
export type PostAnswer = ApiAnswer<ActionReply>

// ---- /api/home (the real Toss account) -------------------------------------------------
export type RealHolding = {
  symbol: string; name: string; market: string; currency: string; quantity: number | null
  avg_price: number | null; last_price: number | null; value_krw: number | null
  pnl_krw: number | null; pnl_rate: number | null
}
export type RealFill = {
  symbol: string; name: string; side: 'BUY' | 'SELL'; quantity: number | null
  avg_price: number | null; filled_at: string | null; currency: string
}
export type RealSnapshot = {
  total_krw: number | null; day_pnl_krw: number | null; cash_krw: number | null
  holdings: RealHolding[]; fills: RealFill[] | null; usd_krw: number | null
  taken_at: string; problems: string[]
}
export type HomeData = {
  ok: true; snapshot: RealSnapshot | null; reason: string | null; old: boolean; loading: boolean
  cards: { value: number | null; cash: number | null; pnl: number | null; bought: number | null; pnl_rate: number | null } | null
  history: { d: string; v: number }[]
}

// ---- the paper / live order screens (/api/orders, review, result) --------------------------
/** What the paper pages add to every answer: engine note, alerts, questions, the stop. */
type PageBase = {
  ok: boolean; live: boolean; note: string | null; alerts: string[]
  questions: { symbol: string; name: string; text: string }[]; stop: { reason: string } | null
}
export type OrderStock = { symbol: string; name: string; delisted: boolean }
export type OrderMarket = {
  price: number | null; change: number | null; rate: number | null; prev_close: number | null
  open: number | null; high: number | null; low: number | null; upper: number | null
  lower: number | null; volume: number | null; warnings: string[] | null
}
export type PendingOrder = {
  id: string; name: string; symbol: string; side: 'BUY' | 'SELL'; remaining: number
  quantity: number; price: number | null; protective: boolean
}
export type OrdersData = PageBase & {
  view: string; symbol: string; stock: OrderStock | null; unknown_symbol: boolean
  error: string | null; ledger_error: string | null; side: 'BUY' | 'SELL'; q: string
  pending: PendingOrder[] | null; market: OrderMarket | null
  holding: { qty: number; avg: number; pnl: number | null } | null
  cash: number | null; hints: { amount: number; qty: number }[]; tick: number | null
  /** The commission rate (a fraction). The server sends no tax rate: the review screen has the real tax. */
  fee: number; sellable: number; ticks: string
  entered: { amount?: string; quantity?: string; price?: string; order_type?: 'LIMIT' | 'MARKET' }
  picker: boolean; found: OrderStock[] | null
  held: { symbol: string; name: string; qty: number }[]; wanted: { symbol: string; name: string }[]
}
export type OrderEstimate = {
  unit: number; gross: number; commission: number; tax: number; total: number
  protection: { take_trigger: number; take_price: number; stop_trigger: number; stop_price: number } | null
}
export type OrderReview = {
  kind: 'order'; token: string
  order: { symbol: string; side: 'BUY' | 'SELL'; qty: number; order_type: 'LIMIT' | 'MARKET'; price: number | null }
  estimate: OrderEstimate; quote: number | null; stock_name: string; protective_open: boolean
  stop_percent: string; take_percent: string
}
export type CancelReview = {
  kind: 'cancel'; token: string; stock_name: string
  cancelled: { symbol: string; remaining: number; price: number | null }
}
export type Review = OrderReview | CancelReview
/** What /api/orders/review and /api/orders/cancel answer: a review, a redirect, or an error (the order page with `error`). */
export type ReviewAnswer = (Review & { error?: undefined; redirect?: undefined }) | (Partial<OrdersData> & { kind?: undefined; redirect?: string })
export type OrderResult = {
  ok?: boolean; error?: string; text: string; refresh: boolean; stock_name: string | null; done_average: number | null
  done: { symbol: string; side: 'BUY' | 'SELL'; quantity: number; price: number | null; status: string; filled_quantity: number } | null
}

// ---- /api/auto and the live helpers -------------------------------------------------------
export type AutoRecord = { at: string; symbol: string; rule: string; text: string; name: string; label: string }
export type AutoData = PageBase & {
  live: boolean; unusable: string | null; stop_percent: string; take_percent: string
  limits: { total_invested: number; daily_buys: number; max_positions: number; daily_loss: number; per_order: number; error: string | null }
  ledger_error: string | null
  protections: { name: string; record: { quantity: number; status: string; expire_date: string
    first: { trigger_price: number }; second: { trigger_price: number } } }[] | null
  events: { title: string; at: string; name: string | null; text: string }[] | null
  incidents: { label: string; at: string; detail: string }[] | null
  autosell: {
    settings: { master: boolean; trailing: boolean; dead_cross: boolean; holding: boolean; trail_percent: number | string; hold_days: number | string }
    error: string | null; holdings: { symbol: string; name: string; on: boolean }[] | null
    records: AutoRecord[]; ready: boolean
  }
  autobuy: {
    settings: { master: boolean; reserve: boolean; golden: boolean; amount: number | string }
    error: string | null; records: AutoRecord[]; ready: boolean
    basket: { symbol: string; name: string }[]
    reservations: { id: string; symbol: string; name: string; qty: number; day: string }[]
  }
}
/** POST /api/auto/sell: saved (redirect), a refusal, or the "this sells right now" confirm page. */
export type SummaryReply = ActionReply & { result?: 'ok' | 'stopped' | 'fail' }
export type SellReply = ActionReply & {
  view?: string; rows?: { name: string; label: string }[]; hidden?: Record<string, string>; agreed?: string
}
export type MirrorData = {
  ok: true; available: boolean; error: string | null; live_trading_on?: boolean
  accounts: Record<string, { mode: string }>
  holdings: { symbol: string; owners: string[]; qty: number }[]
  records: { at: string; symbol: string; rule: string; text: string }[]
}
export type AdoptItems = { items: { symbol: string; name: string; quantity: number; avg_price: string }[]; note: string | null }
export type ReduceItems = { items: { symbol: string; name: string; quantity: number }[] }
export type UsItem = {
  symbol: string; name: string; quantity: string; avg_price: string; last_price: string | null
  plan: { take_trigger: string; stop_trigger: string } | null; problem: string | null
  protection: { source: 'app' | 'other'; take: string | null; stop: string | null } | null
}
export type UsItems = { items: UsItem[]; note: string | null }

/** GET /api/live/settings */
export type LiveSettings = {
  ok?: boolean; pin_set: boolean; enabled: boolean; first_order_done: boolean; stopped: boolean
  limits: Record<string, number | string> | null; limits_error?: string | null; rates_error?: string | null
  stop: string; take: string; pin_locked_for?: number
}

export type ApiAnswer<T> = { status: number; body: T }

/** GET an /api path. 401 sends the browser to the login page. A non-json answer gives an empty body. */
export async function apiGet<T>(path: string): Promise<ApiAnswer<T>> {
  const r = await fetchJson<T>(path)
  if (r.status === 401) { goto('/login'); return { status: 401, body: {} as T } }
  return { status: r.status, body: (r.body ?? {}) as T }
}

/** POST a form body with the session's csrf token. A boolean true is sent as 'on' (a checked box);
 *  undefined fields are left out. `unreadable` is the body used when the answer is not json
 *  (default: a "reload the page" error; pass null to get `undefined` instead). */
export async function apiPost<T = ActionReply>(
  path: string, fields: Record<string, string | true | undefined>,
  unreadable: T | null = { ok: false, error: '서버가 요청을 받지 않았습니다. 화면을 새로 고친 뒤 다시 해 주십시오' } as T,
): Promise<ApiAnswer<T>> {
  const clean: Record<string, string> = {}
  for (const [k, v] of Object.entries(fields)) if (v !== undefined) clean[k] = v === true ? 'on' : v
  const r = await postForm(path, clean)
  if (r === null) return { status: 401, body: {} as T }
  let body: T
  try { body = JSON.parse(r.text) as T } catch { body = unreadable as T }
  return { status: r.status, body }
}

/** An old-page address ("/orders/result/x", "/auto?saved=1") as the new screen's address. */
export const toApp = (location: string) => `/app${location}`

/** End the session on every device (the server's /logout), then show the login page. */
export async function logout(): Promise<void> {
  const session = await getSession()
  if (session !== null) {
    await fetch('/logout', {
      method: 'POST', credentials: 'same-origin', headers: FORM,
      body: new URLSearchParams({ csrf: session.csrf }),
    }).catch(() => undefined)
  }
  goto('/login')
}
