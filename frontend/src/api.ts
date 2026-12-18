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
