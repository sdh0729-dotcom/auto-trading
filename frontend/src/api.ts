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
