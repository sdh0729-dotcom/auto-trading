export type Session = { ok: true; csrf: string }

/** The signed-in session, or null when the server answers 401 (then go to the login page). */
export async function getSession(): Promise<Session | null> {
  const res = await fetch('/api/session', { credentials: 'same-origin' })
  if (res.status === 401) return null
  if (!res.ok) throw new Error(`session ${res.status}`)
  return (await res.json()) as Session
}
