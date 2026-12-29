import { useCallback, useEffect, useRef, useState } from 'react'
import { goto } from './base'

/** Load json now and again every `ms` (while `enabled`). `fetcher` answers null when the session is gone (then login is shown)
 *  and undefined for "not found". `reload()` fetches at once; `updatedAt` is when the last answer arrived. */
export function usePollingJson<T>(fetcher: () => Promise<T | null | undefined>, ms: number, enabled = true) {
  const [data, setData] = useState<T | undefined>(undefined)
  const [failed, setFailed] = useState(false)
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)
  const [refreshing, setRefreshing] = useState(false)
  const fetchRef = useRef(fetcher)
  fetchRef.current = fetcher
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])

  const reload = useCallback(async () => {
    setRefreshing(true)
    try {
      const d = await fetchRef.current()
      if (!alive.current) return
      if (d === null) { goto('/login'); return }
      if (d !== undefined) setData(d)
      setFailed(false); setUpdatedAt(new Date())
    } catch { if (alive.current) setFailed(true) }
    finally { if (alive.current) setRefreshing(false) }
  }, [])

  useEffect(() => {
    if (!enabled) return
    reload()
    const t = window.setInterval(reload, ms)
    return () => window.clearInterval(t)
  }, [enabled, ms, reload])

  return { data, failed, reload, updatedAt, refreshing }
}
