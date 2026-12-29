import { useEffect, useState } from 'react'
import { getJson, type StocksData } from './api'

/** A stock's name as a link to its page (the same look on every screen). */
export const StockLink = ({ symbol, name }: { symbol: string; name: string }) => <a href={`/app/stocks/${symbol}`}>{name}</a>

const known = new Map<string, string>()      // symbol -> name, for the page's lifetime
const asked = new Set<string>()

/** Names for symbols the server sends without one (the follow-AI list): looked up once each in the stock list.
 *  Until a name arrives, or when there is none, the symbol itself is shown. */
export function useStockNames(symbols: string[]) {
  const [, bump] = useState(0)
  const key = symbols.join(',')
  useEffect(() => {
    let live = true
    for (const s of key ? key.split(',') : []) {
      if (!s || asked.has(s)) continue
      asked.add(s)
      getJson<StocksData>(`/api/stocks?${new URLSearchParams({ q: s })}`).then((d) => {
        const hit = d?.results?.find((r) => r.symbol === s)
        if (hit) { known.set(s, hit.name); if (live) bump((n) => n + 1) }
      }).catch(() => asked.delete(s))
    }
    return () => { live = false }
  }, [key])
  return (symbol: string) => {
    const name = known.get(symbol)
    return name ? <StockLink symbol={symbol} name={name} /> : <>{symbol}</>
  }
}
