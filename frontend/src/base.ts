/** The live app is the same server at /live/...: every address the screens use ("/api/...", "/app/...",
 *  "/login") gets that prefix there. One place does it, so no page has to know. */
const p = window.location.pathname
export const BASE = p === '/live' || p.startsWith('/live/') ? '/live' : ''

/** The path without the /live prefix: what the router matches ("/app/paper"). */
export const appPath = () => window.location.pathname.slice(BASE.length) || '/'

const prefixed = (url: string) => (BASE && url.startsWith('/') && !url.startsWith(`${BASE}/`) && url !== BASE ? BASE + url : url)

export const goto = (url: string) => window.location.assign(prefixed(url))

/** Called once at start: in the live app, requests and link clicks go to /live/... . */
export function installBase() {
  if (!BASE) return
  const real = window.fetch.bind(window)
  window.fetch = (input: RequestInfo | URL, init?: RequestInit) =>
    real(typeof input === 'string' ? prefixed(input) : input, init)
  document.addEventListener('click', (e) => {
    const a = (e.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null
    if (!a || a.hasAttribute('data-mode-link') || e.defaultPrevented || e.button !== 0) return
    const href = a.getAttribute('href') ?? ''
    if (!href.startsWith('/') || href.startsWith('//') || href.startsWith(`${BASE}/`)) return
    e.preventDefault()
    window.location.assign(BASE + href)
  }, true)
}
