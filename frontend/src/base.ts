/** The live app is the same server at /live/...: every address the screens use ("/api/...", "/app/...",
 *  "/login") gets that prefix there. One place does it, so no page has to know. */
const p = window.location.pathname
export const BASE = p === '/live' || p.startsWith('/live/') ? '/live' : ''

/** The path without the /live prefix: what the router matches ("/app/paper"). */
export const appPath = () => window.location.pathname.slice(BASE.length) || '/'

const prefixed = (url: string) => (BASE && url.startsWith('/') && !url.startsWith(`${BASE}/`) && url !== BASE ? BASE + url : url)

/** An address inside this app's own screens (/app, /app/...), in this mode: these move without a page load. */
const isScreen = (full: string) => {
  const base = `${BASE}/app`
  if (!full.startsWith(base)) return false
  const rest = full.slice(base.length)
  return rest === '' || rest[0] === '/' || rest[0] === '?'
}

// ---- client-side navigation: history.pushState + popstate; App re-renders on every change ----
let navCount = 0
const listeners = new Set<() => void>()
export const subscribeNav = (cb: () => void) => { listeners.add(cb); return () => { listeners.delete(cb) } }
/** Changes at every navigation (also back/forward), so a screen can start fresh. */
export const navSnapshot = () => navCount
const changed = () => { navCount += 1; listeners.forEach((f) => f()) }
window.addEventListener('popstate', changed)

/** Move to a screen of this mode without reloading the page. */
function navigate(full: string) {
  window.history.pushState(null, '', full)
  changed()
  window.scrollTo(0, 0)
  window.requestAnimationFrame(() => {
    const h = document.querySelector<HTMLElement>('h1')
    if (h) { h.setAttribute('tabindex', '-1'); h.focus({ preventScroll: true }) }
  })
}

/** Go to an address. A screen of the same mode is a client-side move; anything else (login, the other mode) is a full page load. */
export const goto = (url: string) => {
  const full = prefixed(url)
  if (isScreen(full)) navigate(full)
  else window.location.assign(full)
}

/** Called once at start: in the live app, requests go to /live/...; link clicks to screens of this mode never reload the page. */
export function installBase() {
  if (BASE) {
    const real = window.fetch.bind(window)
    window.fetch = (input: RequestInfo | URL, init?: RequestInit) =>
      real(typeof input === 'string' ? prefixed(input) : input, init)
  }
  document.addEventListener('click', (e) => {
    const a = (e.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null
    if (!a || a.hasAttribute('data-mode-link') || e.defaultPrevented || e.button !== 0) return
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || (a.target && a.target !== '_self') || a.hasAttribute('download')) return
    const href = a.getAttribute('href') ?? ''
    if (!href.startsWith('/') || href.startsWith('//')) return
    const full = prefixed(href)
    if (isScreen(full)) { e.preventDefault(); navigate(full) }
    else if (BASE && !href.startsWith(`${BASE}/`)) { e.preventDefault(); window.location.assign(full) }
  }, true)
}
