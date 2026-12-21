import { goto, appPath } from './base'
import { useEffect, useState } from 'react'
import { AppShell } from '@astryxdesign/core/AppShell'
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from '@astryxdesign/core/SideNav'
import { Button } from '@astryxdesign/core/Button'
import { getSession, logout } from './api'
import { NAV, LIVE_ITEMS, isCurrent } from './nav'
import BottomTabs from './BottomTabs'
import Dashboard from './pages/Dashboard'
import AiAccounts from './pages/AiAccounts'
import Stocks from './pages/Stocks'
import Paper from './pages/Paper'
import Orders from './pages/Orders'
import Auto from './pages/Auto'
import Live from './pages/Live'
import Real from './pages/Real'
import StockDetail from './pages/StockDetail'

// the two cautions every paper screen carries (the same words as the engine's STOP_NOTE and WATCH_NOTE)
const PAPER_NOTES = [
  '손절은 지정가라 급락하면 체결되지 않거나 손실이 더 클 수 있습니다',
  '모의 자동 매도는 Mac과 앱이 켜져 있을 때만 감시합니다(실전의 토스 서버 감시와 다릅니다)',
]

export default function App() {
  const path = appPath()
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading')
  const [mode, setMode] = useState<'paper' | 'live'>('paper')

  useEffect(() => {
    getSession()
      .then((s) => {
        if (s === null) goto('/login')
        else {
          setMode(s.mode === 'live' ? 'live' : 'paper')
          setState('ready')
        }
      })
      .catch(() => setState('error'))
  }, [])

  // phone card tables: copy each column header onto its cells so CSS can print it as a label
  useEffect(() => {
    const label = () => document.querySelectorAll('table').forEach((t) => {
      const heads = Array.from(t.querySelectorAll('thead th')).map((h) => h.textContent?.trim() ?? '')
      t.querySelectorAll('tbody tr').forEach((r) => Array.from(r.children).forEach((c, i) => {
        if (heads[i] !== undefined && c.getAttribute('data-label') !== heads[i]) c.setAttribute('data-label', heads[i])
      }))
    })
    label()
    const mo = new MutationObserver(label)
    mo.observe(document.body, { childList: true, subtree: true })
    return () => mo.disconnect()
  }, [])

  const detail = path.match(/^\/app\/stocks\/([^/]+)\/?$/)
  const tab = path.match(/^\/app\/(stocks|watchlist|basket|signals)\/?$/)?.[1]
  const body = path.startsWith('/app/real') ? <Real state={state} />
    : path.startsWith('/app/ai') ? <AiAccounts state={state} />
    : path.startsWith('/app/paper') ? <Paper state={state} />
    : path.startsWith('/app/orders') ? <Orders state={state} />
    : path.startsWith('/app/live') && mode === 'live' ? <Live state={state} />
    : path.startsWith('/app/auto') ? <Auto state={state} />
    : detail && state === 'ready' ? <StockDetail symbol={decodeURIComponent(detail[1])} />
    : tab ? <Stocks state={state} tab={tab} />
    : mode === 'live' ? <Paper state={state} />
    : <Dashboard state={state} />

  const side = (
    <SideNav
      aria-label="주요 메뉴"
      footer={<Button label="로그아웃" variant="ghost" onClick={logout} />}
      header={<SideNavHeading heading="자동매매" subheading={mode === 'live' ? '실전 운용' : '모의 운용'} />}
    >
      <SideNavSection title="메뉴" isHeaderHidden>
        {(mode === 'live' ? LIVE_ITEMS : NAV).map((item) => (
          <SideNavItem
            key={item.href}
            label={item.label}
            href={item.href}
            icon={<item.Icon width={20} height={20} />}
            isSelected={isCurrent(item, path)}
          />
        ))}
      </SideNavSection>
    </SideNav>
  )

  return (
    <AppShell sideNav={side} mobileNav={false} contentPadding={0}>
      <div className="mode-tabs" role="navigation" aria-label="모의와 실전">
        <a data-mode-link href="/app" aria-current={mode === 'paper' ? 'page' : undefined}>모의</a>
        <a data-mode-link href="/live/app" className="live" aria-current={mode === 'live' ? 'page' : undefined}>실전</a>
      </div>
      {mode === 'live' && (
        <div className="live-bar" role="status">
          실전 계좌 앱입니다. 실제 돈이 오가며, 켜기·한도는 "실전 설정"에서 PIN으로 정합니다.
        </div>
      )}
      <div className="page-pad-bottom">
        {body}
      </div>
      {mode === 'paper' && /^\/app\/(paper|orders|auto|ai)/.test(path) && (
        <div className="page paper-notes">{PAPER_NOTES.map((n) => <p key={n}>{n}</p>)}</div>
      )}
      <div className="phone-logout"><Button label="로그아웃" variant="ghost" size="sm" onClick={logout} /></div>
      <BottomTabs path={path} live={mode === 'live'} />
    </AppShell>
  )
}
