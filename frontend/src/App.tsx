import { useEffect, useState } from 'react'
import { AppShell } from '@astryxdesign/core/AppShell'
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from '@astryxdesign/core/SideNav'
import { getSession } from './api'
import { NAV, isCurrent } from './nav'
import BottomTabs from './BottomTabs'
import Dashboard from './pages/Dashboard'
import AiAccounts from './pages/AiAccounts'
import Stocks from './pages/Stocks'
import Paper from './pages/Paper'
import Orders from './pages/Orders'
import Auto from './pages/Auto'
import Real from './pages/Real'
import StockDetail from './pages/StockDetail'

export default function App() {
  const path = window.location.pathname
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading')

  useEffect(() => {
    getSession()
      .then((s) => {
        if (s === null) window.location.assign('/login')
        else setState('ready')
      })
      .catch(() => setState('error'))
  }, [])

  const detail = path.match(/^\/app\/stocks\/([^/]+)\/?$/)
  const tab = path.match(/^\/app\/(stocks|watchlist|basket|signals)\/?$/)?.[1]
  const body = path.startsWith('/app/real') ? <Real state={state} />
    : path.startsWith('/app/ai') ? <AiAccounts state={state} />
    : path.startsWith('/app/paper') ? <Paper state={state} />
    : path.startsWith('/app/orders') ? <Orders state={state} />
    : path.startsWith('/app/auto') ? <Auto state={state} />
    : detail && state === 'ready' ? <StockDetail symbol={decodeURIComponent(detail[1])} />
    : tab ? <Stocks state={state} tab={tab} />
    : <Dashboard state={state} />

  const side = (
    <SideNav
      aria-label="주요 메뉴"
      header={<SideNavHeading heading="자동매매" subheading="모의 운용" />}
    >
      <SideNavSection title="메뉴" isHeaderHidden>
        {NAV.map((item) => (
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
      <div className="page-pad-bottom">
        {body}
      </div>
      <BottomTabs path={path} />
    </AppShell>
  )
}
