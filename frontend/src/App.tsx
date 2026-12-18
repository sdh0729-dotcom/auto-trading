import { useEffect, useState } from 'react'
import { AppShell } from '@astryxdesign/core/AppShell'
import { SideNav, SideNavHeading, SideNavItem, SideNavSection } from '@astryxdesign/core/SideNav'
import { getSession } from './api'
import { NAV, isCurrent } from './nav'
import BottomTabs from './BottomTabs'
import Dashboard from './pages/Dashboard'
import AiAccounts from './pages/AiAccounts'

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
        {path.startsWith('/app/ai') ? <AiAccounts state={state} /> : <Dashboard state={state} />}
      </div>
      <BottomTabs path={path} />
    </AppShell>
  )
}
