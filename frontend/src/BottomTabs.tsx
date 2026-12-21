import { NAV, LIVE_NAV, isCurrent } from './nav'

export default function BottomTabs({ path, live }: { path: string; live?: boolean }) {
  return (
    <nav className="bottom-tabs" aria-label="주요 메뉴">
      {(live ? [...NAV, LIVE_NAV] : NAV).map((item) => (
        <a key={item.href} href={item.href} aria-current={isCurrent(item, path) ? 'page' : undefined}>
          <item.Icon aria-hidden="true" />
          {item.label}
        </a>
      ))}
    </nav>
  )
}
