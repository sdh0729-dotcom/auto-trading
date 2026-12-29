import { NAV, LIVE_ITEMS, isCurrent } from './nav'

export default function BottomTabs({ path, live }: { path: string; live?: boolean }) {
  return (
    <nav className="bottom-tabs" aria-label="주요 메뉴">
      {(live ? LIVE_ITEMS : NAV).map((item) => (
        <a key={item.href} href={item.href} aria-label={item.label} aria-current={isCurrent(item, path, live) ? 'page' : undefined}>
          <item.Icon aria-hidden="true" />
          {item.short ?? item.label}
        </a>
      ))}
    </nav>
  )
}
