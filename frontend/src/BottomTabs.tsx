import { NAV, isCurrent } from './nav'

export default function BottomTabs({ path }: { path: string }) {
  return (
    <nav className="bottom-tabs" aria-label="주요 메뉴">
      {NAV.map((item) => (
        <a key={item.href} href={item.href} aria-current={isCurrent(item, path) ? 'page' : undefined}>
          <item.Icon aria-hidden="true" />
          {item.label}
        </a>
      ))}
    </nav>
  )
}
