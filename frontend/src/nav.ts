import {
  ChartBarIcon, BanknotesIcon, CpuChipIcon, MagnifyingGlassIcon, ArrowsRightLeftIcon, Cog6ToothIcon, ShieldCheckIcon,
} from '@heroicons/react/24/outline'

export type NavItem = {
  label: string
  href: string
  Icon: typeof ChartBarIcon
  /** true: already in this new app; false: still the old page (full page load) */
  migrated: boolean
  /** compact label for the phone's bottom tabs */
  short?: string
}

// The old pages keep their addresses until each one is moved (spec 2026-12-18-ui-redesign-design.md).
export const NAV: NavItem[] = [
  { label: '성적', href: '/app', Icon: ChartBarIcon, migrated: true },
  { label: '내 계좌', short: '계좌', href: '/app/real', Icon: BanknotesIcon, migrated: true },
  { label: 'AI 계좌', short: 'AI', href: '/app/ai', Icon: CpuChipIcon, migrated: true },
  { label: '종목', href: '/app/stocks', Icon: MagnifyingGlassIcon, migrated: true },
  { label: '모의 계좌', short: '모의', href: '/app/paper', Icon: ArrowsRightLeftIcon, migrated: true },
  { label: '자동', href: '/app/auto', Icon: Cog6ToothIcon, migrated: true },
]

const STOCK_PAGES = ['/app/stocks', '/app/watchlist', '/app/basket', '/app/signals']

export const LIVE_NAV: NavItem = { label: '실전 설정', short: '설정', href: '/app/live', Icon: ShieldCheckIcon, migrated: true }

/** The live app has no AI accounts, auto rules or score page: only what real orders need. */
export const LIVE_ITEMS: NavItem[] = [
  NAV[1], NAV[3],
  { ...NAV[4], label: '실전 주문', short: '주문' },
  { ...NAV[5], label: '실전 자동', short: '자동' },
  LIVE_NAV,
]

/** `live`: the live app's home (/app) shows the order screen, so that item is the current one there. */
export const isCurrent = (item: NavItem, path: string, live = false) =>
  live && (path === '/app' || path === '/app/') ? item.href === '/app/paper'
  : item.href === '/app' ? path === '/app' || path === '/app/'
  : item.href === '/app/paper' ? path.startsWith('/app/paper') || path.startsWith('/app/orders')
  : item.href === '/app/stocks' ? STOCK_PAGES.some((p) => path.startsWith(p))
  : path.startsWith(item.href)
