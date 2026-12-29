import {
  ChartBarIcon, BanknotesIcon, CpuChipIcon, MagnifyingGlassIcon, ArrowsRightLeftIcon, Cog6ToothIcon, ShieldCheckIcon,
} from '@heroicons/react/24/outline'

export type NavItem = {
  label: string
  href: string
  Icon: typeof ChartBarIcon
  /** compact label for the phone's bottom tabs */
  short?: string
}

export const NAV: NavItem[] = [
  { label: '성적', href: '/app', Icon: ChartBarIcon },
  { label: '내 계좌', short: '계좌', href: '/app/real', Icon: BanknotesIcon },
  { label: 'AI 계좌', short: 'AI', href: '/app/ai', Icon: CpuChipIcon },
  { label: '종목', href: '/app/stocks', Icon: MagnifyingGlassIcon },
  { label: '모의 계좌', short: '모의', href: '/app/paper', Icon: ArrowsRightLeftIcon },
  { label: '자동', href: '/app/auto', Icon: Cog6ToothIcon },
]

const STOCK_PAGES = ['/app/stocks', '/app/watchlist', '/app/basket', '/app/signals']

export const LIVE_NAV: NavItem = { label: '실전 설정', short: '설정', href: '/app/live', Icon: ShieldCheckIcon }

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
