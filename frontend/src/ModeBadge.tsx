/** A small badge at the top of each screen saying which kind of money / account it is. */
export type BadgeKind = 'live-order' | 'live-view' | 'paper-mine' | 'paper-ai'
const TEXT: Record<BadgeKind, string> = {
  'live-order': '실전 주문', 'live-view': '실계좌 조회', 'paper-mine': '내 모의', 'paper-ai': 'AI 모의',
}
export default function ModeBadge({ kind }: { kind: BadgeKind }) {
  return <span className={`mode-badge ${kind.startsWith('live') ? 'is-live' : 'is-paper'}`}>{TEXT[kind]}</span>
}
