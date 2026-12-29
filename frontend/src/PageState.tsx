import { Banner } from '@astryxdesign/core/Banner'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'

/** What a screen shows before it has its data: loading, a server problem (with a retry), or nothing to show. */
export default function PageState({ title, state, failed, empty, onRetry }: {
  title?: string; state: 'loading' | 'ready' | 'error'; failed?: boolean; empty?: string; onRetry?: () => void
}) {
  return (
    <Stack className="pg">
      {title && <Heading level={1}>{title}</Heading>}
      {state === 'error' || failed
        ? <Banner role="alert" status="error" title="서버에 연결하지 못했습니다"
            description="잠시 뒤 다시 시도해 주십시오." endContent={onRetry ? <Button label="다시 시도" onClick={onRetry} /> : undefined} />
        : empty ? <Text color="secondary">{empty}</Text>
        : <Text color="secondary" role="status">{state === 'loading' ? '확인하는 중입니다' : '불러오는 중입니다'}</Text>}
    </Stack>
  )
}

/** One label / value line (label on the left, value on the right). */
export function KeyValueRow({ label, children, color }: { label: React.ReactNode; children: React.ReactNode; color?: string }) {
  return <Stack direction="horizontal" justify="between" gap={3}><Text color="secondary">{label}</Text><span style={{ color }}>{children}</span></Stack>
}

/** "마지막 갱신 14:32:05 [새로고침]" for a screen that polls. */
export function RefreshBar({ updatedAt, onRefresh, busy }: { updatedAt: Date | null; onRefresh: () => void; busy?: boolean }) {
  const t = updatedAt?.toLocaleTimeString('ko-KR', { hour12: false })
  return (
    <Stack direction="horizontal" gap={2} align="center" wrap="wrap">
      <Text type="supporting" color="secondary" aria-live="off">{t ? `마지막 갱신 ${t}` : '불러오는 중'}</Text>
      <Button label="새로고침" size="sm" variant="ghost" isLoading={busy} onClick={onRefresh} />
    </Stack>
  )
}
