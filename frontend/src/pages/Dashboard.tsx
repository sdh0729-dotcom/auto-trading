import { Card } from '@astryxdesign/core/Card'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'

// Step 1 only proves the frame works (login, shell, nav). The real dashboard is step 2.
export default function Dashboard({ state }: { state: 'loading' | 'ready' | 'error' }) {
  const text =
    state === 'loading' ? '확인하는 중입니다' :
    state === 'ready' ? '새 화면 뼈대가 연결되었습니다. 성적 대시보드는 다음 단계에서 채웁니다.' :
    '서버에 연결하지 못했습니다. 잠시 뒤 다시 열어 주십시오.'
  return (
    <Stack padding={6} gap={4}>
      <Heading level={1}>대시보드</Heading>
      <Card>
        <Text>{text}</Text>
      </Card>
    </Stack>
  )
}
