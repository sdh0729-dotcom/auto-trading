import { useState } from 'react'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'
import type { TableColumn } from '@astryxdesign/core/Table'
import DataTable from './DataTable'

/** Long logs show the newest few; the rest opens on demand. */
export function useShown<T>(rows: T[], n = 5) {
  const [all, setAll] = useState(false)
  const shown = all ? rows : rows.slice(0, n)
  const toggle = rows.length > n
    ? <Button label={all ? '접기' : `더 보기 (${rows.length - n}건 더)`} size="sm" variant="ghost" onClick={() => setAll(!all)} />
    : null
  return { shown, toggle }
}

/** The one log table: newest `n` rows, a "더 보기" button for the rest. `rows` null = unreadable ("확인 불가").
 *  With a `title` it is a panel of its own; without, it sits inside the caller's panel. */
export default function LogTable<T extends Record<string, unknown>>({ title, rows, empty, columns, n = 5 }: {
  title?: string; rows: T[] | null; empty: string; columns: TableColumn<T & { id: string }>[]; n?: number
}) {
  const { shown, toggle } = useShown(rows ?? [], n)
  const table = (
    <>
      <DataTable data={shown.map((r, i) => ({ ...r, id: String(i) }))} idKey="id" density="compact"
        emptyState={<Text color="secondary">{rows === null ? '확인 불가' : empty}</Text>} columns={columns} />
      {toggle}
    </>
  )
  return title
    ? <Stack gap={2} className="panel"><Heading level={3}>{title}</Heading>{table}</Stack>
    : table
}
