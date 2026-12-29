import { useEffect, useRef } from 'react'
import { Table, type TableProps } from '@astryxdesign/core/Table'

/** The design system's Table, plus the phone card layout's labels: every body cell gets its column header as
 *  `data-label` (CSS prints it in front of the value), and a table whose first column is a time keeps that column as
 *  a normal row. Done here, once per render of this table, instead of one observer watching the whole page. */
export default function DataTable<T extends Record<string, unknown>>(props: TableProps<T>) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const t = box.current?.querySelector('table')
    if (!t) return
    const heads = Array.from(t.querySelectorAll('thead th')).map((h) => h.textContent?.trim() ?? '')
    if (/^(시각|날짜|체결|시간)$/.test(heads[0] ?? '')) t.setAttribute('data-first-time', '')
    else t.removeAttribute('data-first-time')
    t.querySelectorAll('tbody tr').forEach((r) => Array.from(r.children).forEach((c, i) => {
      if (heads[i] !== undefined && c.getAttribute('data-label') !== heads[i]) c.setAttribute('data-label', heads[i])
    }))
  })
  return <div ref={box} style={{ display: 'contents' }}><Table {...props} /></div>
}
