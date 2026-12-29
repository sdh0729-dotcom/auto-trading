import { useState } from 'react'
import { SegmentedControl, SegmentedControlItem } from '@astryxdesign/core/SegmentedControl'

type Acct = { name: string; title: string }
/** d1..d5 are the short-term (단타) accounts; everything else is swing (스윙). */
export const isShort = (name: string) => /^d\d/.test(name)
export const shortName = (title: string) => title.split(' ')[0]
const rest = (title: string) => title.split(' ').slice(1).join(' ')

/** Ten accounts as two groups (swing / short-term) with a chip per account that shows its strategy name. */
export default function AccountPicker({ accounts, value, onChange, label = '계좌 선택' }: {
  accounts: Acct[]; value: string; onChange: (name: string) => void; label?: string
}) {
  const swing = accounts.filter((a) => !isShort(a.name)), short = accounts.filter((a) => isShort(a.name))
  const current = accounts.find((a) => a.name === value)
  const [group, setGroup] = useState<'swing' | 'short'>(current && isShort(current.name) ? 'short' : 'swing')
  const both = swing.length > 0 && short.length > 0
  const g = !both ? (short.length ? 'short' : 'swing') : group
  const list = g === 'short' ? short : swing
  return (
    <div className="acct-groups">
      {both && (
        <SegmentedControl label="계좌 묶음" value={g} onChange={(v) => {
          setGroup(v as 'swing' | 'short')
          const first = (v === 'short' ? short : swing)[0]
          if (first && !(current && isShort(current.name) === (v === 'short'))) onChange(first.name)
        }} size="sm">
          <SegmentedControlItem value="swing" label={`스윙 (${swing.length})`} />
          <SegmentedControlItem value="short" label={`단타 (${short.length})`} />
        </SegmentedControl>
      )}
      <div className="acct-chips" role="group" aria-label={label}>
        {list.map((a) => (
          <button key={a.name} type="button" className="acct-chip" aria-pressed={a.name === value} onClick={() => onChange(a.name)}>
            <b>{shortName(a.title)}</b>
            {rest(a.title) && <span>{rest(a.title)}</span>}
          </button>
        ))}
      </div>
    </div>
  )
}
