import { Text } from '@astryxdesign/core/Text'
import { commas, wonWords } from './format'

const field: React.CSSProperties = { padding: '10px 12px', fontSize: 16, width: '100%', boxSizing: 'border-box',
  border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }

/** A won amount box: shows 1,234,567 while typing and "123만 4,567 원" under it. `value` and `onChange` carry plain digits,
 *  so what the server receives never has a comma in it. `words: false` for counts and prices that need no unit hint. */
export default function AmountInput({ value, onChange, label, placeholder, words = true }: {
  value: string; onChange: (digits: string) => void; label: string; placeholder?: string; words?: boolean
}) {
  const digits = value.replace(/\D/g, '')
  return (
    <>
      <input style={field} inputMode="numeric" value={commas(value)} placeholder={placeholder} aria-label={label}
        onChange={(e) => onChange(e.target.value.replace(/\D/g, ''))} />
      {words && digits !== '' && Number(digits) >= 10000 && <Text type="supporting" color="secondary">{wonWords(Number(digits))}</Text>}
    </>
  )
}
