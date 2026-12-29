import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'
import { Button } from '@astryxdesign/core/Button'
import { Heading } from '@astryxdesign/core/Heading'
import { Stack } from '@astryxdesign/core/Stack'
import { Text } from '@astryxdesign/core/Text'
import { apiGet } from './api'
import { PIN_MSG, pinOk, useMode } from './mode'

const field: React.CSSProperties = { padding: '10px 12px', fontSize: 16, width: '100%', boxSizing: 'border-box',
  border: '1px solid var(--color-border-secondary, #d1d5db)', borderRadius: 8 }

/** A six-digit PIN box: digits only, never autofilled. */
export function PinInput({ value, onChange, inputRef, id }: {
  value: string; onChange: (v: string) => void; inputRef?: React.Ref<HTMLInputElement>; id?: string
}) {
  return <input id={id} ref={inputRef} style={field} type="password" inputMode="numeric" maxLength={6} autoComplete="off"
    value={value} onChange={(e) => onChange(e.target.value.replace(/\D/g, ''))} aria-label="PIN 6자리" placeholder="PIN 6자리" />
}

/** What the confirm runs with the PIN: null = done (the dialog closes), else the reason (shown in the dialog). */
export type PinRun = (pin: string) => Promise<string | null>
type Ask = { summary: React.ReactNode; run: PinRun; title?: string; confirmLabel?: string; destructive?: boolean
  /** false: no PIN needed this time, run at once (errors go to `fail`) */
  needPin?: boolean; fail?: (reason: string) => void }
type Gate = { ask: (a: Ask) => void }
const GateCtx = createContext<Gate>({ ask: () => undefined })
/** `ask` shows the change summary and takes the PIN in a dialog (live app); the paper app has no PIN and just runs. */
export const usePinGate = () => useContext(GateCtx)

function PinDialog({ a, onClose }: { a: Ask; onClose: () => void }) {
  const [pin, setPin] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [lock, setLock] = useState(0)
  const box = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLInputElement>(null)
  const alive = useRef(true)
  useEffect(() => () => { alive.current = false }, [])

  useEffect(() => {
    const before = document.activeElement as HTMLElement | null
    input.current?.focus()
    return () => before?.focus?.()
  }, [])
  // the countdown of a PIN lock, so the button says when it works again
  useEffect(() => {
    if (lock <= 0) return
    const t = window.setTimeout(() => setLock(lock - 1), 1000)
    return () => window.clearTimeout(t)
  }, [lock])

  const submit = async (e?: React.FormEvent) => {
    e?.preventDefault()
    if (busy || lock > 0) return
    if (!pinOk(pin)) { setErr(PIN_MSG); return }
    setBusy(true); setErr(null)
    let why: string | null
    try { why = await a.run(pin) } catch { why = '서버에 연결하지 못했습니다. 처리됐는지 화면을 새로 고쳐 확인해 주십시오' }
    if (!alive.current) return
    setBusy(false)
    if (why === null) { onClose(); return }
    setErr(why); setPin('')
    if (why.includes('잠')) {
      const r = await apiGet<{ pin_locked_for?: number }>('/api/live/settings').catch(() => null)
      if (alive.current && r) setLock(Number(r.body?.pin_locked_for) || 0)
    }
    input.current?.focus()
  }

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') { e.stopPropagation(); if (!busy) onClose(); return }
    if (e.key !== 'Tab' || !box.current) return
    const items = Array.from(box.current.querySelectorAll<HTMLElement>('input, button')).filter((x) => !(x as HTMLButtonElement).disabled)
    if (items.length === 0) return
    const first = items[0], last = items[items.length - 1]
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus() }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus() }
  }

  return (
    <div className="pin-backdrop" onKeyDown={onKey}>
      <div className="pin-dialog" role="dialog" aria-modal="true" aria-labelledby="pin-title" ref={box}>
        <form onSubmit={submit}><Stack gap={3}>
          <Heading level={2} id="pin-title">{a.title ?? 'PIN 확인'}</Heading>
          <div className="pin-summary">{a.summary}</div>
          <PinInput value={pin} onChange={setPin} inputRef={input} />
          {lock > 0 && <Text color="secondary" role="alert">PIN이 잠겨 있습니다. {lock}초 뒤에 다시 시도할 수 있습니다.</Text>}
          {err && <Text role="alert" style={{ color: '#b91c1c', fontWeight: 600 }}>{err}</Text>}
          <Stack direction="horizontal" gap={2} justify="end">
            <Button label="취소" type="button" variant="ghost" isDisabled={busy} onClick={onClose} />
            <Button label={lock > 0 ? `${lock}초 뒤 가능` : (a.confirmLabel ?? '확인')} type="submit"
              variant={a.destructive ? 'destructive' : 'primary'} isLoading={busy} isDisabled={lock > 0} />
          </Stack>
        </Stack></form>
      </div>
    </div>
  )
}

export function PinGateProvider({ children }: { children: React.ReactNode }) {
  const live = useMode() === 'live'
  const [open, setOpen] = useState<Ask | null>(null)
  const ask = useCallback((a: Ask) => {
    if (!live || a.needPin === false) {
      a.run('').then((why) => { if (why) a.fail?.(why) }).catch(() => a.fail?.('서버에 연결하지 못했습니다. 처리됐는지 화면을 새로 고쳐 확인해 주십시오'))
      return
    }
    setOpen(a)
  }, [live])
  return (
    <GateCtx.Provider value={{ ask }}>
      {children}
      {open && <PinDialog a={open} onClose={() => setOpen(null)} />}
    </GateCtx.Provider>
  )
}
