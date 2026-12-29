import { createContext, useContext } from 'react'
import { BASE } from './base'

export type Mode = 'paper' | 'live'
/** The app's mode, known at once from the address (/live/...), then confirmed by the session in App. */
export const ModeCtx = createContext<Mode>(BASE ? 'live' : 'paper')
export const useMode = () => useContext(ModeCtx)

/** A PIN is exactly six digits; anything else is stopped here so a typo never costs a lock-out try. */
export const pinOk = (p: string) => /^\d{6}$/.test(p)
export const PIN_MSG = 'PIN 6자리 숫자를 먼저 입력해 주십시오'
