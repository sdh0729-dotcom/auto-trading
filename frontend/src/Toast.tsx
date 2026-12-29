import { createContext, useCallback, useContext, useRef, useState } from 'react'

type Kind = 'ok' | 'error'
type Item = { id: number; text: string; kind: Kind }
const ToastCtx = createContext<(text: string, kind?: Kind) => void>(() => undefined)
/** `toast('저장했습니다')`: a short message at the bottom that goes away by itself. */
export const useToast = () => useContext(ToastCtx)

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [items, setItems] = useState<Item[]>([])
  const next = useRef(1)
  const toast = useCallback((text: string, kind: Kind = 'ok') => {
    const id = next.current++
    setItems((xs) => [...xs.slice(-2), { id, text, kind }])
    window.setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), kind === 'error' ? 8000 : 4000)
  }, [])
  return (
    <ToastCtx.Provider value={toast}>
      {children}
      <div className="toasts" aria-live="polite" role="status">
        {items.map((x) => (
          <div key={x.id} className={`toast ${x.kind === 'error' ? 'is-error' : ''}`}>
            <span>{x.text}</span>
            <button type="button" aria-label="닫기" onClick={() => setItems((xs) => xs.filter((y) => y.id !== x.id))}>×</button>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  )
}
