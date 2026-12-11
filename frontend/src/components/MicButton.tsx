import { useRef } from 'react'
import './MicButton.css'

type Props = {
  disabled?: boolean
  holding?: boolean
  judging?: boolean
  onHoldStart: () => void
  onHoldEnd: () => void
}

export function MicButton({
  disabled,
  holding,
  judging,
  onHoldStart,
  onHoldEnd,
}: Props) {
  const activePtr = useRef<number | null>(null)

  const label = judging
    ? 'Verifying…'
    : holding
      ? 'Keep holding…'
      : 'Hold to speak (3s)'

  return (
    <button
      type="button"
      className={`mic-btn ${holding ? 'mic-btn--busy' : ''} ${judging ? 'mic-btn--judging' : ''}`}
      disabled={disabled || judging}
      onContextMenu={(e) => e.preventDefault()}
      onPointerDown={(e) => {
        if (disabled || judging) return
        e.preventDefault()
        activePtr.current = e.pointerId
        e.currentTarget.setPointerCapture(e.pointerId)
        onHoldStart()
      }}
      onPointerUp={(e) => {
        if (activePtr.current !== e.pointerId) return
        activePtr.current = null
        try {
          e.currentTarget.releasePointerCapture(e.pointerId)
        } catch {
          /* already released */
        }
        onHoldEnd()
      }}
      onPointerCancel={(e) => {
        if (activePtr.current !== e.pointerId) return
        activePtr.current = null
        onHoldEnd()
      }}
    >
      {label}
    </button>
  )
}
