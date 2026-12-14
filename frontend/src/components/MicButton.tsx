import { RECORD_SEC } from '../hooks/useMicRecorder'
import './MicButton.css'

const RING_C = 364.4

type Props = {
  disabled?: boolean
  holding?: boolean
  judging?: boolean
  progress?: number
  onHoldStart: () => void
  onHoldEnd: () => void
}

export function MicButton({
  disabled,
  holding,
  judging,
  progress = 0,
  onHoldStart,
  onHoldEnd,
}: Props) {
  const label = judging
    ? 'Verifying voiceprint…'
    : holding
      ? 'Keep holding…'
      : `Hold to speak (${RECORD_SEC}s)`

  const offset = RING_C * (1 - Math.min(1, Math.max(0, progress)))

  return (
    <div className={`mic-dock ${holding ? 'mic-dock--hot' : ''} ${judging ? 'mic-dock--judging' : ''}`}>
      {holding ? (
        <div className="mic-waves" aria-hidden>
          <span className="mic-waves__bar wave-1" />
          <span className="mic-waves__bar wave-2" />
          <span className="mic-waves__bar wave-3" />
        </div>
      ) : null}

      <div className="mic-wrap">
        {!holding && !judging ? (
          <span className="mic-pulse" aria-hidden />
        ) : null}
        {holding ? <span className="mic-ripple" aria-hidden /> : null}

        <svg
          className={`mic-ring ${judging ? 'mic-ring--spin' : ''}`}
          viewBox="0 0 128 128"
          aria-hidden
        >
          {judging ? (
            <circle
              cx="64"
              cy="64"
              r="58"
              fill="none"
              stroke="#52E07A"
              strokeWidth="8"
              strokeDasharray="16 10"
            />
          ) : (
            <>
              <circle
                cx="64"
                cy="64"
                r="58"
                fill="none"
                stroke="#272C26"
                strokeWidth={holding ? 10 : 8}
              />
              <circle
                cx="64"
                cy="64"
                r="58"
                fill="none"
                stroke="#F5C400"
                strokeWidth={holding ? 10 : 8}
                strokeLinecap="round"
                strokeDasharray={RING_C}
                strokeDashoffset={offset}
              />
            </>
          )}
        </svg>

        <button
          type="button"
          className={`mic-btn ${holding ? 'mic-btn--hot' : ''} ${judging ? 'mic-btn--judging' : ''}`}
          disabled={disabled || judging}
          aria-label={label}
          onContextMenu={(e) => e.preventDefault()}
          onPointerDown={(e) => {
            if (disabled || judging) return
            e.preventDefault()
            e.currentTarget.setPointerCapture(e.pointerId)
            onHoldStart()
          }}
          onPointerUp={onHoldEnd}
          onPointerCancel={onHoldEnd}
        >
          <span className="material-symbols-outlined mic-btn__icon" aria-hidden>
            {judging ? 'hourglass_top' : holding ? 'graphic_eq' : 'mic'}
          </span>
        </button>
      </div>

      {holding ? (
        <div className="mic-waves" aria-hidden>
          <span className="mic-waves__bar wave-3" />
          <span className="mic-waves__bar wave-2" />
          <span className="mic-waves__bar wave-1" />
        </div>
      ) : null}

      <span className={`mic-label ${holding ? 'mic-label--hot' : ''} ${judging ? 'mic-label--scan' : ''}`}>
        {label}
      </span>
    </div>
  )
}
