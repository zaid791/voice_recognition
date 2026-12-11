import './MicButton.css'

type Props = {
  disabled?: boolean
  busy?: boolean
  onClick: () => void
}

export function MicButton({ disabled, busy, onClick }: Props) {
  return (
    <button
      type="button"
      className={`mic-btn ${busy ? 'mic-btn--busy' : ''}`}
      disabled={disabled || busy}
      onClick={onClick}
    >
      {busy ? 'Capturing…' : 'Hold the line — Speak'}
    </button>
  )
}
