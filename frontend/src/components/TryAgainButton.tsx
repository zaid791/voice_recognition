import './TryAgainButton.css'

type Props = {
  onClick: () => void
}

export function TryAgainButton({ onClick }: Props) {
  return (
    <button type="button" className="try-again" onClick={onClick}>
      Return to bunker
    </button>
  )
}
