/** Kept for imports; finales now use FinalePlayer's built-in retry. */
type Props = { onClick: () => void }

export function TryAgainButton({ onClick }: Props) {
  return (
    <button type="button" className="finale__retry finale__retry--saved" onClick={onClick}>
      <span className="material-symbols-outlined" aria-hidden>
        replay
      </span>
      <span>Try again</span>
    </button>
  )
}
