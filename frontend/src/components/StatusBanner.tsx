import type { DemoPhase } from '../state/demoMachine'
import { COPY } from '../state/demoMachine'
import './StatusBanner.css'

type Props = {
  phase: DemoPhase
  detail?: string | null
}

export function StatusBanner({ phase, detail }: Props) {
  const copy = COPY[phase]
  return (
    <div className={`status status--${phase}`}>
      <p className="status__banner">{copy.banner}</p>
      {copy.hint && <p className="status__hint">{copy.hint}</p>}
      {detail && <p className="status__detail">{detail}</p>}
    </div>
  )
}
