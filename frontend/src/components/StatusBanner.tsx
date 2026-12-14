import type { DemoPhase } from '../state/demoMachine'
import { COPY } from '../state/demoMachine'
import { RECORD_SEC } from '../hooks/useMicRecorder'
import './StatusBanner.css'

type BannerPhase = Exclude<DemoPhase, 'cutscene'>

type Props = {
  phase: BannerPhase | 'idle' | 'listening' | 'judging' | 'doomed'
  detail?: string | null
  holdProgress?: number
}

const ICONS: Record<string, string> = {
  idle: 'terminal',
  listening: 'sensors',
  judging: 'radar',
  door: 'radar',
  saved: 'verified',
  doomed: 'warning',
}

export function StatusBanner({ phase, detail, holdProgress = 0 }: Props) {
  const key = (phase in COPY ? phase : 'judging') as keyof typeof COPY
  const copy = COPY[key]
  const hint =
    phase === 'listening'
      ? `KEEP HOLDING • ${(holdProgress * RECORD_SEC).toFixed(1)}S / ${RECORD_SEC.toFixed(1)}S CAPTURED`
      : detail
        ? detail.toUpperCase()
        : copy.hint

  const title =
    phase === 'door' && detail?.includes('FAILSAFE')
      ? 'Intruder! Lockdown triggered!'
      : phase === 'door'
        ? 'Clearance granted! Opening vault…'
        : copy.banner

  return (
    <div
      role="region"
      aria-label="Status banner"
      className={`status-banner status-banner--${phase === 'door' ? 'judging' : phase}`}
    >
      <div className="status-banner__main">
        <span
          className={`material-symbols-outlined status-banner__icon ${
            phase === 'listening' ? 'status-banner__icon--pulse' : ''
          }`}
          aria-hidden
        >
          {ICONS[phase] ?? 'terminal'}
        </span>
        <div className="status-banner__text">
          <h2 className="status-banner__title">{title}</h2>
          <p className="status-banner__hint">{hint}</p>
        </div>
      </div>
      <span
        className={`status-banner__badge status-banner__badge--${
          phase === 'door' ? 'judging' : phase
        }`}
      >
        {phase === 'door' && detail?.includes('FAILSAFE')
          ? 'ALERT'
          : phase === 'door'
            ? 'OPEN'
            : copy.badge}
      </span>
    </div>
  )
}
