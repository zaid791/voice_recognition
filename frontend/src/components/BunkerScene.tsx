import { BUNKER_IMAGES } from '../lib/bunkerAssets'
import './BunkerScene.css'

type Props = {
  listening?: boolean
  judging?: boolean
  door?: boolean
  doorOpen?: boolean
  outcome?: 'SAVED' | 'DOOMED' | null
}

export function BunkerScene({
  listening,
  judging,
  door,
  doorOpen,
  outcome,
}: Props) {
  const alert = Boolean(listening || judging || door)
  const cameraClass = [
    'bunker-cam',
    listening ? 'bunker-cam--listen' : '',
    door && outcome === 'DOOMED' ? 'bunker-cam--shake' : '',
    judging || door ? 'bunker-cam--zoom' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div className="bunker-scene" aria-hidden>
      <div className={cameraClass}>
        <img
          className={`bunker-scene__img ${judging ? 'bunker-scene__img--dim' : ''}`}
          src={alert ? BUNKER_IMAGES.bunkerAlert : BUNKER_IMAGES.bunkerIdle}
          alt=""
          referrerPolicy="no-referrer"
        />

        {alert ? (
          <div className="bunker-crt crt-power-on">
            <span>
              {listening
                ? 'MIC LIVE'
                : judging
                  ? 'SCANNING'
                  : outcome === 'SAVED'
                    ? 'UNLOCKED!'
                    : 'INTRUDER!'}
            </span>
            <div className="bunker-crt__bars">
              <i className="vp-bar-1" />
              <i className="vp-bar-2" />
              <i className="vp-bar-3" />
              <i className="vp-bar-4" />
            </div>
          </div>
        ) : null}

        {door && outcome === 'SAVED' ? (
          <>
            <div className="bunker-open-glow">
              <div className="bunker-open-glow__ring">
                <span className="comic-text-shadow">OPEN!</span>
              </div>
            </div>
            <div
              className={`bunker-door bunker-door--l ${doorOpen ? 'bunker-door--open' : ''}`}
            />
            <div
              className={`bunker-door bunker-door--r ${doorOpen ? 'bunker-door--open' : ''}`}
            />
            <div className="bunker-wheel vault-wheel-unlock" />
          </>
        ) : null}

        <div
          className={`bunker-pulse ${
            door && outcome === 'DOOMED'
              ? 'bunker-pulse--alert hazard-pulse'
              : listening || judging
                ? 'bunker-pulse--warn hazard-pulse'
                : ''
          }`}
        />
      </div>
    </div>
  )
}
