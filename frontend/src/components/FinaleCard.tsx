import { useState } from 'react'
import { BUNKER_IMAGES, type VoiceVerdict } from '../lib/bunkerAssets'
import './FinaleCard.css'

type Props = {
  verdict: VoiceVerdict
  detail?: string | null
  onTryAgain: () => void
  onReplayCutscene: () => void
}

export function FinaleCard({
  verdict,
  detail,
  onTryAgain,
  onReplayCutscene,
}: Props) {
  const isSaved = verdict.decision === 'SAVED'
  const [theaterKey, setTheaterKey] = useState(0)

  return (
    <main className={`fc-root ${isSaved ? 'fc-root--saved' : 'fc-root--doomed'}`}>
      <img
        className="fc-bg"
        src={isSaved ? BUNKER_IMAGES.earthSaved : BUNKER_IMAGES.earthDoomed}
        alt={isSaved ? 'Cartoon Earth saved' : 'Cartoon mushroom cloud'}
        referrerPolicy="no-referrer"
      />
      <div
        className={`fc-scrim ${isSaved ? 'fc-scrim--saved' : 'fc-scrim--doomed'}`}
        aria-hidden
      />

      <section
        aria-label={isSaved ? 'Earth Saved Finale' : 'Earth Doomed Finale'}
        className={`fc-card finale-pop ${isSaved ? 'fc-card--saved' : 'fc-card--doomed'}`}
      >
        <span className={`fc-pill ${isSaved ? 'fc-pill--saved' : 'fc-pill--doomed'}`}>
          {isSaved ? 'Clearance Granted • Saviour Verified' : 'KABOOM!'}
        </span>

        <div
          key={theaterKey}
          className="fc-theater"
          title="Click to restart mini-theater"
          onClick={() => setTheaterKey((k) => k + 1)}
        >
          {isSaved ? (
            <>
              <img
                src={BUNKER_IMAGES.csSavedLaunch}
                alt=""
                referrerPolicy="no-referrer"
                className="tj-saved-1"
              />
              <img
                src={BUNKER_IMAGES.csSavedHero}
                alt=""
                referrerPolicy="no-referrer"
                className="tj-saved-2"
              />
              <div className="fc-stamp fc-stamp--saved anim-abort">
                <span>ABORTED!</span>
              </div>
              <div className="fc-flash fc-flash--saved tj-hitstop" aria-hidden />
            </>
          ) : (
            <>
              <img
                src={BUNKER_IMAGES.csDoomedDrop}
                alt=""
                referrerPolicy="no-referrer"
                className="tj-doomed-1"
              />
              <img
                src={BUNKER_IMAGES.csDoomedBoom}
                alt=""
                referrerPolicy="no-referrer"
                className="tj-doomed-2"
              />
              <div className="fc-stamp fc-stamp--doomed anim-boom">
                <span>KA-BOOM!</span>
              </div>
              <div className="fc-flash fc-flash--doomed tj-nuke-flash" aria-hidden />
            </>
          )}
        </div>

        <h2 className={`fc-title ${isSaved ? 'fc-title--saved' : 'fc-title--doomed'}`}>
          {isSaved ? 'EARTH SAVED' : 'EARTH DOOMED'}
        </h2>
        <p className="fc-copy">{verdict.verdictLine}</p>
        {detail ? <p className="fc-heard">{detail}</p> : null}
        {verdict.transcript ? (
          <p className="fc-heard">CRT-07 HEARD: “{verdict.transcript}”</p>
        ) : null}

        <div className="fc-actions">
          <button
            type="button"
            className={`fc-btn ${isSaved ? 'fc-btn--saved' : 'fc-btn--doomed'}`}
            onClick={onTryAgain}
          >
            <span className="material-symbols-outlined" aria-hidden>
              replay
            </span>
            Try again
          </button>
          <button type="button" className="fc-btn fc-btn--ghost" onClick={onReplayCutscene}>
            <span className="material-symbols-outlined" aria-hidden>
              movie
            </span>
            Cutscene
          </button>
        </div>
      </section>
    </main>
  )
}
