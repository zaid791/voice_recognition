import { useEffect, useRef, useState } from 'react'
import { Lottie } from 'lottie-react'
import './FinalePlayer.css'

type Props = {
  kind: 'saved' | 'doomed'
  detail?: string | null
  onTryAgain: () => void
}

export function FinalePlayer({ kind, detail, onTryAgain }: Props) {
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const [useVideo, setUseVideo] = useState(false)

  useEffect(() => {
    setUseVideo(false)
  }, [kind])

  useEffect(() => {
    const src = kind === 'saved' ? '/sfx/saved.mp3' : '/sfx/doomed.mp3'
    const audio = new Audio(src)
    audioRef.current = audio
    audio.volume = 0.75
    audio.play().catch(() => undefined)
    return () => {
      audio.pause()
      audioRef.current = null
    }
  }, [kind])

  const saved = kind === 'saved'

  return (
    <div className={`finale finale--${kind}`}>
      <div className="scrim finale__scrim" aria-hidden />
      <section
        aria-label={saved ? 'Earth Saved Finale' : 'Earth Doomed Finale'}
        className="finale__card"
      >
        <span className={`finale__pill ${saved ? 'finale__pill--saved' : 'finale__pill--doomed'}`}>
          {saved ? 'Clearance Granted • Saviour Verified' : 'KABOOM!'}
        </span>

        <div className="finale__media">
          {useVideo ? (
            <video
              className="finale__video"
              src={`/anim/${kind}.mp4`}
              autoPlay
              muted
              loop
              playsInline
            />
          ) : (
            <Lottie
              src={`/anim/${kind}.json`}
              className="finale__lottie"
              autoplay
              loop
              onError={() => setUseVideo(true)}
            />
          )}
        </div>

        <h2 className={`finale__title ${saved ? 'finale__title--saved' : 'finale__title--doomed'}`}>
          {saved ? 'EARTH SAVED' : 'EARTH DOOMED'}
        </h2>
        <p className="finale__copy">
          {saved
            ? 'Launch aborted with 0.1s to spare! You sounded heroic enough to satisfy our doomsday voiceprint AI.'
            : "Intruder alert! Failsafe button mashed. Don't worry—it's only a Saturday-morning apocalypse."}
        </p>
        {detail ? <p className="finale__detail">{detail}</p> : null}

        <button type="button" className={`finale__retry finale__retry--${kind}`} onClick={onTryAgain}>
          <span className="material-symbols-outlined" aria-hidden>
            replay
          </span>
          <span>Try again</span>
        </button>
      </section>
    </div>
  )
}
