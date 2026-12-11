import { useEffect, useRef, useState } from 'react'
import { Lottie } from 'lottie-react'
import './FinalePlayer.css'

type Props = {
  kind: 'saved' | 'doomed'
}

export function FinalePlayer({ kind }: Props) {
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
    audio.play().catch(() => {
      /* gesture / missing file */
    })
    return () => {
      audio.pause()
      audioRef.current = null
    }
  }, [kind])

  const title = kind === 'saved' ? 'EARTH SAVED' : 'KABOOM'
  const sub =
    kind === 'saved' ? 'The Saviours came through.' : 'EARTH DOOMED — cartoon edition'

  return (
    <div
      className={`finale finale--${kind}`}
      role="img"
      aria-label={kind === 'saved' ? 'Earth saved animation' : 'Cartoon doom animation'}
    >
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
      <p className="finale__title">{title}</p>
      <p className="finale__sub">{sub}</p>
    </div>
  )
}
