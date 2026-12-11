import { useEffect, useRef } from 'react'
import './FinalePlayer.css'

type Props = {
  kind: 'saved' | 'doomed'
}

/** Cartoon CSS finales for v1; swap in Lottie JSON under public/anim/ later. */
export function FinalePlayer({ kind }: Props) {
  const audioRef = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    const src = kind === 'saved' ? '/sfx/saved.mp3' : '/sfx/doomed.mp3'
    const audio = new Audio(src)
    audioRef.current = audio
    audio.volume = 0.7
    audio.play().catch(() => {
      /* autoplay may be blocked until gesture — ignore */
    })
    return () => {
      audio.pause()
      audioRef.current = null
    }
  }, [kind])

  if (kind === 'saved') {
    return (
      <div className="finale finale--saved" role="img" aria-label="Earth saved animation">
        <div className="finale__burst" />
        <div className="finale__earth finale__earth--happy">🌎</div>
        <p className="finale__title">EARTH SAVED</p>
        <p className="finale__sub">The Saviours came through.</p>
      </div>
    )
  }

  return (
    <div className="finale finale--doomed" role="img" aria-label="Cartoon doom animation">
      <div className="finale__cloud">💥</div>
      <div className="finale__earth finale__earth--toast">🌎</div>
      <p className="finale__title">KABOOM</p>
      <p className="finale__sub">EARTH DOOMED — cartoon edition</p>
    </div>
  )
}
