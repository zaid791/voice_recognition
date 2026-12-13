import { useEffect, useRef, useState } from 'react'
import { BUNKER_IMAGES, type BunkerOutcome } from '../lib/bunkerAssets'
import { soundEngine } from '../lib/soundEffects'
import './CutsceneStage.css'

type Props = {
  outcome: BunkerOutcome
  onComplete: () => void
}

type Particle = {
  x: number
  y: number
  vx: number
  vy: number
  r: number
  life: number
  maxLife: number
  color: string
  kind: 'smoke' | 'spark' | 'confetti' | 'debris'
  rot: number
  vrot: number
}

const CUTSCENE_DURATION_MS = 4500

export function CutsceneStage({ outcome, onComplete }: Props) {
  const isSaved = outcome === 'SAVED'
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [timerLabel, setTimerLabel] = useState(
    isSaved ? 'T-00:00.8' : 'IMPACT IN 0.9S',
  )

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d') ?? null

    let W = 640
    let H = 480
    if (canvas && ctx) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const rect = canvas.getBoundingClientRect()
      W = Math.max(rect.width, 320)
      H = Math.max(rect.height, 240)
      canvas.width = W * dpr
      canvas.height = H * dpr
      ctx.scale(dpr, dpr)
    }

    const particles: Particle[] = []
    const t0 = performance.now()
    let sparkBurstDone = false
    let blastBurstDone = false
    let impactSoundDone = false
    let rafId = 0

    const spawn = (
      x: number,
      y: number,
      vx: number,
      vy: number,
      r: number,
      life: number,
      color: string,
      kind: Particle['kind'],
    ) => {
      particles.push({
        x,
        y,
        vx,
        vy,
        r,
        life,
        maxLife: life,
        color,
        kind,
        rot: Math.random() * 6.28,
        vrot: (Math.random() - 0.5) * 0.25,
      })
    }

    const tick = (now: number) => {
      const elapsed = now - t0
      const t = elapsed / CUTSCENE_DURATION_MS

      if (isSaved) {
        if (t < 0.38) {
          setTimerLabel(`T-00:00.${Math.max(1, Math.ceil((0.38 - t) * 21))}`)
        } else if (t < 0.62) {
          setTimerLabel('CLAMP LOCK // ABORTED!')
        } else {
          setTimerLabel('STATUS // EARTH SAVED')
        }
      } else if (t < 0.35) {
        setTimerLabel(`IMPACT IN ${Math.max(0.1, (0.35 - t) * 2.6).toFixed(1)}S`)
      } else {
        setTimerLabel('FAILSAFE // DETONATED')
      }

      if (t >= 0.36 && !impactSoundDone) {
        impactSoundDone = true
        if (isSaved) soundEngine.playSavedOutcome()
        else soundEngine.playBoomImpact()
      }

      if (ctx) {
        ctx.clearRect(0, 0, W, H)

        if (isSaved) {
          if (t > 0.1 && t < 0.39) {
            for (let i = 0; i < 3; i++) {
              spawn(
                W * 0.34 + (Math.random() - 0.5) * 40,
                H * 0.76,
                (Math.random() - 0.5) * 5,
                -Math.random() * 2.5 - 0.5,
                16 + Math.random() * 22,
                55,
                'rgba(234,236,230,0.75)',
                'smoke',
              )
            }
          }
          if (t >= 0.38 && !sparkBurstDone) {
            sparkBurstDone = true
            for (let i = 0; i < 48; i++) {
              const ang = Math.random() * Math.PI * 2
              const spd = 3 + Math.random() * 11
              spawn(
                W * 0.34,
                H * 0.5,
                Math.cos(ang) * spd,
                Math.sin(ang) * spd,
                3 + Math.random() * 4,
                34,
                Math.random() > 0.4 ? '#FACC15' : '#52E07A',
                'spark',
              )
            }
          }
          if (t > 0.62 && t < 0.96 && Math.random() < 0.75) {
            const colors = ['#FACC15', '#4ADE80', '#38BDF8', '#F97316']
            spawn(
              W * (0.45 + Math.random() * 0.5),
              -10,
              (Math.random() - 0.5) * 3,
              2.5 + Math.random() * 4,
              6 + Math.random() * 5,
              90,
              colors[Math.floor(Math.random() * colors.length)],
              'confetti',
            )
          }
        } else {
          if (t < 0.35) {
            const bombY = H * (0.05 + (t / 0.35) * 0.65)
            for (let i = 0; i < 2; i++) {
              spawn(
                W * 0.5 + (Math.random() - 0.5) * 36,
                bombY - 30,
                (Math.random() - 0.5) * 2,
                -4 - Math.random() * 4,
                4 + Math.random() * 6,
                24,
                '#FACC15',
                'spark',
              )
            }
          }
          if (t >= 0.35 && !blastBurstDone) {
            blastBurstDone = true
            for (let i = 0; i < 85; i++) {
              const ang = -Math.PI + Math.random() * Math.PI
              const spd = 4 + Math.random() * 16
              spawn(
                W * 0.5,
                H * 0.72,
                Math.cos(ang) * spd,
                Math.sin(ang) * spd - 2,
                5 + Math.random() * 9,
                55,
                Math.random() > 0.45 ? '#F97316' : '#DC2626',
                'debris',
              )
            }
          }
        }

        for (let i = particles.length - 1; i >= 0; i--) {
          const p = particles[i]
          p.x += p.vx
          p.y += p.vy
          if (p.kind === 'debris') p.vy += 0.28
          if (p.kind === 'confetti') {
            p.rot += p.vrot
            p.vx *= 0.98
          }
          p.life--
          const alpha = Math.max(0, p.life / p.maxLife)
          ctx.save()
          ctx.globalAlpha = alpha
          if (p.kind === 'confetti') {
            ctx.translate(p.x, p.y)
            ctx.rotate(p.rot)
            ctx.fillStyle = p.color
            ctx.fillRect(-p.r, -p.r * 0.5, p.r * 2, p.r)
          } else {
            ctx.fillStyle = p.color
            ctx.beginPath()
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2)
            ctx.fill()
          }
          ctx.restore()
          if (p.life <= 0) particles.splice(i, 1)
        }
      }

      if (elapsed < CUTSCENE_DURATION_MS) {
        rafId = requestAnimationFrame(tick)
      } else {
        onComplete()
      }
    }

    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [isSaved, onComplete])

  return (
    <div
      className="cs-root"
      role="region"
      aria-label={isSaved ? 'Launch aborted cutscene' : 'Failsafe detonation cutscene'}
    >
      <div className="cs-bar cs-bar--top cs-lb-top">
        <div className="cs-bar__left">
          <span
            className={`cs-dot hazard-pulse ${isSaved ? 'cs-dot--saved' : 'cs-dot--doomed'}`}
            aria-hidden
          />
          <span className={`cs-cam ${isSaved ? 'cs-cam--saved' : 'cs-cam--doomed'}`}>
            {isSaved
              ? 'SILO CAM 04 // LAST-MINUTE ABORT'
              : 'ORBITAL TRACKER // FAILSAFE TRIGGERED'}
          </span>
        </div>
        <span className={`cs-timer ${isSaved ? 'cs-timer--saved' : 'cs-timer--doomed'}`}>
          {timerLabel}
        </span>
      </div>

      <div className="cs-stage">
        {isSaved ? (
          <>
            <div className="cs-layer cs-weave cs-bg-saved">
              <img
                src={BUNKER_IMAGES.csSavedLaunch}
                alt="Cartoon rocket grabbed by claw"
                referrerPolicy="no-referrer"
                className="cs-tj-saved-1"
              />
            </div>
            <div className="cs-layer cs-weave cs-tj-saved-2">
              <img
                src={BUNKER_IMAGES.csSavedHero}
                alt="Cartoon Earth with cape"
                referrerPolicy="no-referrer"
              />
            </div>
            <div className="cs-stamp cs-abort-pro">
              <div className="cs-stamp__box cs-stamp__box--saved">
                <span>ABORTED!</span>
              </div>
            </div>
          </>
        ) : (
          <>
            <div className="cs-layer cs-weave cs-tj-doomed-1 cs-bg-doomed">
              <img
                src={BUNKER_IMAGES.csDoomedDrop}
                alt="Cartoon bomb falling"
                referrerPolicy="no-referrer"
              />
            </div>
            <div className="cs-layer cs-weave cs-tj-doomed-2">
              <img
                src={BUNKER_IMAGES.csDoomedBoom}
                alt="Cartoon mushroom cloud"
                referrerPolicy="no-referrer"
              />
            </div>
            <div className="cs-stamp cs-boom-stamp">
              <div className="cs-stamp__box cs-stamp__box--doomed">
                <span>KA-BOOM!</span>
              </div>
            </div>
          </>
        )}

        <canvas ref={canvasRef} className="cs-canvas" aria-hidden />
        <div className="cs-layer cs-vignette" aria-hidden />
        <div
          className={`cs-layer ${isSaved ? 'cs-flash--saved cs-hitstop' : 'cs-flash--doomed cs-nuke-flash'}`}
          aria-hidden
        />
      </div>

      <div className="cs-bar cs-bar--bot cs-lb-bot">
        <div className="cs-progress-track">
          <div
            className={`cs-progress-fill cs-progress ${isSaved ? 'cs-progress-fill--saved' : 'cs-progress-fill--doomed'}`}
          />
        </div>
        <div className="cs-bot-row">
          <p className={isSaved ? 'cs-line--saved' : 'cs-line--doomed'}>
            {isSaved
              ? 'MISSILE LAUNCH STOPPED AT 0.1s — EARTH IS SAFE!'
              : 'KABOOM! WRONG VOICE DETECTED…'}
          </p>
          <button type="button" className="cs-skip" onClick={onComplete}>
            Skip Cutscene →
          </button>
        </div>
      </div>
    </div>
  )
}
