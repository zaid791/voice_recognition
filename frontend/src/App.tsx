import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchHealth } from './api/client'
import { BunkerScene } from './components/BunkerScene'
import { CutsceneStage } from './components/CutsceneStage'
import { FinaleCard } from './components/FinaleCard'
import { MicButton } from './components/MicButton'
import { StatusBanner } from './components/StatusBanner'
import { VoiceprintScanner } from './components/VoiceprintScanner'
import { RECORD_MS, RECORD_SEC, useMicRecorder } from './hooks/useMicRecorder'
import { usePredict } from './hooks/usePredict'
import { soundEngine } from './lib/soundEffects'
import {
  COPY,
  type DemoPhase,
  type PredictResult,
  RETRY_HINT,
  verdictFromPredict,
} from './state/demoMachine'
import './styles/global.css'
import './styles/dummy-motion.css'

export default function App() {
  const [phase, setPhase] = useState<DemoPhase>('idle')
  const [apiOk, setApiOk] = useState<boolean | null>(null)
  const [modelName, setModelName] = useState('')
  const [last, setLast] = useState<PredictResult | null>(null)
  const [holdProgress, setHoldProgress] = useState(0)
  const [muted, setMuted] = useState(false)
  const [vaultOpen, setVaultOpen] = useState(false)
  const sessionRef = useRef(0)
  const progressTimer = useRef<number | null>(null)
  const doorTimer = useRef<number | null>(null)
  const {
    start,
    waitForCapture,
    releaseEarly,
    cancel,
    holding,
    error: micError,
    setError: setMicError,
  } = useMicRecorder()
  const { run: runPredict, error: predictError, setError: setPredictError } =
    usePredict()

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setApiOk(true)
        setModelName(h.model)
      })
      .catch(() => setApiOk(false))
  }, [])

  useEffect(() => {
    return () => {
      if (doorTimer.current) window.clearTimeout(doorTimer.current)
    }
  }, [])

  const clearProgress = useCallback(() => {
    if (progressTimer.current != null) {
      window.clearInterval(progressTimer.current)
      progressTimer.current = null
    }
    setHoldProgress(0)
  }, [])

  const reset = useCallback(() => {
    sessionRef.current += 1
    cancel()
    clearProgress()
    if (doorTimer.current) window.clearTimeout(doorTimer.current)
    setVaultOpen(false)
    setPhase('idle')
    setLast(null)
    setMicError(null)
    setPredictError(null)
  }, [cancel, clearProgress, setMicError, setPredictError])

  const enterFinaleFlow = useCallback(
    (result: PredictResult, session: number) => {
      setLast(result)
      const saved = result.class === 1 || result.label === 'saviour'
      if (saved) soundEngine.playSavedOutcome()
      else soundEngine.playDoomedOutcome()

      setPhase('door')
      setVaultOpen(false)
      if (saved) {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => setVaultOpen(true))
        })
      }
      doorTimer.current = window.setTimeout(() => {
        if (session !== sessionRef.current) return
        setPhase('cutscene')
      }, saved ? 950 : 850)
    },
    [],
  )

  const onHoldStart = useCallback(async () => {
    if (apiOk === false || phase !== 'idle' || holding) return
    soundEngine.playHoldStart()
    setMicError(null)
    setPredictError(null)
    const session = ++sessionRef.current
    const startedAt = Date.now()
    let lastTick = 0
    progressTimer.current = window.setInterval(() => {
      const elapsed = Date.now() - startedAt
      const p = Math.min(1, elapsed / RECORD_MS)
      setHoldProgress(p)
      const sec = Math.floor(elapsed / 1000)
      if (sec > lastTick && sec <= RECORD_SEC - 1) {
        lastTick = sec
        soundEngine.playSecondTick(sec)
      }
    }, 40)

    try {
      const capturePromise = waitForCapture()
      await start()
      if (session !== sessionRef.current) return
      setPhase('listening')
      const { blob, filename } = await capturePromise
      if (session !== sessionRef.current) return
      clearProgress()
      setPhase('judging')
      soundEngine.playScanStart()
      const result = await runPredict(blob, filename)
      if (session !== sessionRef.current) return
      const retry = RETRY_HINT[result.verdict]
      if (retry) {
        // not sure / nothing said: the door stays shut, ask for another take
        setPhase('idle')
        setPredictError(retry)
        return
      }
      enterFinaleFlow(result, session)
    } catch {
      if (session !== sessionRef.current) return
      clearProgress()
      setPhase('idle')
      setMicError((prev) => prev ?? `Hold full ${RECORD_SEC.toFixed(1)}s — or check microphone`)
    }
  }, [
    apiOk,
    phase,
    holding,
    start,
    waitForCapture,
    runPredict,
    clearProgress,
    enterFinaleFlow,
    setMicError,
    setPredictError,
  ])

  const onHoldEnd = useCallback(() => {
    if (phase === 'listening' || phase === 'idle') {
      releaseEarly()
      clearProgress()
    }
  }, [releaseEarly, phase, clearProgress])

  const verdict = last ? verdictFromPredict(last) : null
  const doorOutcome = verdict?.decision ?? null
  const inBunker =
    phase === 'idle' ||
    phase === 'listening' ||
    phase === 'judging' ||
    phase === 'door'

  const bannerPhase: Exclude<DemoPhase, 'cutscene'> =
    phase === 'cutscene' ? 'judging' : phase === 'door'
      ? doorOutcome === 'DOOMED'
        ? 'doomed'
        : 'door'
      : phase

  const detail =
    micError || predictError
      ? micError || predictError
      : apiOk === false
        ? 'API offline — uvicorn demo_api.main:app --port 8000'
        : apiOk
          ? `model online: ${modelName}`
          : 'checking API…'

  if (phase === 'cutscene' && verdict) {
    return (
      <CutsceneStage
        outcome={verdict.decision}
        onComplete={() => {
          setPhase(verdict.decision === 'SAVED' ? 'saved' : 'doomed')
        }}
      />
    )
  }

  if ((phase === 'saved' || phase === 'doomed') && verdict) {
    return (
      <FinaleCard
        verdict={verdict}
        detail={detail}
        onTryAgain={reset}
        onReplayCutscene={() => setPhase('cutscene')}
      />
    )
  }

  return (
    <div
      className={`app-shell ${phase === 'listening' ? 'app-shell--listening' : ''}`}
    >
      <div className="hazard-stripe hazard-stripe--top" aria-hidden />

      <div className="stage">
        {inBunker ? (
          <>
            <BunkerScene
              listening={holding || phase === 'listening'}
              judging={phase === 'judging'}
              door={phase === 'door'}
              doorOpen={vaultOpen}
              outcome={doorOutcome}
            />
            <div
              className={
                phase === 'listening'
                  ? 'scrim scrim-alert'
                  : phase === 'judging' || phase === 'door'
                    ? 'scrim scrim-judging'
                    : 'scrim scrim-bunker'
              }
              aria-hidden
            />

            <button
              type="button"
              className="mute-btn"
              aria-label={muted ? 'Unmute' : 'Mute'}
              onClick={() => {
                const next = !muted
                setMuted(next)
                soundEngine.setMuted(next)
              }}
            >
              <span className="material-symbols-outlined" aria-hidden>
                {muted ? 'volume_off' : 'volume_up'}
              </span>
            </button>

            <div className="hud-top">
              <header className="brand-block">
                <h1 className="brand">BUNKER 7</h1>
                <p
                  className={`crt-chip ${
                    phase === 'listening' ? 'crt-chip--hot' : 'crt-chip--flicker'
                  }`}
                >
                  {COPY[bannerPhase].crt}
                </p>
              </header>
              <StatusBanner
                phase={
                  phase === 'door'
                    ? doorOutcome === 'DOOMED'
                      ? 'doomed'
                      : 'judging'
                    : (phase as 'idle' | 'listening' | 'judging')
                }
                detail={
                  phase === 'door'
                    ? doorOutcome === 'SAVED'
                      ? 'VAULT SEAL DISENGAGED • LAUNCH INTERCEPTING'
                      : 'FAILSAFE PROTOCOL ENGAGED'
                    : micError || predictError
                      ? detail
                      : phase === 'idle'
                        ? detail
                        : null
                }
                holdProgress={holdProgress}
              />
            </div>

            {phase === 'judging' || phase === 'door' ? (
              <VoiceprintScanner />
            ) : null}

            <div className="dock">
              <MicButton
                disabled={apiOk === false}
                holding={holding || phase === 'listening'}
                judging={phase === 'judging' || phase === 'door'}
                progress={holdProgress}
                onHoldStart={() => {
                  void onHoldStart()
                }}
                onHoldEnd={onHoldEnd}
              />
            </div>
          </>
        ) : null}
      </div>

      <div className="hazard-stripe hazard-stripe--bottom" aria-hidden />
    </div>
  )
}
