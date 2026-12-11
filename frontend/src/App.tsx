import { useCallback, useEffect, useRef, useState } from 'react'
import { fetchHealth } from './api/client'
import { BunkerScene } from './components/BunkerScene'
import { FinalePlayer } from './components/FinalePlayer'
import { MicButton } from './components/MicButton'
import { StatusBanner } from './components/StatusBanner'
import { TryAgainButton } from './components/TryAgainButton'
import { useMicRecorder } from './hooks/useMicRecorder'
import { usePredict } from './hooks/usePredict'
import {
  type DemoPhase,
  type PredictResult,
  phaseFromPredict,
} from './state/demoMachine'
import './styles/global.css'

export default function App() {
  const [phase, setPhase] = useState<DemoPhase>('idle')
  const [apiOk, setApiOk] = useState<boolean | null>(null)
  const [modelName, setModelName] = useState<string>('')
  const [last, setLast] = useState<PredictResult | null>(null)
  const [captureInfo, setCaptureInfo] = useState<string | null>(null)
  const sessionRef = useRef(0)
  const {
    start,
    waitForCapture,
    releaseEarly,
    cancel,
    holding,
    error: micError,
    setError: setMicError,
  } = useMicRecorder()
  const { run: runPredict, error: predictError, setError: setPredictError } = usePredict()

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setApiOk(true)
        setModelName(h.model)
      })
      .catch(() => setApiOk(false))
  }, [])

  const reset = useCallback(() => {
    sessionRef.current += 1
    cancel()
    setPhase('idle')
    setLast(null)
    setCaptureInfo(null)
    setMicError(null)
    setPredictError(null)
  }, [cancel, setMicError, setPredictError])

  const onHoldStart = useCallback(async () => {
    if (apiOk === false || phase === 'judging' || holding) return
    setMicError(null)
    setPredictError(null)
    setCaptureInfo(null)
    const session = ++sessionRef.current
    try {
      // Register before start() so early-release / 3s completion cannot miss the waiter
      const capturePromise = waitForCapture()
      await start()
      if (session !== sessionRef.current) return
      setPhase('listening')
      const { blob, filename, durationMs } = await capturePromise
      if (session !== sessionRef.current) return
      setCaptureInfo(
        `captured ${(blob.size / 1024).toFixed(1)} KB · ${(durationMs / 1000).toFixed(1)}s · ${filename}`,
      )
      setPhase('judging')
      const result = await runPredict(blob, filename)
      if (session !== sessionRef.current) return
      setLast(result)
      setPhase(phaseFromPredict(result))
    } catch {
      if (session !== sessionRef.current) return
      setPhase('idle')
      setMicError((prev) => prev ?? 'Could not access microphone')
    }
  }, [
    apiOk,
    phase,
    holding,
    start,
    waitForCapture,
    runPredict,
    setMicError,
    setPredictError,
  ])

  const onHoldEnd = useCallback(() => {
    // Early release cancels; a full 3s hold auto-submits while still pressed
    releaseEarly()
  }, [releaseEarly])

  const finale = phase === 'saved' || phase === 'doomed'
  const detail =
    last && finale
      ? `${last.label} · confidence ${(last.confidence * 100).toFixed(1)}%` +
        (captureInfo ? ` · ${captureInfo}` : '')
      : micError || predictError
        ? null
        : captureInfo && phase === 'judging'
          ? captureInfo
          : apiOk === false
            ? 'API offline — start: uvicorn demo_api.main:app --port 8000'
            : apiOk
              ? `model online: ${modelName}`
              : 'checking API…'

  return (
    <div className="app-shell">
      <div className="panel">
        <div className="hazard-bar" />
        <div className="main-stage">
          <div className="header-row">
            <div>
              <h1 className="brand">Bunker 7</h1>
              <p className="subtitle">World Saviour Access</p>
            </div>
          </div>

          <StatusBanner
            phase={phase}
            detail={
              micError || predictError
                ? micError || predictError
                : detail
            }
          />

          {finale ? (
            <>
              <FinalePlayer kind={phase as 'saved' | 'doomed'} />
              <div style={{ display: 'flex', justifyContent: 'center' }}>
                <TryAgainButton onClick={reset} />
              </div>
            </>
          ) : (
            <>
              <BunkerScene listening={holding || phase === 'listening'} />
              <div style={{ display: 'flex', justifyContent: 'center' }}>
                <MicButton
                  disabled={apiOk === false}
                  holding={holding}
                  judging={phase === 'judging'}
                  onHoldStart={() => {
                    void onHoldStart()
                  }}
                  onHoldEnd={onHoldEnd}
                />
              </div>
            </>
          )}
        </div>
        <div className="hazard-bar" />
      </div>
    </div>
  )
}
