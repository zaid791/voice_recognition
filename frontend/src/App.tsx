import { useCallback, useEffect, useState } from 'react'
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
  const { record, error: micError, setError: setMicError } = useMicRecorder()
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
    setPhase('idle')
    setLast(null)
    setMicError(null)
    setPredictError(null)
  }, [setMicError, setPredictError])

  const onSpeak = useCallback(async () => {
    setMicError(null)
    setPredictError(null)
    setPhase('listening')
    try {
      const listenSfx = new Audio('/sfx/listen.mp3')
      listenSfx.volume = 0.55
      listenSfx.play().catch(() => undefined)
      const { blob, filename } = await record(3000)
      setPhase('judging')
      const result = await runPredict(blob, filename)
      setLast(result)
      setPhase(phaseFromPredict(result))
    } catch {
      setPhase('idle')
    }
  }, [record, runPredict, setMicError, setPredictError])

  const busy = phase === 'listening' || phase === 'judging'
  const finale = phase === 'saved' || phase === 'doomed'
  const detail =
    last && finale
      ? `${last.label} · confidence ${(last.confidence * 100).toFixed(1)}%`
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
              <BunkerScene listening={phase === 'listening'} />
              <div style={{ display: 'flex', justifyContent: 'center' }}>
                <MicButton disabled={apiOk === false} busy={busy} onClick={onSpeak} />
              </div>
            </>
          )}
        </div>
        <div className="hazard-bar" />
      </div>
    </div>
  )
}
