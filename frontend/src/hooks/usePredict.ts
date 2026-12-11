import { useCallback, useState } from 'react'
import { predictAudio } from '../api/client'
import type { PredictResult } from '../state/demoMachine'

export function usePredict() {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [last, setLast] = useState<PredictResult | null>(null)

  const run = useCallback(async (blob: Blob, filename = 'capture.webm') => {
    setLoading(true)
    setError(null)
    try {
      const result = await predictAudio(blob, filename)
      setLast(result)
      return result
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Prediction failed'
      setError(msg)
      throw e
    } finally {
      setLoading(false)
    }
  }, [])

  return { run, loading, error, last, setError }
}
