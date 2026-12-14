import type { PredictResult } from '../state/demoMachine'

const API_BASE = import.meta.env.VITE_API_BASE ?? '/api'

export type HealthResponse = {
  ok: boolean
  model: string
  device: string
  checkpoint: string
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error(`health ${res.status}`)
  return res.json()
}

export async function predictAudio(
  blob: Blob,
  filename = 'capture.webm',
): Promise<PredictResult> {
  const body = new FormData()
  body.append('audio', blob, filename)
  const res = await fetch(`${API_BASE}/predict`, { method: 'POST', body })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(text || `predict ${res.status}`)
  }
  const data = await res.json()
  return {
    class: data.class as number | null,
    label: data.label as string,
    verdict: data.verdict as PredictResult['verdict'],
    confidence: data.confidence as number,
    p_allowed: data.p_allowed as number,
    threshold: data.threshold as number,
  }
}
