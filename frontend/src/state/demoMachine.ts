export type DemoPhase = 'idle' | 'listening' | 'judging' | 'saved' | 'doomed'

export type PredictResult = {
  class: number
  label: 'saviour' | 'intruder' | string
  confidence: number
}

export const COPY: Record<DemoPhase, { banner: string; hint?: string }> = {
  idle: {
    banner: 'Speak, Saviour.',
    hint: 'Hold the button and speak for a full 3 seconds.',
  },
  listening: {
    banner: 'Listening for clearance…',
    hint: 'Keep holding — do not release until the 3 seconds finish.',
  },
  judging: {
    banner: 'Verifying voiceprint…',
    hint: 'Cross-checking the Saviour roster.',
  },
  saved: {
    banner: 'Clearance granted. Initiating rescue.',
    hint: 'EARTH SAVED',
  },
  doomed: {
    banner: 'Intruder detected. Failsafe engaged.',
    hint: 'EARTH DOOMED',
  },
}

export function phaseFromPredict(result: PredictResult): 'saved' | 'doomed' {
  return result.class === 1 || result.label === 'saviour' ? 'saved' : 'doomed'
}
