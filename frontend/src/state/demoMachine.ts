export type DemoPhase = 'idle' | 'listening' | 'judging' | 'saved' | 'doomed'

export type PredictResult = {
  class: number
  label: 'saviour' | 'intruder' | string
  confidence: number
}

export const COPY: Record<DemoPhase, { banner: string; hint?: string }> = {
  idle: {
    banner: 'Speak, Saviour.',
    hint: 'Only World Saviours can authorize the rescue protocol.',
  },
  listening: {
    banner: 'Listening for clearance…',
    hint: 'Hold steady — capturing your voiceprint.',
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
