export type DemoPhase =
  | 'idle'
  | 'listening'
  | 'judging'
  | 'door'
  | 'cutscene'
  | 'saved'
  | 'doomed'

export type PredictResult = {
  class: number
  label: 'saviour' | 'intruder' | string
  confidence: number
}

export const COPY: Record<
  Exclude<DemoPhase, 'cutscene'>,
  { banner: string; hint: string; badge: string; crt: string }
> = {
  idle: {
    banner: 'Speak, Saviour.',
    hint: 'GATE 07 SEALED • PRESS & HOLD MIC FOR 3.0S',
    badge: 'STANDBY',
    crt: 'World Saviour Access // CRT-07',
  },
  listening: {
    banner: 'Listening for clearance…',
    hint: 'KEEP HOLDING • CAPTURE IN PROGRESS',
    badge: 'LIVE',
    crt: 'World Saviour Access // MIC HOT',
  },
  judging: {
    banner: 'Verifying voiceprint…',
    hint: 'BINARY MODEL DECISION PENDING',
    badge: 'SCAN',
    crt: 'World Saviour Access // SCANNING',
  },
  door: {
    banner: 'Clearance granted! Opening vault…',
    hint: 'VAULT SEAL DISENGAGED',
    badge: 'OPEN',
    crt: 'World Saviour Access // SCANNING',
  },
  saved: {
    banner: 'Clearance granted.',
    hint: 'SAVIOUR VERIFIED',
    badge: 'CLEAR',
    crt: 'World Saviour Access // OPEN',
  },
  doomed: {
    banner: 'Intruder detected.',
    hint: 'FAILSAFE ENGAGED',
    badge: 'ALERT',
    crt: 'World Saviour Access // LOCKOUT',
  },
}

export function phaseFromPredict(result: PredictResult): 'saved' | 'doomed' {
  return result.class === 1 || result.label === 'saviour' ? 'saved' : 'doomed'
}

export function verdictFromPredict(result: PredictResult) {
  const saved = phaseFromPredict(result) === 'saved'
  return {
    decision: (saved ? 'SAVED' : 'DOOMED') as 'SAVED' | 'DOOMED',
    verdictLine: saved
      ? 'Launch aborted with 0.1s to spare! You sounded heroic enough to satisfy our doomsday voiceprint AI.'
      : "Intruder alert! Failsafe button mashed. Don't worry—it's only a Saturday-morning apocalypse.",
    transcript: `${result.label} · ${(result.confidence * 100).toFixed(1)}%`,
  }
}
