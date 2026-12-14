export const BUNKER_IMAGES = {
  bunkerIdle: '/design/bunkerIdle.jpg',
  bunkerAlert: '/design/bunkerAlert.jpg',
  csSavedLaunch: '/design/csSavedLaunch.jpg',
  csSavedHero: '/design/csSavedHero.jpg',
  earthSaved: '/design/earthSaved.jpg',
  csDoomedDrop: '/design/csDoomedDrop.jpg',
  csDoomedBoom: '/design/csDoomedBoom.jpg',
  earthDoomed: '/design/earthDoomed.jpg',
} as const

export type BunkerOutcome = 'SAVED' | 'DOOMED'

export interface VoiceVerdict {
  decision: BunkerOutcome
  verdictLine: string
  transcript: string
}
