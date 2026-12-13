import './VoiceprintScanner.css'

export function VoiceprintScanner() {
  return (
    <section className="vp-scan" aria-label="Bunker 7 Voiceprint Scanner">
      <span className="vp-scan__title">VOICEPRINT MATCHING</span>
      <div className="vp-scan__bars" aria-hidden>
        {Array.from({ length: 8 }).map((_, i) => (
          <div key={i} className={`vp-scan__bar vp-scan__bar--${(i % 5) + 1}`} />
        ))}
      </div>
      <span className="vp-scan__sub">SAVIOUR OR INTRUDER?</span>
    </section>
  )
}
