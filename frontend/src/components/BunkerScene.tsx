import './BunkerScene.css'

type Props = {
  listening?: boolean
}

export function BunkerScene({ listening = false }: Props) {
  return (
    <div className={`bunker ${listening ? 'bunker--live' : ''}`} aria-hidden>
      <svg viewBox="0 0 800 360" className="bunker__svg" role="img">
        <defs>
          <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#3a4533" />
            <stop offset="100%" stopColor="#1c2218" />
          </linearGradient>
          <radialGradient id="glow" cx="50%" cy="45%" r="40%">
            <stop offset="0%" stopColor={listening ? '#7cff9a' : '#e8b923'} stopOpacity="0.55" />
            <stop offset="100%" stopColor="transparent" />
          </radialGradient>
        </defs>

        <rect width="800" height="360" fill="url(#wall)" />
        <rect x="0" y="0" width="800" height="28" fill="#0d0f0b" />
        <rect
          x="0"
          y="0"
          width="800"
          height="28"
          fill="url(#hazard)"
          opacity="0.95"
        />
        {/* hazard via pattern-like stripes */}
        {Array.from({ length: 20 }).map((_, i) => (
          <rect
            key={i}
            x={i * 46}
            y="0"
            width="22"
            height="28"
            fill="#e8b923"
            transform={`skewX(-25) translate(${i % 2 === 0 ? 8 : 0},0)`}
          />
        ))}

        {/* door frame */}
        <rect x="250" y="70" width="300" height="250" rx="8" fill="#12150f" stroke="#e8b923" strokeWidth="6" />
        <rect x="270" y="90" width="260" height="210" rx="4" fill="#24301f" />
        <circle className="bunker__eye" cx="400" cy="180" r="36" fill="#0a0c08" stroke="#7cff9a" strokeWidth="4" />
        <circle className="bunker__pupil" cx="400" cy="180" r="14" fill="#7cff9a" />
        <ellipse cx="400" cy="250" rx="70" ry="18" fill="url(#glow)" />

        {/* CRT side panel */}
        <rect x="40" y="100" width="160" height="120" rx="6" fill="#0d120c" stroke="#7cff9a" strokeWidth="3" />
        <text x="120" y="140" textAnchor="middle" fill="#7cff9a" fontFamily="IBM Plex Mono, monospace" fontSize="14">
          GLOBE-LINK
        </text>
        <circle cx="120" cy="185" r="28" fill="#1a3040" stroke="#5ec8ff" strokeWidth="3" />
        <circle cx="112" cy="180" r="8" fill="#3d8c5a" />
        <circle cx="128" cy="188" r="10" fill="#2f6b9a" />

        <rect x="600" y="100" width="160" height="120" rx="6" fill="#0d120c" stroke="#e8b923" strokeWidth="3" />
        <text x="680" y="145" textAnchor="middle" fill="#e8b923" fontFamily="IBM Plex Mono, monospace" fontSize="13">
          ROSTER
        </text>
        <text x="680" y="175" textAnchor="middle" fill="#b7c0a8" fontFamily="IBM Plex Mono, monospace" fontSize="11">
          SAVIOURS ONLY
        </text>
        <text x="680" y="195" textAnchor="middle" fill="#7cff9a" fontFamily="IBM Plex Mono, monospace" fontSize="11">
          VOICE AUTH
        </text>
      </svg>
    </div>
  )
}
