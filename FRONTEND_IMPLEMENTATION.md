# Bunker 7 — Frontend Implementation Plan

**Companion to:** `FRONTEND_BRIEF.md`  
**Goal:** Local cartoon demo — bunker UI → mic → model → Saved / Doomed finale  

---

## 1. Target folder structure

```text
voice_recognition/
├── FRONTEND_BRIEF.md                 # product + locked decisions
├── FRONTEND_IMPLEMENTATION.md        # this file
├── demo_api/                         # FastAPI inference service
│   ├── __init__.py
│   ├── main.py                       # app, CORS, routes
│   ├── predict.py                    # wav bytes → spectrogram → class
│   ├── schemas.py                    # response models
│   └── README.md                     # how to run the API
├── frontend/                         # Vite + React + TypeScript
│   ├── package.json
│   ├── vite.config.ts
│   ├── index.html
│   ├── ATTRIBUTION.md                # Lottie + SFX licenses
│   ├── public/
│   │   ├── anim/
│   │   │   ├── saved.json            # Lottie (or saved.webm)
│   │   │   └── doomed.json           # Lottie (or doomed.webm)
│   │   ├── sfx/
│   │   │   ├── listen.mp3
│   │   │   ├── saved.mp3
│   │   │   └── doomed.mp3
│   │   └── favicon.svg
│   └── src/
│       ├── main.tsx
│       ├── App.tsx                   # state machine shell
│       ├── vite-env.d.ts
│       ├── styles/
│       │   ├── global.css
│       │   └── tokens.css            # colors, fonts
│       ├── components/
│       │   ├── BunkerScene.tsx       # SVG/CSS bunker (idle/listen)
│       │   ├── MicButton.tsx
│       │   ├── StatusBanner.tsx      # copy for each phase
│       │   ├── WaveformPulse.tsx     # optional listening cue
│       │   ├── FinalePlayer.tsx      # Lottie or <video> Saved/Doomed
│       │   └── TryAgainButton.tsx
│       ├── hooks/
│       │   ├── useMicRecorder.ts     # getUserMedia + MediaRecorder
│       │   └── usePredict.ts         # POST /predict
│       ├── api/
│       │   └── client.ts             # fetch helpers, base URL
│       ├── state/
│       │   └── demoMachine.ts        # idle | listening | judging | saved | doomed
│       └── assets/                   # optional inline SVG fragments
├── models/                           # gitignored — place depth_4.pt (or best) here
├── src/                              # existing training / preprocess (unchanged core)
│   └── model/load_demo.py
└── README.md                         # add “Live demo (Bunker 7)” section
```

**Also update repo root `.gitignore`:**

```text
frontend/node_modules/
frontend/dist/
demo_api/__pycache__/
```

---

## 2. Architecture (runtime)

```text
Browser (Vite React)
  │  getUserMedia → MediaRecorder (webm/wav)
  │  POST multipart audio
  ▼
FastAPI  demo_api/
  │  decode → mono 16 kHz → ~3 s → log-mel 64×188
  │  load_model_for_demo(models/….pt)
  │  softmax / argmax
  ▼
JSON { "class": 0|1, "label": "saviour"|"intruder", "confidence": 0.93 }
  │
  ▼
UI branches → FinalePlayer (saved | doomed) + SFX
```

**Dev ports (suggested):**
- API: `http://127.0.0.1:8000`
- UI: `http://127.0.0.1:5173` (Vite proxies `/api` → `8000`)

---

## 3. Phased plan

### Phase 0 — Prep (½ day)

| # | Task | Done when |
|---|------|-----------|
| 0.1 | Confirm checkpoint path (e.g. `models/depth_4.pt`) + matching config | File loads via `load_model_for_demo` |
| 0.2 | Add `fastapi`, `uvicorn`, `python-multipart` to requirements (or `demo_api/requirements.txt`) | `pip install` works |
| 0.3 | Extend `.gitignore` for `node_modules`, `dist` | Clean `git status` |

### Phase 1 — API skeleton (1 day)

| # | Task | Done when |
|---|------|-----------|
| 1.1 | Create `demo_api/main.py` with CORS for localhost:5173 | `GET /health` → `{ "ok": true, "model": "…" }` |
| 1.2 | Implement audio decode + preprocess aligned with training | Unit smoke: known wav → tensor shape `(1,1,64,188)` |
| 1.3 | `POST /predict` returns class + label + confidence | curl with a sample wav succeeds |
| 1.4 | `demo_api/README.md` with run command | Copy-paste works |

**Health response example:**
```json
{ "ok": true, "model": "depth_4", "device": "cpu" }
```

**Predict response example:**
```json
{ "class": 1, "label": "saviour", "confidence": 0.91 }
```

### Phase 2 — Frontend shell + bunker (1–2 days)

| # | Task | Done when |
|---|------|-----------|
| 2.1 | `npm create vite@latest frontend -- --template react-ts` | App runs |
| 2.2 | Tokens + global cartoon styles | Looks on-theme without finale yet |
| 2.3 | `demoMachine` states + `App.tsx` wiring | Can click through Idle→Listening→Judging→Saved/Doomed with **mock** predict |
| 2.4 | `BunkerScene` SVG/CSS for idle + listening | Mic CTA + hazard/bunker vibe |
| 2.5 | Vite proxy `/api` → FastAPI | No CORS pain in dev |

### Phase 3 — Mic + real predict (1 day)

| # | Task | Done when |
|---|------|-----------|
| 3.1 | `useMicRecorder` (~2–3 s capture) | Records and stops cleanly |
| 3.2 | `usePredict` uploads blob | Errors surfaced in UI banner |
| 3.3 | Map `class === 1` → saved, else → doomed | Live teammate vs other voice test |

### Phase 4 — Finales + audio (1–2 days)

| # | Task | Done when |
|---|------|-----------|
| 4.1 | Source Lottie (or WebM) for saved + doomed | Files in `public/anim/` |
| 4.2 | `FinalePlayer` plays correct asset full-screen | Try again returns to Idle |
| 4.3 | SFX wired (listen / saved / doomed) + mute toggle optional | Sounds fire once per finale |
| 4.4 | `frontend/ATTRIBUTION.md` filled | Licenses listed |

### Phase 5 — Polish + docs (½–1 day)

| # | Task | Done when |
|---|------|-----------|
| 5.1 | Copy from brief (Bunker 7 lines) | Idle / listen / judging / bridge text |
| 5.2 | Optional confidence subtitle for graders | Small, not covering animation |
| 5.3 | Root README “Live demo (Bunker 7)” | Two-terminal (or script) instructions |
| 5.4 | Full dry run before class | Saviour → saved; stranger → doomed |

---

## 4. Suggested scripts

**API**
```bash
source .venv/bin/activate
uvicorn demo_api.main:app --reload --port 8000
```

**Frontend**
```bash
cd frontend && npm install && npm run dev
```

**Optional convenience** (later): `scripts/run_bunker_demo.sh` starts both.

---

## 5. Key files to touch in existing code (minimal)

Prefer **not** rewriting training code. Allowed thin adapters:

| Existing | Demo use |
|----------|----------|
| `src/model/load_demo.py` | Load checkpoint in API lifespan |
| `src/preprocessing/preprocess.py` | Reuse mel / resample helpers if callable; else small copy in `demo_api/predict.py` |
| `configs/architecture/depth_4.yaml` | Only if checkpoint lacks `arch_config` |
| `requirements.txt` | Add FastAPI stack |

---

## 6. Definition of done (v1)

- [ ] Folder structure above exists (assets may start as placeholders)  
- [ ] `/health` + `/predict` work locally  
- [ ] Bunker UI states work end-to-end with real mic  
- [ ] Saved + Doomed finales play with SFX  
- [ ] Attribution + README runbook  
- [ ] One successful classmate demo rehearsal  

---

## 7. Out of scope (v1)

- Cloud model hosting  
- User accounts  
- Training from the UI  
- In-browser ONNX  
- Photoreal / non-cartoon nuke imagery  

---

*Next action after this doc: Phase 0–1 scaffold (`demo_api/` + `frontend/` empty app).*
