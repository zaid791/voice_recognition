# Frontend Brief — Bunker Voice Gate

**Status:** concept + stack/assets/hosting locked (implementation next)  
**Owner:** Zaid (frontend / demo)  
**Model backend:** best P3/P4 checkpoint (default target: `depth_4` or team-chosen best; class 1 = team / saviours, class 0 = others)  
**App name (locked):** **Bunker 7**

---

## 1. Locked product idea

A **cartoon bunker** demo where only **World Saviours** (our team members’ voices) can authorize saving Earth.

- Anyone speaks into the mic.
- If the model predicts **class 1 (allowed / team)** → **world saved** animation (+ audio).
- If the model predicts **class 0 (not allowed)** → **world destroyed by cartoon nukes** animation (+ audio).

This is still the course intercom task: binary voice classification. The bunker + apocalypse story is the UI skin.

**Tone:** Saturday-morning / Looney Tunes apocalypse — silly and exaggerated, **not** realistic war imagery. Nukes are clearly cartoon (goofy mushroom cloud, big “KABOOM”, soft shapes).

---

## 2. Story (two acts)

### Act 1 — The bunker (always first)

Setting: underground **Bunker 7**. Thick door, hazard stripes, clearance panel, a globe or status screen behind glass.

Only World Saviours have voice clearance. Speaking is the “authorization” for the rescue protocol.

### Act 2 — The verdict (payoff)

| Prediction | Story beat | Visual payoff |
|------------|------------|---------------|
| **Class 1 — Saviour** | Clearance granted → rescue protocol | Full-screen **world saved** animation |
| **Class 0 — Intruder** | Failsafe engaged | Full-screen **cartoon nuke / world destroyed** animation |

---

## 3. Locked UI states (one main screen)

| State | User sees | Notes |
|-------|-----------|--------|
| **Idle** | Bunker scene + title + primary CTA | e.g. “Speak to authorize rescue” |
| **Listening** | Mic active, bunker lights pulse | Live waveform or pulse optional |
| **Judging** | Short “verifying voiceprint…” | 1–2 seconds; can cover preprocess + infer |
| **Saved** | Leave bunker framing → save animation | Big, unmissable |
| **Doomed** | Leave bunker framing → nuke animation | Big, unmissable; clearly comic |

Optional small subtitle under the finale (for graders): `allowed speaker` / `unknown speaker` + confidence.

---

## 4. Suggested copy (can tweak later)

| Moment | Line |
|--------|------|
| Title | **Bunker 7 — World Saviour Access** |
| Idle CTA | **Speak, Saviour.** |
| Listening | **Listening for clearance…** |
| Judging | **Verifying voiceprint…** |
| Admit bridge | **Clearance granted. Initiating rescue.** |
| Deny bridge | **Intruder detected. Failsafe engaged.** |
| Saved end card | **EARTH SAVED** |
| Doomed end card | **EARTH DOOMED** (winking / comic) |

Working app names (pick one later): *Bunker 7*, *Earth’s Last Mic*, *Save or Kaboom*, *Voice Apocalypse*.

---

## 5. Visual direction (locked enough to design)

- **Style:** cartoon / comic illustration, bold outlines, flat or soft-cel shading  
- **Bunker palette:** concrete gray, yellow/black hazard, muted green CRTs, warm lamp accents  
- **Saved palette:** sky blue, gold, soft green, confetti / rainbow beat  
- **Doomed palette:** alert red/orange, comic black smoke, silly oversized mushroom cloud  
- **Typography:** one bold display font for titles/verdicts; simple sans for UI chrome  

Avoid: photoreal nukes, real news imagery, dense dashboards, multi-page navigation.

---

## 6. Functional requirements (demo)

Must:

1. Capture short audio from the **laptop microphone** (browser or local app).  
2. Run the same family of pipeline as the project: audio → (clip/spectrogram as needed) → **CNN predict** class 0/1.  
3. Branch to **Saved** vs **Doomed** animation + sound.  
4. Allow **try again** (reset to Idle) without reload drama.  
5. Work for a live classroom demo on a laptop.

Nice-to-have:

- Confidence under the verdict  
- Mute/unmute SFX  
- Fake “roster” of saviour names (cosmetic only)

Out of scope for v1:

- Real accounts/login  
- Multi-user server  
- Training UI  
- Photoreal 3D game engine unless we explicitly choose that stack later  

---

## 7. Decisions (locked)

### 7.1 Tech stack — **LOCKED**

| Layer | Choice | Why |
|-------|--------|-----|
| **UI** | **Vite + React + TypeScript** in `frontend/` | Enough polish for a cartoon bunker; easy Lottie/video; fast to iterate |
| **API** | **FastAPI** (e.g. `demo_api/` or `src/demo/`) | Reuses existing PyTorch + librosa preprocess; wraps `load_model_for_demo` |
| **Inference** | **Local Python**, not in-browser | Same 16 kHz / mono / ~3 s / mel pipeline as training — no ONNX port for v1 |
| **Mic** | Browser `getUserMedia` → send audio blob to API | Standard laptop demo path |
| **Not chosen** | Gradio/Streamlit (too little custom look); in-browser TF.js/ONNX (too risky for v1); Electron (unnecessary) |

**API sketch (v1):**
- `GET /health` — model loaded?
- `POST /predict` — audio file/blob → `{ class: 0|1, label: "saviour"|"intruder", confidence?: number }`

Preprocessing must match project defaults as closely as practical (mono, 16 kHz, 3 s clip, log-mel 64×188, same norm as the chosen checkpoint).

### 7.2 Animation sources — **LOCKED**

| Piece | Source | Plan |
|-------|--------|------|
| **Bunker chrome** (idle / listening) | **CSS + SVG** (handmade) | Unique look, tiny files, no license hunt |
| **World saved** finale | **Lottie** first (LottieFiles / similar, free license) | 3–8 s; cartoon celebration / Earth relief |
| **World doomed** finale | **Lottie** first, comic nuke / boom only | Must look silly, not realistic |
| **Fallback** | Short **WebM/MP4** in `frontend/public/anim/` | If no good Lottie in time |

Rules: prefer **CC0 / free for student use**; record every asset in `frontend/ATTRIBUTION.md`. No photoreal war footage.

### 7.3 Audio / SFX sources — **LOCKED**

| Cue | Source policy |
|-----|----------------|
| Optional bunker hum | **Pixabay** or **Freesound** (CC0 / CC-BY) |
| Listening / scan blip | same |
| **Saved** stinger | short fanfare / “success” cartoon sting |
| **Doomed** stinger | comic explosion / “wrong buzzer” — not traumatic |
| VO lines | skip for v1 (on-screen text is enough) |

Store under `frontend/public/sfx/`. Log title, author, license, URL in `frontend/ATTRIBUTION.md`.

### 7.4 Hosting — **LOCKED**

| Mode | Decision |
|------|----------|
| **Class / professor demo** | **Local only** — API + frontend on the laptop |
| **Optional later** | Static UI on Cloudflare Pages / GitHub Pages; API still local if needed |
| **Not for v1** | Full cloud hosting of the model |

README will document: venv, checkpoint, start API, `npm run dev`, allow mic in browser.

---

## 8. Success criteria for the frontend

Done when:

- [ ] Bunker idle screen feels on-theme (cartoon)  
- [ ] Mic → model → correct branch for a known teammate vs a non-teammate in a live test  
- [ ] Saved and Doomed animations (+ audio) both play and can be replayed  
- [ ] Reset to Idle works  
- [ ] One short README section: how to run the demo before class  

---

## 9. Name

**Bunker 7** (locked). Subtitle OK: “World Saviour Access”.

---

## 10. Implementation

Detailed phases, folder tree, and DoD: **`FRONTEND_IMPLEMENTATION.md`**.

Short order:

1. Scaffold `frontend/` + `demo_api/`  
2. `/health` + `/predict`  
3. Bunker UI states (mock → real mic)  
4. Lottie/SFX + attribution  
5. README dry run  

---

*Locked: bunker story, Bunker 7 name, Vite/React + FastAPI local stack, Lottie+CSS animations, Pixabay/Freesound SFX, local hosting for class.*  
*Next: follow `FRONTEND_IMPLEMENTATION.md` Phase 0–1.*
