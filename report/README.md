# Report (max 10 pages)

`main.tex` includes one file per section from `sections/`. **Edit only your own section file** so that PRs don't conflict.

| File | Owner | Budget |
|---|---|---|
| `00_abstract.tex`, `01_introduction.tex` | P5 | ~0.5 p |
| `02_data.tex` | P1 | ~1.5 p |
| `03_preprocessing.tex` | P2 | ~1.5 p |
| `04_architectures.tex` | P3 | ~1.5 p |
| `05_training.tex` | P4 | ~2 p |
| `06_final_model.tex`, `07_conclusions.tex` | P5 (roadblocks: everyone) | ~2 p |

- Figures go to `figures/` (PNG/PDF), include with `\includegraphics[width=\linewidth]{name}`.
- References go to `refs.bib`, cite with `\cite{key}`.
- Mark unfinished places with `\todo{...}` (red in the PDF).

Build (TeX Live / MacTeX), or upload the `report/` folder to Overleaf:

```bash
cd report
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The final `main.pdf` is committed before submission.
