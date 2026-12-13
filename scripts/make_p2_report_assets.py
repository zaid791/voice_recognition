"""Tables and figure for the P2 part of the report (techniques #1 and #2).

Reads the experiment CSV written by ``python -m src.preprocessing.experiments``
and writes everything the report needs, so after a re-run (new recordings, new
split) only this script has to be started again:

    python scripts/make_p2_report_assets.py                       # default CSV
    python scripts/make_p2_report_assets.py --csv results/p2_experiments_depth4.csv

Output in report/p2/ (--out):
    p2_exp1.md / .tex / .csv    #1 augmentation and silence removal
    p2_exp2.md / .tex / .csv    #2 excerpt length and input normalization
    p2_fig_far_frr.png / .pdf   FAR and FRR on the test set for all runs
    p2_summary.txt              the numbers quoted in the text

Runs are ranked by validation macro F1 (the test set is not used for choosing).
The table marks the best validation F1 of each experiment in bold.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_CSV = Path("results/p2_experiments_depth4.csv")

# run name -> (experiment, label used in tables and figure)
RUNS = {
    "baseline": (0, "Baseline (3 s, silence removed, per-clip norm.)"),
    "aug_noise": (1, "Noise"),
    "aug_shift": (1, "Time shift"),
    "aug_specaug": (1, "SpecAugment"),
    "aug_mixup": (1, "Mixup"),
    "aug_all": (1, "All four"),
    "silence_kept": (1, "Silence kept"),
    "len_1s": (2, "1 s excerpts"),
    "len_2s": (2, "2 s excerpts"),
    "len_5s": (2, "5 s excerpts"),
    "norm_global": (2, "Global mean/std"),
    "norm_global_band": (2, "Global, per mel band"),
    "norm_none": (2, "No normalization"),
}
SHORT_BASELINE = "Baseline"

# categorical slots 1 and 2 of the reference palette (validated), text inks
C_FAR, C_FRR = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"


def load(csv: Path) -> pd.DataFrame:
    """One row per run with val / test columns."""
    d = pd.read_csv(csv)
    d = d[d["run"].isin(RUNS)]
    cols = {"macro_f1": "F1", "FAR": "FAR", "FRR": "FRR"}
    wide = d.pivot_table(index="run", columns="part", values=list(cols), aggfunc="first")
    wide.columns = [f"{part}_{cols[m]}" for m, part in wide.columns]
    wide = wide.reset_index()
    wide["experiment"] = wide["run"].map(lambda r: RUNS[r][0])
    wide["label"] = wide["run"].map(lambda r: RUNS[r][1])
    return wide


def table(wide: pd.DataFrame, exp: int) -> pd.DataFrame:
    """Baseline + the runs of one experiment, in the order of RUNS."""
    order = [r for r, (e, _) in RUNS.items() if e in (0, exp)]
    t = wide[wide["run"].isin(order)].set_index("run").loc[[r for r in order if r in set(wide["run"])]]
    out = pd.DataFrame({
        "Variant": [SHORT_BASELINE if r == "baseline" else l for r, l in zip(t.index, t["label"])],
        "Val F1": t["val_F1"].round(3), "Test F1": t["test_F1"].round(3),
        "Test FAR": t["test_FAR"].round(3), "Test FRR": t["test_FRR"].round(3),
    })
    return out.reset_index(drop=True)


def write_table(t: pd.DataFrame, stem: Path, caption: str) -> None:
    t.to_csv(stem.with_suffix(".csv"), index=False)
    best = t["Val F1"].idxmax()
    cells = lambda i, r: [f"**{r['Variant']}**" if i == best else r["Variant"]] + [
        (f"**{r[c]:.3f}**" if (i == best and c == "Val F1") else f"{r[c]:.3f}") for c in t.columns[1:]]
    md = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    md += ["| " + " | ".join(cells(i, r)) + " |" for i, r in t.iterrows()]
    stem.with_suffix(".md").write_text("\n".join(md) + f"\n\n*{caption}*\n")
    tex = ["\\begin{tabular}{lrrrr}", "\\toprule", " & ".join(t.columns) + " \\\\", "\\midrule"]
    for i, r in t.iterrows():
        v = [f"\\textbf{{{r[c]:.3f}}}" if (i == best and c == "Val F1") else f"{r[c]:.3f}" for c in t.columns[1:]]
        tex.append(" & ".join([r["Variant"]] + v) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    stem.with_suffix(".tex").write_text("\n".join(tex) + "\n")


def figure(wide: pd.DataFrame, stem: Path) -> None:
    """Test FAR and FRR per run, one panel per experiment (horizontal bars)."""
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK, "text.color": INK,
                         "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharex=True)
    for ax, exp, title in zip(axes, (1, 2), ("#1 Augmentation, silence", "#2 Excerpt length, normalization")):
        t = table(wide, exp).merge(wide[["label", "test_FAR", "test_FRR"]].assign(
            Variant=lambda d: d["label"].where(d["label"] != RUNS["baseline"][1], SHORT_BASELINE)),
            on="Variant", suffixes=("", "_"))
        y = range(len(t))
        h = 0.36
        ax.barh([i - h / 2 for i in y], t["test_FAR"], h * 0.9, color=C_FAR, label="FAR")
        ax.barh([i + h / 2 for i in y], t["test_FRR"], h * 0.9, color=C_FRR, label="FRR")
        ax.set_yticks(list(y))
        ax.set_yticklabels(t["Variant"])
        ax.invert_yaxis()
        ax.axvline(float(wide.loc[wide["run"] == "baseline", "test_FAR"].iloc[0]), color=C_FAR, lw=0.8, ls=":")
        ax.axvline(float(wide.loc[wide["run"] == "baseline", "test_FRR"].iloc[0]), color=C_FRR, lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("rate on the test set")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def summary(wide: pd.DataFrame, stem: Path) -> None:
    """The figures quoted in the text, one per line."""
    b = wide.set_index("run").loc["baseline"]
    lines = [f"baseline: val F1 {b.val_F1:.3f}, test F1 {b.test_F1:.3f}, FAR {b.test_FAR:.3f}, FRR {b.test_FRR:.3f}"]
    for exp, name in ((1, "#1"), (2, "#2")):
        w = wide[wide["experiment"] == exp].sort_values("val_F1", ascending=False)
        lines.append(f"{name} ranked by val F1:")
        lines += [f"  {r.run:18s} val {r.val_F1:.3f}  test {r.test_F1:.3f}  FAR {r.test_FAR:.3f}  FRR {r.test_FRR:.3f}"
                  for r in w.itertuples()]
    stem.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=Path("report/p2"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wide = load(a.csv)
    write_table(table(wide, 1), a.out / "p2_exp1", "Experiment #1: augmentation and silence removal (test set)")
    write_table(table(wide, 2), a.out / "p2_exp2", "Experiment #2: excerpt length and input normalization (test set)")
    figure(wide, a.out / "p2_fig_far_frr")
    summary(wide, a.out / "p2_summary.txt")
    print(f"{len(wide)} runs from {a.csv} -> {a.out}/")


if __name__ == "__main__":
    main()
