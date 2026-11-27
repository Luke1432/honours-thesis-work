"""Static figures for the Phase 2 written report (PNG, in Phase2/output/report/).

  fig_spectrogram.png  first 8 s of one clip as a spectrogram, with word boundaries
  fig_timeline.png     sentiment score at each word for one clip
  fig_hist.png         distribution of all scores
  fig_pca.png          layer-6 activations in 2-D (PCA), by sentiment and by speaker

The step 4 figure (probe_layers.png) is written by probe.py.
Usage: python Phase2/report_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import spectrogram

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
FIG = OUT / "report"
ROOT = HERE.parent
AUDIO = ROOT / "Phase1" / "audio" / "50_speakers_audio_data"

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GREY, GRID, INK2 = "#c3c2b7", "#e1e0d9", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "sans-serif"})


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "words.csv")
    A = np.load(OUT / "activations.npy")
    spk = "Speaker0026"
    d = df[df.speaker == spk].sort_values("start")

    # Spectrogram of the first 8 seconds with word boundaries.
    x, sr = sf.read(str(AUDIO / spk / d["clip"].iloc[0]), dtype="float32", always_2d=True)
    x = x.mean(axis=1)[: int(8 * sr)]
    f, t, S = spectrogram(x, fs=sr, nperseg=1024, noverlap=768)
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=200)
    ax.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-10), shading="auto", cmap="magma")
    ax.set_ylim(0, 8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (kHz)")
    for _, w in d[d.start < 8].iterrows():
        ax.axvline(w.start, color="white", lw=0.6, alpha=0.8)
        ax.text(w.start + 0.03, 7.6, w.word, color="white", fontsize=6.5, va="top", rotation=90)
    fig.tight_layout()
    fig.savefig(FIG / "fig_spectrogram.png")
    plt.close(fig)

    # Score over time for one clip.
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=200)
    for v in (-0.5, 0.5):
        ax.axhline(v, color=GREY, lw=0.8, ls="--")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.plot(d.start, d.score, color=BLUE, lw=1, alpha=0.5)
    ax.scatter(d.start, d.score, s=8, color=BLUE, zorder=3)
    low = d.loc[d.score.idxmin()]
    ax.annotate('"...he killed a goose and\ncutting her open"', (low.start, low.score), xytext=(low.start + 3, -0.95),
                fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time in clip (s)")
    ax.set_ylabel("Sentiment score")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_timeline.png")
    plt.close(fig)

    # Histogram of all scores.
    fig, ax = plt.subplots(figsize=(7, 2.4), dpi=200)
    edges = np.round(np.arange(-1, 1.0001, 0.1), 1)
    counts, _ = np.histogram(df.score, bins=edges)
    colors = [BLUE if (e1 <= -0.5 or e0 >= 0.5) else GREY for e0, e1 in zip(edges[:-1], edges[1:])]
    ax.bar(edges[:-1], counts, width=0.09, align="edge", color=colors)
    ax.set_xlabel("Sentiment score (blue: beyond ±0.5)")
    ax.set_ylabel("Words")
    clean(ax)
    fig.tight_layout()
    fig.savefig(FIG / "fig_hist.png")
    plt.close(fig)

    # PCA of the last encoder layer, two colourings.
    X = A[:, -1, :]
    Xc = X - X.mean(0)
    _, S_, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt[:2].T
    var = S_ ** 2 / (S_ ** 2).sum()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=200)
    cls = np.where(df.score > 0.25, "pos", np.where(df.score < -0.25, "neg", "neu"))
    ax = axes[0]
    for c, col, lab in (("neu", GREY, "Neutral"), ("pos", BLUE, "Positive (> +0.25)"), ("neg", ORANGE, "Negative (< −0.25)")):
        m = cls == c
        ax.scatter(P[m, 0], P[m, 1], s=7, color=col, label=lab, linewidths=0)
    ax.set_title("Coloured by sentiment", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax = axes[1]
    for s, col in zip(sorted(df.speaker.unique()), (BLUE, ORANGE, AQUA, YELLOW)):
        m = (df.speaker == s).to_numpy()
        ax.scatter(P[m, 0], P[m, 1], s=7, color=col, label=s, linewidths=0)
    ax.set_title("Coloured by speaker", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(f"PC1 ({var[0]:.0%} of variation)")
        ax.set_ylabel(f"PC2 ({var[1]:.0%})")
    fig.tight_layout()
    fig.savefig(FIG / "fig_pca.png")
    plt.close(fig)
    print(f"saved figures to {FIG}")


if __name__ == "__main__":
    main()
