"""Figures for the Phase 2b report (written to Phase2b/output/report/).

  fig_same_sentence.png   one actor, one sentence, three emotions: spectrograms
  fig_voice_by_emotion.png  loudness, pitch and length per emotion (the simple features)

Usage: python Phase2b/report_figures.py [--suffix _partial]
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import spectrogram

HERE = Path(__file__).resolve().parent
WAVS = HERE / "data" / "cremad" / "AudioWAV"
OUT = HERE / "output"
FIG = OUT / "report"
EMOS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
COLORS = {"anger": "#d1495b", "disgust": "#8a4fd3", "fear": "#eda100", "happy": "#1baf7a", "neutral": "#898781", "sad": "#2a78d6"}


def same_sentence(actor="1001", sent="DFA", text="“Don’t forget a jacket.”"):
    picks = [("ANG", "Anger"), ("NEU", "Neutral"), ("SAD", "Sad")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=200, sharey=True)
    for ax, (code, label) in zip(axes, picks):
        x, sr = sf.read(str(WAVS / f"{actor}_{sent}_{code}_XX.wav"), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        f, t, S = spectrogram(x, fs=sr, nperseg=512, noverlap=384)
        keep = f <= 8000
        ax.pcolormesh(t, f[keep] / 1000, 10 * np.log10(S[keep] + 1e-10), shading="auto", cmap="magma",
                      vmin=np.percentile(10 * np.log10(S[keep] + 1e-10), 30))
        ax.set_title(f"{label}  ({len(x) / sr:.1f} s)", fontsize=10)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (kHz)")
    fig.suptitle(f"Actor {actor} saying {text} three ways", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_same_sentence.png")
    plt.close(fig)


def voice_by_emotion(suffix):
    df = pd.read_csv(OUT / f"clips{suffix}.csv")
    df["pitch_hz"] = 100 * 2 ** (df["ac_pitch_mean"] / 12)
    panels = [("ac_db_mean", "Average loudness (dB, relative)"), ("pitch_hz", "Typical pitch (Hz)"),
              ("ac_duration", "Clip length (s)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), dpi=200)
    for ax, (col, title) in zip(axes, panels):
        for i, e in enumerate(EMOS):
            v = df.loc[df["emotion"] == e, col].dropna()
            lo, mid, hi = np.percentile(v, [25, 50, 75])
            ax.plot([i, i], [lo, hi], color=COLORS[e], lw=3, solid_capstyle="round")
            ax.plot(i, mid, "o", color=COLORS[e], ms=7)
        ax.set_xticks(range(6), EMOS, rotation=30, ha="right")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("The voice changes with the emotion (dot = median, bar = middle half of clips)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig_voice_by_emotion.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_partial")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    same_sentence()
    voice_by_emotion(args.suffix)
    print(f"wrote figures to {FIG}")


if __name__ == "__main__":
    main()
