"""Phase 2, step 4: linear probes from Whisper activations to sentiment.

For each encoder layer, fit a linear model (ridge regression) that predicts a
word's sentiment score s_i from its activation z_i. Every score is predicted
by a model that never saw that speaker (leave-one-speaker-out), so the probe
cannot just memorise a clip.

Compared against:
  shuffled  the same probe trained on randomly shuffled scores (repeated
            N_PERM times): what "no real relationship" looks like.
  text      a ridge model on the text of the sentence so far (TF-IDF word
            counts): how much of the score the words alone explain.
  position  a ridge model on the word's position only (time in its 30 s
            window and in the clip). Whisper's encoder encodes position
            strongly, and every clip opens with the same LibriVox intro.
  audio, position removed
            the audio probe after subtracting everything position predicts
            from the activations.

Metrics, on the pooled held-out predictions:
  r     Pearson correlation between predicted and true score
  R2    share of the score's variance explained (can be negative: worse than
        always guessing the mean)
  p     permutation p-value: share of shuffled runs with r >= the real r

Output: Phase2/output/probe_results.json and probe_layers.png
Usage:  python Phase2/probe.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent / "output"
ALPHAS = np.logspace(-1, 5, 13)
N_PERM = 200
SEED = 0


def loso_predict(make_model, X, y, groups):
    """Leave-one-speaker-out: predictions for every word from a model that never saw its speaker."""
    pred = np.empty_like(y)
    for g in np.unique(groups):
        test = groups == g
        m = make_model()
        m.fit(X[~test], y[~test])
        pred[test] = m.predict(X[test])
    return pred


def scores(y, pred):
    r = float(np.corrcoef(y, pred)[0, 1]) if np.std(pred) > 0 else 0.0
    return {"r": round(r, 4), "R2": round(float(r2_score(y, pred)), 4)}


def position_features(df):
    """Smooth functions (splines) of time-in-window and time-in-clip, plus an intercept."""
    from sklearn.preprocessing import SplineTransformer
    w = (df["start"] % 30).to_numpy()[:, None]
    c = df["start"].to_numpy()[:, None]
    sw = SplineTransformer(n_knots=10, degree=3).fit_transform(w)
    sc = SplineTransformer(n_knots=10, degree=3).fit_transform(c)
    return np.hstack([np.ones((len(df), 1)), sw, sc])


def probe():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def main():
    df = pd.read_csv(OUT / "words.csv")
    A = np.load(OUT / "activations.npy")
    y = df["score"].to_numpy(dtype=float)
    groups = df["speaker"].to_numpy()
    rng = np.random.default_rng(SEED)

    # Position of each word: inside its 30 s Whisper window, and inside the clip.
    # Whisper's encoder writes position into its activations, and every clip opens
    # with the same LibriVox introduction, so position alone could predict sentiment.
    P = position_features(df)

    def run_layers(label, transform):
        out = []
        for L in range(A.shape[1]):
            X = transform(A[:, L, :])
            pred = loso_predict(probe, X, y, groups)
            real = scores(y, pred)
            null_r = []
            for _ in range(N_PERM):
                y_shuf = rng.permutation(y)
                p = loso_predict(probe, X, y_shuf, groups)
                null_r.append(scores(y_shuf, p)["r"])
            null_r = np.array(null_r)
            real["p"] = round(float((np.sum(null_r >= real["r"]) + 1) / (N_PERM + 1)), 4)
            real["shuffled_r_mean"] = round(float(null_r.mean()), 4)
            real["shuffled_r_95"] = round(float(np.quantile(null_r, 0.95)), 4)
            real["layer"] = L
            out.append(real)
            print(f"[{label}] layer {L}: r={real['r']:+.3f}  R2={real['R2']:+.3f}  "
                  f"shuffled r mean {real['shuffled_r_mean']:+.3f}, 95th pct {real['shuffled_r_95']:+.3f}  p={real['p']:.3f}")
        return out

    layers = run_layers("audio", lambda X: X)
    layers_nopos = run_layers("audio, position removed", lambda X: X - P @ np.linalg.lstsq(P, X, rcond=None)[0])

    # Position-only baseline.
    pred_pos = loso_predict(lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS)), P, y, groups)
    position = scores(y, pred_pos)
    print(f"position baseline: r={position['r']:+.3f}  R2={position['R2']:+.3f}")
    pos_pc = []
    for L in range(A.shape[1]):
        Xc = A[:, L, :] - A[:, L, :].mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        pcs = Xc @ Vt[:2].T
        w = (df["start"] % 30).to_numpy()
        pos_pc.append({"layer": L, "max_abs_corr_pc12_with_window_position":
                       round(float(max(abs(np.corrcoef(pcs[:, k], w)[0, 1]) for k in range(2))), 4)})

    # Text-only baseline: the words of the sentence so far.
    def text_model():
        return make_pipeline(TfidfVectorizer(), RidgeCV(alphas=ALPHAS))
    prefixes = df["prefix"].fillna("").to_numpy()
    pred_text = np.empty_like(y)
    for g in np.unique(groups):
        test = groups == g
        m = text_model()
        m.fit(prefixes[~test], y[~test])
        pred_text[test] = m.predict(prefixes[test])
    text = scores(y, pred_text)
    print(f"text baseline: r={text['r']:+.3f}  R2={text['R2']:+.3f}")

    # Per-speaker breakdown for the best audio layer.
    best = max(layers, key=lambda d: d["r"])
    pred_best = loso_predict(probe, A[:, best["layer"], :], y, groups)
    per_speaker = []
    for g in np.unique(groups):
        t = groups == g
        s = scores(y[t], pred_best[t])
        s.update(speaker=str(g), words=int(t.sum()), score_std=round(float(y[t].std()), 4))
        per_speaker.append(s)

    result = {
        "n_words": int(len(y)),
        "n_speakers": int(len(np.unique(groups))),
        "n_permutations": N_PERM,
        "layers": layers,
        "layers_position_removed": layers_nopos,
        "text_baseline": text,
        "position_baseline": position,
        "pca_vs_position": pos_pc,
        "best_layer": best["layer"],
        "best_layer_per_speaker": per_speaker,
        "method": "StandardScaler + RidgeCV (alphas 1e-1..1e5), leave-one-speaker-out, pooled held-out predictions",
    }
    (OUT / "probe_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ls = [d["layer"] for d in layers]
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=200)
    ax.fill_between(Ls, [d["shuffled_r_95"] for d in layers], [-1] * len(Ls),
                    color="#e1e0d9", label="Shuffled scores (95% of runs fall in this band)")
    ax.plot(Ls, [d["r"] for d in layers], marker="o", color="#2a78d6", lw=2, label="Audio probe")
    ax.plot(Ls, [d["r"] for d in layers_nopos], marker="s", color="#1baf7a", lw=2, label="Audio probe, position removed")
    ax.axhline(text["r"], color="#eb6834", lw=2, ls="--", label="Text-only baseline")
    ax.axhline(position["r"], color="#eda100", lw=2, ls=":", label="Position-only baseline")
    ax.axhline(0, color="#898781", lw=0.8)
    ax.set_xlabel("Whisper-base encoder layer (0 = input, 6 = output)")
    ax.set_ylabel("Correlation r (held-out speaker)")
    all_r = [d["r"] for d in layers + layers_nopos] + [text["r"], position["r"]]
    ax.set_ylim(min(-0.2, min(all_r) - 0.05), max(0.6, max(all_r) + 0.25))
    ax.set_xticks(Ls)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "probe_layers.png")
    print(f"saved {OUT / 'probe_results.json'} and probe_layers.png")


if __name__ == "__main__":
    main()
