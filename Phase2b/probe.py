"""Phase 2b, step 4: linear probes from Whisper activations to emotion (CREMA-D).

Two targets per clip:
  emotion   6 classes (anger, disgust, fear, happy, neutral, sad); chance = 1/6
  valence   happy +1, neutral 0, the other four -1 (the closest thing here to
            the -1..+1 sentiment score in Dr. Pu's plan)

Probe: standardise, then a ridge model (RidgeClassifierCV for emotion, RidgeCV
for valence), penalty chosen from 13 values, one probe per encoder layer.

Testing: 5-fold split BY ACTOR (GroupKFold): every clip is predicted by a probe
that never heard that actor. Metrics are computed inside each fold and then
averaged (mean and spread over the 5 folds), which avoids the pooling artefact
noted in Phase 2.
  emotion   balanced accuracy (average recall over the 6 emotions)
  valence   Pearson r and R2

Compared against (same folds):
  shuffled  the same probe on shuffled labels, N_PERM times: what chance looks like.
            By default at every layer; with --perm-best-only, only at Whisper's best
            layer (in each of the Whisper passes), which is much faster on deep models
  text     the sentence's identity + the Phase 2 text sentiment score. The 12
            sentences are each spoken in all 6 emotions, so this should sit at chance.
  acoustic  13 simple voice measurements (loudness, pitch, duration, brightness).
            THE key baseline: emotion is partly just loud/high/slow. The question is
            whether Whisper knows more than this.
  Whisper minus acoustic
            the probe after removing everything the acoustic features linearly
            predict from the activations (fitted on the training folds only).

Also: confusion matrix at the best layer, and accuracy on the clips whose
emotion listeners recognised from the voice alone.

With --egemaps, two more comparisons (needs output/egemaps.csv from acoustic_egemaps.py):
  eGeMAPS   the standard 88-feature speech-emotion set: a much stronger acoustic baseline
  Whisper minus eGeMAPS
            the probe after removing everything eGeMAPS linearly predicts
Results then go to files tagged _egemaps, so earlier results are never overwritten.

Output: Phase2b/output/probe_results{suffix}{tag}.json, probe_layers{...}.png, confusion{...}.png
Usage:  python Phase2b/probe.py [--n-perm 30] [--perm-best-only] [--suffix _partial] [--egemaps]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV, RidgeCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OUT = Path(__file__).resolve().parent / "output"
ALPHAS = np.logspace(-1, 5, 13)
SEED = 0
EMOS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def clf():
    return make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=ALPHAS))


def reg():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def prep_acoustic(Z_tr, Z_te):
    imp = SimpleImputer(strategy="median").fit(Z_tr)
    sc = StandardScaler().fit(imp.transform(Z_tr))
    f = lambda Z: np.hstack([np.ones((len(Z), 1)), sc.transform(imp.transform(Z))])
    return f(Z_tr), f(Z_te)


def layer_axis(ax, Ls, suffix):
    """Label a layer axis with the model's name (from meta{suffix}.json); thin the ticks for deep models."""
    meta = OUT / f"meta{suffix}.json"
    model = json.loads(meta.read_text())["encoder"].split("/")[-1] if meta.exists() else "Whisper"
    ax.set_xticks(Ls[::max(1, len(Ls) // 12)])
    ax.set_xlabel(f"{model} encoder layer (0 = input, {Ls[-1]} = output)")


def run_cv(X, y_emo, y_val, folds, residual_on=None):
    """Fit both probes on each fold. Returns per-fold metrics and pooled predictions."""
    pred_emo = np.empty(len(y_emo), dtype=object)
    pred_val = np.empty(len(y_val))
    acc, rs, r2s = [], [], []
    for tr, te in folds:
        Xtr, Xte = X[tr], X[te]
        if residual_on is not None:
            Ztr, Zte = prep_acoustic(residual_on[tr], residual_on[te])
            B = np.linalg.lstsq(Ztr, Xtr, rcond=None)[0]
            Xtr, Xte = Xtr - Ztr @ B, Xte - Zte @ B
        pe = clf().fit(Xtr, y_emo[tr]).predict(Xte)
        pv = reg().fit(Xtr, y_val[tr]).predict(Xte)
        pred_emo[te], pred_val[te] = pe, pv
        acc.append(balanced_accuracy_score(y_emo[te], pe))
        r = np.corrcoef(y_val[te], pv)[0, 1] if np.std(pv) > 1e-9 else 0.0
        rs.append(float(r) if np.isfinite(r) else 0.0)  # constant predictions -> r = 0
        r2s.append(r2_score(y_val[te], pv))
    summary = {
        "emotion_bal_acc": round(float(np.mean(acc)), 4), "emotion_bal_acc_sd": round(float(np.std(acc)), 4),
        "valence_r": round(float(np.mean(rs)), 4), "valence_r_sd": round(float(np.std(rs)), 4),
        "valence_R2": round(float(np.mean(r2s)), 4),
    }
    return summary, pred_emo, pred_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=30, help="shuffled-label runs per layer")
    ap.add_argument("--perm-best-only", action="store_true",
                    help="run the shuffles only at Whisper's best layer, not at every layer (much faster)")
    ap.add_argument("--suffix", default="", help="e.g. _limit60 to probe a test run")
    ap.add_argument("--egemaps", action="store_true", help="add the eGeMAPS baseline (output/egemaps.csv)")
    ap.add_argument("--tag", default=None, help="added to output file names (default: _egemaps with --egemaps, else none)")
    args = ap.parse_args()
    tag = args.tag if args.tag is not None else ("_egemaps" if args.egemaps else "")
    name = f"{args.suffix}{tag}"

    df = pd.read_csv(OUT / f"clips{args.suffix}.csv")
    A = np.load(OUT / f"activations{args.suffix}.npy")
    y_emo = df["emotion"].to_numpy().astype(object)
    y_val = df["valence"].to_numpy(dtype=float)
    groups = df["actor"].to_numpy()
    folds = list(GroupKFold(n_splits=5).split(A, y_emo, groups))
    ac_cols = [c for c in df.columns if c.startswith("ac_")]
    Z = df[ac_cols].to_numpy(dtype=float)
    E, eg_cols = None, []
    if args.egemaps:
        eg = pd.read_csv(OUT / "egemaps.csv")
        eg_cols = [c for c in eg.columns if c.startswith("eg_")]
        E = df[["file"]].merge(eg, on="file", how="left")[eg_cols].to_numpy(dtype=float)
        assert len(E) == len(df)
    rng = np.random.default_rng(SEED)
    print(f"{len(df)} clips, {df['actor'].nunique()} actors, 5 actor-held-out folds, {len(ac_cols)} acoustic features"
          + (f", {len(eg_cols)} eGeMAPS features" if args.egemaps else ""))

    # --- baselines
    def acoustic_X():
        return SimpleImputer(strategy="median").fit_transform(Z)  # imputation only; scaling is inside the probe
    acoustic, ac_pred_emo, _ = run_cv(acoustic_X(), y_emo, y_val, folds)
    print(f"acoustic baseline: emotion {acoustic['emotion_bal_acc']:.3f}  valence r {acoustic['valence_r']:+.3f}")

    T = np.hstack([OneHotEncoder(sparse_output=False).fit_transform(df[["sentence"]]),
                   df[["text_score"]].to_numpy()])
    text, _, _ = run_cv(T, y_emo, y_val, folds)
    print(f"text baseline:     emotion {text['emotion_bal_acc']:.3f}  valence r {text['valence_r']:+.3f}")

    egemaps, eg_pred_emo = None, None
    if args.egemaps:
        egemaps, eg_pred_emo, _ = run_cv(SimpleImputer(strategy="median").fit_transform(E), y_emo, y_val, folds)
        print(f"eGeMAPS baseline:  emotion {egemaps['emotion_bal_acc']:.3f}  valence r {egemaps['valence_r']:+.3f}")

    # --- Whisper, per layer, with a shuffle test
    def shuffle_test(s, X, R):
        """Rerun the probe on N_PERM label shuffles; add the 95% band and p-values to s."""
        null_acc, null_r = [], []
        for _ in range(args.n_perm):
            p = rng.permutation(len(y_emo))
            ns, _, _ = run_cv(X, y_emo[p], y_val[p], folds, residual_on=R)
            null_acc.append(ns["emotion_bal_acc"]); null_r.append(ns["valence_r"])
        s["shuffled_acc_95"] = round(float(np.quantile(null_acc, 0.95)), 4)
        s["shuffled_r_95"] = round(float(np.quantile(null_r, 0.95)), 4)
        s["p_emotion"] = round((np.sum(np.array(null_acc) >= s["emotion_bal_acc"]) + 1) / (args.n_perm + 1), 4)
        s["p_valence"] = round((np.sum(np.array(null_r) >= s["valence_r"]) + 1) / (args.n_perm + 1), 4)

    def show(label, s):
        print(f"[{label}] layer {s['layer']}: emotion {s['emotion_bal_acc']:.3f} (sd {s['emotion_bal_acc_sd']:.3f})"
              f"  valence r {s['valence_r']:+.3f}"
              + (f"  | shuffled 95%: acc {s['shuffled_acc_95']:.3f}, r {s['shuffled_r_95']:+.3f}" if "shuffled_acc_95" in s else ""))

    def layer_runs(label, residual, perm_layers):
        """residual: None, True (= the 13 simple features) or a feature matrix to remove.
        perm_layers: the layers that get a shuffle test (an empty list = none)."""
        R = Z if residual is True else residual
        out, preds = [], {}
        for L in range(A.shape[1]):
            X = A[:, L, :]
            s, pe, pv = run_cv(X, y_emo, y_val, folds, residual_on=R)
            preds[L] = (pe, pv)
            s["layer"] = L
            if args.n_perm and L in perm_layers:
                shuffle_test(s, X, R)
            out.append(s)
            show(label, s)
        return out, preds

    all_layers = list(range(A.shape[1]))
    # with --perm-best-only the best layer is only known after the first pass, so its shuffles come afterwards
    layers, preds = layer_runs("whisper", None, [] if args.perm_best_only else all_layers)
    best = max(layers, key=lambda d: d["emotion_bal_acc"])["layer"]
    if args.perm_best_only and args.n_perm:
        shuffle_test(layers[best], A[:, best, :], None)
        show("whisper, shuffle test", layers[best])
    perm_layers = [best] if args.perm_best_only else all_layers
    layers_res, _ = layer_runs("whisper minus acoustic", True, perm_layers)
    layers_res_eg = layer_runs("whisper minus eGeMAPS", E, perm_layers)[0] if args.egemaps else None
    pe = preds[best][0]
    cm = confusion_matrix(y_emo, pe, labels=EMOS)
    recall = {e: round(float(cm[i, i] / cm[i].sum()), 4) for i, e in enumerate(EMOS)}

    recognised = {}
    if "voice_vote" in df:
        m = (df["voice_vote"] == df["emotion"]).to_numpy()
        recognised = {
            "clips": int(m.sum()), "share": round(float(m.mean()), 4),
            "whisper_best_layer_bal_acc": round(float(balanced_accuracy_score(y_emo[m], pe[m])), 4),
            "acoustic_bal_acc": round(float(balanced_accuracy_score(y_emo[m], ac_pred_emo[m])), 4),
            **({"egemaps_bal_acc": round(float(balanced_accuracy_score(y_emo[m], eg_pred_emo[m])), 4)} if args.egemaps else {}),
            "note": "pooled held-out predictions restricted to clips where audio-only raters' majority vote matched the acted emotion",
        }

    result = {
        "n_clips": int(len(df)), "n_actors": int(df["actor"].nunique()), "n_permutations": args.n_perm,
        "permutation_layers": (perm_layers if args.n_perm else []),
        "chance_emotion_bal_acc": round(1 / 6, 4),
        "layers": layers, "layers_acoustic_removed": layers_res,
        "acoustic_baseline": acoustic, "acoustic_features": ac_cols,
        "text_baseline": text,
        "text_score_by_sentence": df.groupby("sentence")["text_score"].first().round(3).to_dict(),
        "best_layer": best, "best_layer_recall_per_emotion": recall,
        "best_layer_confusion": {"labels": EMOS, "rows_true_cols_pred": cm.tolist()},
        "voice_recognised_subset": recognised,
        "method": "StandardScaler + RidgeClassifierCV / RidgeCV (alphas 1e-1..1e5); GroupKFold(5) by actor; metrics averaged over folds",
    }
    if args.egemaps:
        result.update({"egemaps_baseline": egemaps, "egemaps_n_features": len(eg_cols),
                       "layers_egemaps_removed": layers_res_eg})
    (OUT / f"probe_results{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ls = [d["layer"] for d in layers]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=200)
    panels = [("emotion_bal_acc", "shuffled_acc_95", "Emotion (6 classes): balanced accuracy", 1 / 6),
              ("valence_r", "shuffled_r_95", "Valence: correlation r", 0.0)]
    for ax, (key, band, title, chance) in zip(axes, panels):
        if args.n_perm and not args.perm_best_only:
            ax.fill_between(Ls, [d[band] for d in layers], [min(0, chance)] * len(Ls),
                            color="#e1e0d9", label="Shuffled labels (95% of runs below)")
        elif args.n_perm:  # one shuffle test, at the best layer: draw its band across the plot
            top = max(d[best][band] for d in [layers, layers_res] + ([layers_res_eg] if args.egemaps else []))
            ax.axhspan(min(0, chance), top, color="#e1e0d9",
                       label=f"Shuffled labels at layer {best} (95% of runs below)")
        ax.errorbar(Ls, [d[key] for d in layers], yerr=[d[key + "_sd"] for d in layers] if key + "_sd" in layers[0] else None,
                    marker="o", color="#2a78d6", lw=2, capsize=3, label="Whisper probe")
        ax.plot(Ls, [d[key] for d in layers_res], marker="s", color="#1baf7a", lw=2,
                label="Whisper, 13 simple features removed" if args.egemaps else "Whisper, acoustic removed")
        if args.egemaps:
            ax.plot(Ls, [d[key] for d in layers_res_eg], marker="^", color="#8a4fd3", lw=2, label="Whisper, eGeMAPS removed")
            ax.axhline(egemaps[key], color="#c0392b", lw=2, ls="-.", label="eGeMAPS baseline (88 features)")
        ax.axhline(acoustic[key], color="#eb6834", lw=2, ls="--",
                   label="13 simple features baseline" if args.egemaps else "Acoustic baseline")
        ax.axhline(text[key], color="#eda100", lw=2, ls=":", label="Text baseline")
        ax.axhline(chance, color="#898781", lw=0.8)
        ax.set_title(title, fontsize=10)
        layer_axis(ax, Ls, args.suffix)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(-0.1, 1)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"probe_layers{name}.png")

    fig, ax = plt.subplots(figsize=(5, 4.4), dpi=200)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), EMOS, rotation=45, ha="right"); ax.set_yticks(range(6), EMOS)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Acted emotion")
    ax.set_title(f"Whisper layer {best}, held-out actors", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion{name}.png")
    print(f"best layer {best}; saved probe_results{name}.json, probe_layers{name}.png, confusion{name}.png")


if __name__ == "__main__":
    main()
