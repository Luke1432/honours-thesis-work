"""Phase 2b: probes on what LISTENERS HEARD, not what the actor intended.

Dr. Pu's question (meeting notes): "What is the sentiment according to people
hearing it?" CREMA-D answers it: crowd raters listened to every clip (audio
only) and voted on its emotion. pipeline.py saves the majority vote as
`voice_vote`; this script trains the same probes as probe.py on that label.

Labels, per clip (clips where the vote was a tie are left out):
  heard emotion   the listeners' majority vote (6 classes; chance = 1/6)
  heard valence   happy +1, neutral 0, the other four -1, from the heard emotion
  acted emotion   the actor's intended emotion, on the SAME clips, for comparison

For each Whisper layer: the heard probe, the acted probe (same clips, same folds)
and a shuffled-label test on the heard probe. Baselines on the heard label: text
only (should sit at chance), the 13 simple acoustic features and, with
--egemaps, the 88 eGeMAPS features.

Disagreements: on clips where listeners heard a different emotion from the one
acted, which label does each probe's held-out prediction match?
  - the acted-trained probe: does Whisper pick up the intention listeners missed?
  - the heard-trained probe: does it follow the listeners even there?
Shown for Whisper's best layer and for the acoustic baselines, as a reference.

Same probe and testing as probe.py: standardise + ridge, 5 folds split by actor,
metrics averaged over folds; balanced accuracy, so the many "neutral" votes do
not inflate the score.

Output: output/probe_heard{suffix}.json, output/probe_heard_layers{suffix}.png
Usage:  python Phase2b/probe_heard.py [--n-perm 50] [--suffix _partial] [--egemaps]
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

from probe import EMOS, OUT, SEED, layer_axis, run_cv

VALENCE = {"happy": 1.0, "neutral": 0.0, "anger": -1.0, "disgust": -1.0, "fear": -1.0, "sad": -1.0}


def side_with(pred, acted, heard):
    """Share of predictions matching the acted label, the heard label, or neither."""
    return {"acted": round(float(np.mean(pred == acted)), 4),
            "heard": round(float(np.mean(pred == heard)), 4),
            "neither": round(float(np.mean((pred != acted) & (pred != heard))), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=50, help="shuffled-label runs per layer (heard probe)")
    ap.add_argument("--suffix", default="", help="e.g. _partial to probe a partial run")
    ap.add_argument("--egemaps", action="store_true", help="add the eGeMAPS baseline (output/egemaps.csv)")
    args = ap.parse_args()

    df_all = pd.read_csv(OUT / f"clips{args.suffix}.csv")
    A_all = np.load(OUT / f"activations{args.suffix}.npy")
    keep = df_all["voice_vote"].isin(EMOS).to_numpy()
    df, A = df_all.loc[keep].reset_index(drop=True), A_all[keep]

    heard = df["voice_vote"].to_numpy().astype(object)
    acted = df["emotion"].to_numpy().astype(object)
    v_heard = df["voice_vote"].map(VALENCE).to_numpy(dtype=float)
    v_acted = df["valence"].to_numpy(dtype=float)
    folds = list(GroupKFold(n_splits=5).split(A, heard, df["actor"].to_numpy()))
    disagree = heard != acted
    rng = np.random.default_rng(SEED)

    counts = df["voice_vote"].value_counts().reindex(EMOS).fillna(0).astype(int).to_dict()
    print(f"{len(df)} of {len(df_all)} clips have a single heard emotion ({(~keep).sum()} ties left out); "
          f"{df['actor'].nunique()} actors; heard and acted differ on {disagree.mean():.0%}")
    print(f"heard emotions: {counts}")

    # --- baselines, on the heard label
    T = np.hstack([OneHotEncoder(sparse_output=False).fit_transform(df[["sentence"]]), df[["text_score"]].to_numpy()])
    text, _, _ = run_cv(T, heard, v_heard, folds)
    Z = SimpleImputer(strategy="median").fit_transform(df[[c for c in df.columns if c.startswith("ac_")]].to_numpy(dtype=float))
    acoustic, ac_heard_pred, _ = run_cv(Z, heard, v_heard, folds)
    _, ac_acted_pred, _ = run_cv(Z, acted, v_acted, folds)
    print(f"text baseline (heard):      emotion {text['emotion_bal_acc']:.3f}  valence r {text['valence_r']:+.3f}")
    print(f"13 features baseline (heard): emotion {acoustic['emotion_bal_acc']:.3f}  valence r {acoustic['valence_r']:+.3f}")
    egemaps = None
    if args.egemaps:
        eg = pd.read_csv(OUT / "egemaps.csv")
        E = df[["file"]].merge(eg, on="file", how="left")[[c for c in eg.columns if c.startswith("eg_")]].to_numpy(dtype=float)
        assert len(E) == len(df)
        E = SimpleImputer(strategy="median").fit_transform(E)
        egemaps, eg_heard_pred, _ = run_cv(E, heard, v_heard, folds)
        _, eg_acted_pred, _ = run_cv(E, acted, v_acted, folds)
        print(f"eGeMAPS baseline (heard):   emotion {egemaps['emotion_bal_acc']:.3f}  valence r {egemaps['valence_r']:+.3f}")

    # --- Whisper, per layer
    layers, preds = [], {}
    for L in range(A.shape[1]):
        X = A[:, L, :]
        h, ph, _ = run_cv(X, heard, v_heard, folds)
        a, pa, _ = run_cv(X, acted, v_acted, folds)
        preds[L] = (ph, pa)
        null_acc, null_r = [], []
        for _ in range(args.n_perm):
            p = rng.permutation(len(heard))
            ns, _, _ = run_cv(X, heard[p], v_heard[p], folds)
            null_acc.append(ns["emotion_bal_acc"]); null_r.append(ns["valence_r"])
        row = {"layer": L,
               "heard_emotion_bal_acc": h["emotion_bal_acc"], "heard_emotion_bal_acc_sd": h["emotion_bal_acc_sd"],
               "heard_valence_r": h["valence_r"], "heard_valence_r_sd": h["valence_r_sd"],
               "acted_emotion_bal_acc": a["emotion_bal_acc"], "acted_emotion_bal_acc_sd": a["emotion_bal_acc_sd"],
               "acted_valence_r": a["valence_r"]}
        if args.n_perm:
            row["shuffled_acc_95"] = round(float(np.quantile(null_acc, 0.95)), 4)
            row["shuffled_r_95"] = round(float(np.quantile(null_r, 0.95)), 4)
            row["p_heard_emotion"] = round((np.sum(np.array(null_acc) >= h["emotion_bal_acc"]) + 1) / (args.n_perm + 1), 4)
            row["p_heard_valence"] = round((np.sum(np.array(null_r) >= h["valence_r"]) + 1) / (args.n_perm + 1), 4)
        layers.append(row)
        print(f"layer {L}: heard {h['emotion_bal_acc']:.3f} (r {h['valence_r']:+.3f})  acted {a['emotion_bal_acc']:.3f}"
              + (f"  | shuffled 95%: {row['shuffled_acc_95']:.3f}" if args.n_perm else ""))

    best = max(layers, key=lambda d: d["heard_emotion_bal_acc"])["layer"]
    ph, pa = preds[best]
    probes = {"whisper_acted_probe": pa, "whisper_heard_probe": ph,
              "acoustic13_acted_probe": ac_acted_pred, "acoustic13_heard_probe": ac_heard_pred}
    if args.egemaps:
        probes.update({"egemaps_acted_probe": eg_acted_pred, "egemaps_heard_probe": eg_heard_pred})

    def sides_on(m, what):
        out = {"n_clips": int(m.sum()), "share_of_clips": round(float(m.mean()), 4), "which": what}
        out.update({k: side_with(p[m], acted[m], heard[m]) for k, p in probes.items()})
        return out

    # Most disagreements are clips listeners heard as "neutral" (weak acting), so a probe that
    # leans towards "neutral" looks like it sides with listeners. The second split keeps only
    # clips where listeners heard a DIFFERENT EMOTION (e.g. acted disgust heard as anger).
    d = disagree
    d_emo = disagree & (heard != "neutral")
    sides = {"note": f"held-out predictions at Whisper layer {best}",
             "heard_neutral_share_of_disagreements": round(float(np.mean(heard[d] == "neutral")), 4),
             "all_disagreements": sides_on(d, "heard != acted"),
             "emotion_swaps": sides_on(d_emo, "heard != acted and heard != neutral")}
    agree_acc = {"heard_probe_on_agreeing_clips": round(float(balanced_accuracy_score(heard[~d], ph[~d])), 4),
                 "heard_probe_on_disagreeing_clips": round(float(balanced_accuracy_score(heard[d], ph[d])), 4)}
    print(f"best heard layer {best}; {sides['heard_neutral_share_of_disagreements']:.0%} of disagreements were heard as neutral")
    for key in ["all_disagreements", "emotion_swaps"]:
        s = sides[key]
        print(f"  {key} ({s['n_clips']} clips: {s['which']}):")
        for k in probes:
            print(f"    {k:24s} matches acted {s[k]['acted']:.0%}, heard {s[k]['heard']:.0%}, neither {s[k]['neither']:.0%}")

    result = {
        "n_clips_total": int(len(df_all)), "n_clips_used": int(len(df)), "n_ties_dropped": int((~keep).sum()),
        "n_actors": int(df["actor"].nunique()), "n_permutations": args.n_perm,
        "chance_emotion_bal_acc": round(1 / 6, 4), "heard_emotion_counts": counts,
        "layers": layers, "best_heard_layer": best,
        "text_baseline_heard": text, "acoustic13_baseline_heard": acoustic,
        **({"egemaps_baseline_heard": egemaps} if args.egemaps else {}),
        "disagreements": sides, "heard_probe_split": agree_acc,
        "method": "same as probe.py: StandardScaler + RidgeClassifierCV / RidgeCV; GroupKFold(5) by actor; "
                  "metrics averaged over folds; tie votes dropped",
    }
    (OUT / f"probe_heard{args.suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ls = [r["layer"] for r in layers]
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200)
    if args.n_perm:
        ax.fill_between(Ls, [r["shuffled_acc_95"] for r in layers], 0, color="#e1e0d9", label="Shuffled labels (95% below)")
    ax.errorbar(Ls, [r["heard_emotion_bal_acc"] for r in layers], yerr=[r["heard_emotion_bal_acc_sd"] for r in layers],
                marker="o", color="#2a78d6", lw=2, capsize=3, label="Whisper probe, heard emotion")
    ax.errorbar(Ls, [r["acted_emotion_bal_acc"] for r in layers], yerr=[r["acted_emotion_bal_acc_sd"] for r in layers],
                marker="s", color="#898781", lw=2, capsize=3, label="Whisper probe, acted emotion (same clips)")
    if args.egemaps:
        ax.axhline(egemaps["emotion_bal_acc"], color="#c0392b", lw=1.5, ls="-.", label="eGeMAPS, heard")
    ax.axhline(acoustic["emotion_bal_acc"], color="#eb6834", lw=1.5, ls="--", label="13 simple features, heard")
    ax.axhline(text["emotion_bal_acc"], color="#eda100", lw=1.5, ls=":", label="Text only, heard")
    ax.set_ylim(0, 1)
    layer_axis(ax, Ls, args.suffix)
    ax.set_ylabel("Balanced accuracy (chance 0.17)")
    ax.set_title("Heard vs acted emotion, held-out actors", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"probe_heard_layers{args.suffix}.png")
    print(f"saved probe_heard{args.suffix}.json and probe_heard_layers{args.suffix}.png")


if __name__ == "__main__":
    main()
