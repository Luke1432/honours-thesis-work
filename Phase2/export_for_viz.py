"""Export pipeline output for the results dashboard.

Reads Phase2/output/{words.csv, activations.npy} and writes two JSON files
({rows, meta}) to Phase2/output/viz/:

  words.json   one row per word: speaker, clip, word, start, end, score, prefix,
               plus a 2-D PCA projection of its activations at every encoder
               layer (columns l0_x, l0_y ... l6_x, l6_y)
  layers.json  one row per layer: share of variance on PC1 and PC2

and Phase2/output/results.html: report_template.html with the data embedded,
a standalone page that opens offline with a double-click.

PCA is fit separately per layer on the mean-centred activations (no scaling).
Usage: python Phase2/export_for_viz.py
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
VIZ = OUT / "viz"


def pca2(X: np.ndarray):
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ Vt[:2].T
    var = S ** 2 / (S ** 2).sum()
    return proj, var[:2]


def main():
    df = pd.read_csv(OUT / "words.csv")
    A = np.load(OUT / "activations.npy")          # (words, layers, dim)
    assert len(df) == len(A)
    code = Path(__file__).read_text(encoding="utf-8")

    rows = []
    layer_rows = []
    proj = {}
    for L in range(A.shape[1]):
        p, v = pca2(A[:, L, :])
        proj[L] = p
        layer_rows.append({"layer": L, "pc1_share": round(float(v[0]), 4),
                           "pc2_share": round(float(v[1]), 4)})

    for i, r in df.iterrows():
        row = {
            "id": int(i),
            "speaker": r["speaker"],
            "clip": r["clip"],
            "word": r["word"],
            "start": float(r["start"]),
            "end": float(r["end"]),
            "score": float(r["score"]),
            "prefix": r["prefix"],
        }
        for L, p in proj.items():
            row[f"l{L}_x"] = round(float(p[i, 0]), 3)
            row[f"l{L}_y"] = round(float(p[i, 1]), 3)
        rows.append(row)

    meta_common = [
        {"label": "export_for_viz.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": "Phase2/output/words.csv, Phase2/output/activations.npy (from Phase2/pipeline.py)"},
    ]
    VIZ.mkdir(parents=True, exist_ok=True)
    (VIZ / "words.json").write_text(json.dumps({"rows": rows, "meta": meta_common}, ensure_ascii=False), encoding="utf-8")
    (VIZ / "layers.json").write_text(json.dumps({"rows": layer_rows, "meta": meta_common}), encoding="utf-8")
    print(f"wrote {len(rows)} words, {len(layer_rows)} layers to {VIZ}")

    # Standalone report: the template with the data embedded, opens offline by double-click.
    def embed(obj):
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    meta = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "input": "Phase2/output/words.csv and activations.npy"}
    html = (HERE / "report_template.html").read_text(encoding="utf-8")
    html = (html.replace("/*WORDS*/", embed({"rows": rows}))
                .replace("/*LAYERS*/", embed({"rows": layer_rows}))
                .replace("/*META*/", embed(meta)))
    report = OUT / "results.html"
    report.write_text(html, encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
