"""Build Phase2/Phase2_Report.pdf from report_template.html and the saved results.

Fills the %%PLACEHOLDERS%% with numbers from Phase2/output (words.csv,
probe_results.json), writes report.html next to the template, and prints it
to PDF with Microsoft Edge in headless mode.

Usage: python Phase2/report/build_report.py
"""

import html
import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import sklearn
import torch
import transformers

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
OUT = PHASE2 / "output"
PDF = PHASE2 / "Phase2_Report.pdf"
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]


def fs(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.2f}"


def fp(p):
    return "&lt; 0.01" if p < 0.01 else f"{p:.2f}"


def table(head, rows, num_cols=(), hl_row=None):
    th = "".join(f'<th class="num">{h}</th>' if i in num_cols else f"<th>{h}</th>" for i, h in enumerate(head))
    body = []
    for k, r in enumerate(rows):
        tds = "".join(f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r))
        body.append(f'<tr{" class=hl" if k == hl_row else ""}>{tds}</tr>')
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main():
    df = pd.read_csv(OUT / "words.csv")
    res = json.loads((OUT / "probe_results.json").read_text(encoding="utf-8"))
    titles = {"Speaker0026": "Aesop's Fables (opening and two fables)",
              "Speaker0027": "Aircraft and Submarines, W. J. Abbott (preface)",
              "Speaker0028": "A life of Alexander the Great (chapter 1)",
              "Speaker0029": "An American Robinson Crusoe (chapters 1–4)"}
    n = len(df)
    mean = df.score.mean()
    strong = (df.score.abs() > 0.5).mean()

    g = df.groupby("speaker").agg(clip=("clip", "first"), words=("word", "size"),
                                  mean=("score", "mean"), sd=("score", "std")).reset_index()
    data_table = table(["Speaker", "Clip", "Book (from the transcript)", "Words", "Mean score", "Spread (SD)"],
                       [[r.speaker, r.clip, html.escape(titles.get(r.speaker, "")), r.words, fs(r["mean"]), f"{r.sd:.2f}"]
                        for _, r in g.iterrows()], num_cols=(3, 4, 5))

    s = df[df.speaker == "Speaker0026"].sort_values("start")
    idx = list(range(0, 4)) + [int(s.score.values.argmin())]
    sample = s.iloc[idx]
    step1_table = table(["Speaker", "Word", "Start (s)", "End (s)", "Score (step 2)"],
                        [[r.speaker, html.escape(r.word), f"{r.start:.2f}", f"{r.end:.2f}", fs(r.score)] for _, r in sample.iterrows()],
                        num_cols=(2, 3, 4))

    pos = res["pca_vs_position"]
    pca_pos_table = table(["Encoder layer"] + [str(d["layer"]) for d in pos],
                          [["Strongest correlation of PCA axis 1 or 2 with time in window"] + [f"{d['max_abs_corr_pc12_with_window_position']:.2f}" for d in pos]],
                          num_cols=tuple(range(1, len(pos) + 1)))

    L, Lnp = res["layers"], res["layers_position_removed"]
    rows = []
    for a, b in zip(L, Lnp):
        rows.append([str(a["layer"]), fs(a["r"]), fs(a["R2"]), fs(a["shuffled_r_95"]), fp(a["p"]),
                     fs(b["r"]), fs(b["R2"]), fp(b["p"])])
    best = max(L, key=lambda d: d["r"])
    best_np = max(Lnp, key=lambda d: d["r"])
    probe_table = table(["Layer", "Audio r", "Audio R²", "Shuffled r (95th pct)", "p",
                         "Position removed r", "Position removed R²", "p"],
                        rows, num_cols=tuple(range(1, 8)), hl_row=best["layer"])
    text, position = res["text_baseline"], res["position_baseline"]
    probe_table += table(["Baseline", "r", "R²"],
                         [["Position only (no audio)", fs(position["r"]), fs(position["R2"])],
                          ["Text only (words of the sentence so far)", fs(text["r"]), fs(text["R2"])]],
                         num_cols=(1, 2))

    sig = [d for d in L if d["p"] < 0.05]
    sig_np = [d for d in Lnp if d["p"] < 0.05]
    shuf_mean = sum(d["shuffled_r_mean"] for d in L) / len(L)
    rs = [d["r"] for d in L]
    paras = []
    paras.append(
        f"<p><b>The audio probe beats chance, weakly.</b> At every layer the probe's predictions correlate with the "
        f"true scores more than any shuffled run usually does ({len(sig)} of {len(L)} layers with p &lt; 0.05; "
        f"r from {fs(min(rs))} to {fs(max(rs))}). The best is layer {best['layer']}, early in the encoder, with "
        f"r = {fs(best['r'])}. But R² is at most {fs(max(d['R2'] for d in L))}: the probe explains about "
        f"{max(0, max(d['R2'] for d in L)):.0%} of the variation in the scores, and at several layers it does worse "
        f"than simply guessing the average score.</p>")
    paras.append(
        f"<p><b>The signal does not survive removing position.</b> Once everything that position can explain is "
        f"subtracted from the activations, {len(sig_np)} of {len(Lnp)} layers stay above chance; the best is "
        f"r = {fs(best_np['r'])} (layer {best_np['layer']}), and the later layers fall below the shuffled runs. "
        f"So the weak signal the audio probe found sits in the same directions of the activations that encode "
        f"where the word is in time. A simple model of position by itself does poorly (r = {fs(position['r'])}, "
        f"R² = {fs(position['R2'])}), so the probe is not just reading a clock either; the most likely reading is that it "
        f"picks up some mix of position and the shared structure of the clips (every clip opens with the same introduction, "
        f"read in the same way). On this data there is no evidence of sentiment in the activations beyond that.</p>")
    paras.append(
        f"<p><b>Why some correlations are negative.</b> Leave-one-speaker-out testing pulls correlations below zero by "
        f"itself: the four speakers have different average scores (from +0.01 to +0.26), and a model trained on the other "
        f"three predicts roughly their average, which is highest exactly when the held-out speaker's average is lowest. "
        f"The shuffled runs show this bias: they average r = {fs(shuf_mean)} instead of 0. That is why every result is judged "
        f"against the shuffled band rather than against zero.</p>")
    paras.append(
        f"<p><b>The text model fails too.</b> The text-only model, which reads the words and hears nothing, gets "
        f"r = {fs(text['r'])} (R² = {fs(text['R2'])}), worse than chance, even though the scores were made from the text. "
        f"Each speaker reads a different book, so a model that learned which words mean what from three books has little "
        f"to go on in the fourth, and the speaker-average bias above hits it hard. This confirms that four minutes of "
        f"mostly neutral narration from four different books is too little data to learn sentiment from, by any route.</p>")
    per = res["best_layer_per_speaker"]
    paras.append("<p><b>Within each speaker</b> (layer " + str(best["layer"]) + "), the predictions do follow the scores "
                 "up and down: " + "; ".join(f"{d['speaker']} r = {fs(d['r'])}" for d in per) +
                 ". Within one clip, though, position and the clip's structure change together with the story, so this "
                 "does not separate sentiment from position either.</p>")
    probe_text = "\n".join(paras)

    if sig_np:
        finding = (f"The linear probe predicts the sentiment scores a little better than chance: the best encoder layer "
                   f"(layer {best['layer']}) reaches a correlation of {fs(best['r'])} with the true scores on unseen speakers, "
                   f"and some signal (best {fs(best_np['r'])}) remains after removing the effect of the word's position in time. "
                   f"But the probe explains almost none of the variation in the scores, and a model reading only the text "
                   f"reaches {fs(text['r'])}.")
    else:
        finding = (f"The linear probe beats chance at every encoder layer, but only weakly: its best correlation with the true "
                   f"scores on unseen speakers is {fs(best['r'])} (layer {best['layer']}), and it explains at most "
                   f"{max(0, max(d['R2'] for d in L)):.0%} of their variation. The signal disappears once the word's position in "
                   f"time is removed from the activations (best {fs(best_np['r'])}), and Whisper's activations turn out to be "
                   f"dominated by position. A model that reads only the text does no better ({fs(text['r'])}). So on this data "
                   f"there is no evidence yet for or against the hypothesis.")

    fill = {
        "DATE": date.today().strftime("%B %d, %Y").replace(" 0", " "),
        "N_WORDS": f"{n:,}", "N_SPEAKERS": str(res["n_speakers"]), "N_PERM": str(res["n_permutations"]),
        "MEAN": fs(mean), "STRONG": f"{strong:.0%}",
        "SUMMARY_FINDING": finding,
        "DATA_TABLE": data_table, "STEP1_TABLE": step1_table, "PCA_POS_TABLE": pca_pos_table,
        "PROBE_TABLE": probe_table, "PROBE_TEXT": probe_text,
        "TORCH": torch.__version__.split("+")[0], "TRANSFORMERS": transformers.__version__, "SKLEARN": sklearn.__version__,
    }
    page = (HERE / "report_template.html").read_text(encoding="utf-8")
    for k, v in fill.items():
        page = page.replace(f"%%{k}%%", v)
    assert "%%" not in page, "unfilled placeholder"
    src = HERE / "report.html"
    src.write_text(page, encoding="utf-8")

    edge = next(p for p in EDGE if p.exists())
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", src.as_uri()], check=True, capture_output=True)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    main()
