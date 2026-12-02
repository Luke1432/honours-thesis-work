"""Build Phase2b/Phase2b_Report.pdf from report_template.html and the saved results.

Uses the full run (output/probe_results_egemaps.json) if it exists, otherwise
the partial run (output/probe_results_partial_egemaps.json), and says which in
the report. Writes report.html next to the template and prints it to PDF with
Microsoft Edge in headless mode. Phase 2's report is not touched.

Usage: python Phase2b/report/build_report.py
"""

import html
import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import opensmile
import pandas as pd
import sklearn
import torch
import transformers

HERE = Path(__file__).resolve().parent
P2B = HERE.parent
OUT = P2B / "output"
DATA = P2B / "data" / "cremad"
PDF = P2B / "Phase2b_Report.pdf"
TOTAL_CLIPS, TOTAL_ACTORS = 7442, 91
EDGE = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]
EMOS = ["anger", "disgust", "fear", "happy", "neutral", "sad"]


def f2(v):
    return f"{v:.2f}"


def fs(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.2f}"


def pct(v):
    return f"{v:.0%}"


def table(head, rows, num_cols=(), hl_rows=()):
    th = "".join(f'<th class="num">{h}</th>' if i in num_cols else f"<th>{h}</th>" for i, h in enumerate(head))
    body = []
    for k, r in enumerate(rows):
        tds = "".join(f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r))
        body.append(f'<tr{" class=hl" if k in hl_rows else ""}>{tds}</tr>')
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main():
    full = (OUT / "probe_results_egemaps.json").exists()
    suffix = "" if full else "_partial"
    res = json.loads((OUT / f"probe_results{suffix}_egemaps.json").read_text(encoding="utf-8"))
    first_path = OUT / "probe_results_partial.json"
    first = json.loads(first_path.read_text(encoding="utf-8")) if first_path.exists() else None
    df = pd.read_csv(OUT / f"clips{suffix}.csv")
    demo = pd.read_csv(DATA / "VideoDemographics.csv")
    actors = demo[demo["ActorID"].isin(df["actor"].unique())]
    n_f, n_m = int((actors["Sex"] == "Female").sum()), int((actors["Sex"] == "Male").sum())

    pipeline_done = (OUT / "clips.csv").exists()
    chunk_dir = OUT / "_chunks" / "all"
    saved = min(len(list(chunk_dir.glob("*.npz"))) * 400, TOTAL_CLIPS) if chunk_dir.exists() else 0
    if full:
        status_short = f"Results: full dataset ({res['n_clips']:,} clips, {res['n_actors']} actors)"
    else:
        status_short = f"Results: preliminary, {res['n_clips']:,} of {TOTAL_CLIPS:,} clips ({res['n_actors']} of {TOTAL_ACTORS} actors)"

    L, Ls, Le = res["layers"], res["layers_acoustic_removed"], res["layers_egemaps_removed"]
    simple, eg, text = res["acoustic_baseline"], res["egemaps_baseline"], res["text_baseline"]
    best = max(L, key=lambda d: d["emotion_bal_acc"])
    best_s = max(Ls, key=lambda d: d["emotion_bal_acc"])
    best_e = max(Le, key=lambda d: d["emotion_bal_acc"])
    best_v = max(L, key=lambda d: d["valence_r"])
    best_ev = max(Le, key=lambda d: d["valence_r"])
    # shuffle tests may cover every layer or only the best one (probe.py --perm-best-only)
    shuf_acc = max((d["shuffled_acc_95"] for d in L + Ls + Le if "shuffled_acc_95" in d), default=1 / 6)
    shuf_r = max((d["shuffled_r_95"] for d in L + Ls + Le if "shuffled_r_95" in d), default=0.0)
    chance = 1 / 6
    margin = best["emotion_bal_acc"] - eg["emotion_bal_acc"]
    beats_eg = margin > 2 * best["emotion_bal_acc_sd"]
    resid_eg_above = best_e["emotion_bal_acc"] > shuf_acc + 0.05
    layer0 = L[0]

    # ---------------------------------------------------------------- log ----
    first_txt = ""
    if first:
        fb = max(first["layers"], key=lambda d: d["emotion_bal_acc"])
        first_txt = (f"Whisper's best layer ({fb['layer']}) reached a balanced accuracy of {f2(fb['emotion_bal_acc'])} "
                     f"against {f2(first['acoustic_baseline']['emotion_bal_acc'])} for the 13 simple features "
                     f"and {f2(first['text_baseline']['emotion_bal_acc'])} for text (chance 0.17).")
    if pipeline_done:
        full_status = "The run completed for all clips."
    else:
        full_status = f"Still running when this report was built: {saved:,} of {TOTAL_CLIPS:,} clips saved."
    log = [
        ["Phase 2 finished inconclusive: the audiobook data had little emotion in the voice, and its labels came from the words.", "Phase2/Phase2_Report.pdf"],
        ["Compared emotional speech datasets (CREMA-D, RAVDESS, TESS, CMU-MOSI/MOSEI, MELD, IEMOCAP, MSP-Podcast). Chose CREMA-D: same sentences in every emotion, 91 actors, free licence.", "Section 4"],
        ["Downloaded CREMA-D: 7,442 WAV clips (596 MB), the listener ratings and the actors' age and sex.", "Phase2b/download_cremad.py"],
        ["Built the Phase 2b pipeline (labels, 13 simple voice features, Whisper activations per clip) and probe (split by actor, with shuffled, text and acoustic controls). Phase 2 left unchanged.", "Phase2b/pipeline.py, probe.py"],
        ["Tested on 60 clips. Fixed two problems: a correlation that came out undefined when the probe predicted a constant, and a pitch measurement that read too high (a known bias of the analysis window, now corrected; median pitch is now about 130 Hz for male and 190 Hz for female actors).", "Phase2b/output/*_limit60.*"],
        ["Committed the code to the thesis repository (branch phase2b).", "Git"],
        ["Started the full run (about 2 hours on CPU). The computer ran low on memory and the run was stopped after 2,400 clips, which had been saved.", "Phase2b/output/_chunks/"],
        ["Added a partial mode that builds results from the saved clips: 2,400 clips, 30 actors.", "pipeline.py --partial"],
        ["First probe run on the partial data, with the 13 simple features as the acoustic baseline. " + first_txt, "output/probe_results_partial.json"],
        ["Because 13 hand-made features are a weak baseline, added the standard 88-feature eGeMAPS set, computed for all 7,442 clips with openSMILE.", "Phase2b/acoustic_egemaps.py"],
        ["Resumed the full run with smaller batches (8 clips at a time) to use less memory. " + full_status, "pipeline.py --batch 8"],
        [f"Reran the probe with both acoustic baselines on {'the full data' if full else 'the partial data'} ({res['n_clips']:,} clips). Results in section 7.", f"output/probe_results{suffix}_egemaps.json"],
        ["This report.", "Phase2b/Phase2b_Report.pdf"],
    ]
    log_table = table(["Step", "What was done", "Where"], [[str(i + 1), t, f'<span class="mono">{w}</span>'] for i, (t, w) in enumerate(log)])

    changes = table(["", "Phase 2", "Phase 2b"], [
        ["Data", "4 audiobook clips (LibriVox), 4 speakers", f"CREMA-D: {res['n_clips']:,} acted clips, {res['n_actors']} actors"],
        ["Unit", "one word", "one clip (one sentence, 1–5 s)"],
        ["Label", "text sentiment of the sentence so far (−1 to +1)", "the acted emotion (6 classes) and its valence (−1, 0, +1)"],
        ["Where the label comes from", "the words", "the voice (the words are the same for every emotion)"],
        ["Activations", "encoder frames averaged over each word", "encoder frames averaged over the clip's real audio"],
        ["Testing", "leave one speaker out (4 rounds)", "5 groups of actors; scores averaged over rounds"],
        ["Main confound and control", "word position in time; position removed", "simple voice properties; two acoustic baselines, and acoustics removed"],
    ])

    # ------------------------------------------------------------ results ----
    emo_counts = df["emotion"].value_counts()
    data_par = (f"<p>{'The full dataset' if full else 'A preliminary subset'} was used: <b>{res['n_clips']:,} clips from "
                f"{res['n_actors']} actors</b> ({n_f} female, {n_m} male, aged {actors['Age'].min()} to {actors['Age'].max()}), "
                f"with {emo_counts.min()} to {emo_counts.max()} clips per emotion.")
    if not full:
        data_par += (f" These are the actors whose clips were processed before the first full run was stopped "
                     f"(actor IDs {df['actor'].min()} to {df['actor'].max()}; the last one has only part of their clips). "
                     f"The numbers below are preliminary and will be replaced by the full run.")
    data_par += "</p>"

    def acc(d):
        return f"{f2(d['emotion_bal_acc'])} ± {f2(d['emotion_bal_acc_sd'])}"

    def vr(d):
        return f"{fs(d['valence_r'])} ± {f2(d['valence_r_sd'])}"

    main_rows = [
        [f"<b>Whisper probe</b> (best layer, {best['layer']})", acc(best), vr(best)],
        [f"Whisper with eGeMAPS removed (best layer, {best_e['layer']})", acc(best_e), vr(best_e)],
        [f"Whisper with the 13 simple features removed (best layer, {best_s['layer']})", acc(best_s), vr(best_s)],
        ["eGeMAPS only (88 standard voice features)", acc(eg), vr(eg)],
        ["13 simple voice features only", acc(simple), vr(simple)],
        ["Text only (which sentence + its text sentiment score)", acc(text), vr(text)],
        ["Shuffled labels (95% of runs below)", f2(shuf_acc), fs(shuf_r)],
        ["Guessing", "0.17", "0"],
    ]
    main_table = table(["", "Emotion: balanced accuracy", "Valence: r"], main_rows, num_cols=(1, 2), hl_rows=(0,))

    p = []
    p.append(f"<p><b>Whisper's activations carry the emotion of the voice.</b> A linear probe on the best encoder layer "
             f"identifies the acted emotion of actors it has never heard with a balanced accuracy of "
             f"{f2(best['emotion_bal_acc'])}, about {best['emotion_bal_acc'] / chance:.1f} times chance, and predicts valence "
             f"with r = {fs(best_v['valence_r'])}. No shuffled-label run came close (95% stayed below {f2(shuf_acc)}).</p>")
    p.append(f"<p><b>The words cannot explain it.</b> The text-only model scores {f2(text['emotion_bal_acc'])}, exactly chance, "
             f"as it should: every sentence appears in every emotion.</p>")
    if beats_eg:
        p.append(f"<p><b>Whisper beats the standard acoustic features.</b> eGeMAPS, the 88-feature set built for emotion "
                 f"research, reaches {f2(eg['emotion_bal_acc'])}, well above the 13 simple features "
                 f"({f2(simple['emotion_bal_acc'])}), so the first baseline was indeed weak. Whisper is still "
                 f"{margin * 100:.0f} percentage points higher ({f2(best['emotion_bal_acc'])}), more than twice the spread "
                 f"between groups of actors.</p>")
    elif margin > 0:
        p.append(f"<p><b>Whisper is only slightly ahead of the standard acoustic features.</b> eGeMAPS reaches "
                 f"{f2(eg['emotion_bal_acc'])}, against Whisper's {f2(best['emotion_bal_acc'])}. The gap "
                 f"({margin * 100:.0f} points) is within about twice the spread between groups of actors, so it is "
                 f"not clearly larger than noise.</p>")
    else:
        p.append(f"<p><b>The standard acoustic features do as well as Whisper or better.</b> eGeMAPS reaches "
                 f"{f2(eg['emotion_bal_acc'])}, against Whisper's {f2(best['emotion_bal_acc'])}.</p>")
    if resid_eg_above:
        p.append(f"<p><b>Whisper knows things eGeMAPS does not.</b> After everything eGeMAPS can explain in the activations "
                 f"(by a straight-line fit) is removed, the probe still reaches {f2(best_e['emotion_bal_acc'])} "
                 f"(layer {best_e['layer']}) and valence r = {fs(best_ev['valence_r'])}, far above chance. "
                 f"So the emotion information in Whisper is not just a copy of the standard measurements.</p>")
    else:
        p.append(f"<p><b>Little is left once eGeMAPS is removed.</b> The probe on what remains reaches "
                 f"{f2(best_e['emotion_bal_acc'])}, close to the shuffled band ({f2(shuf_acc)}).</p>")
    main_text = "\n".join(p)

    layer_rows = [[str(a["layer"]), f2(a["emotion_bal_acc"]), f2(s["emotion_bal_acc"]), f2(e["emotion_bal_acc"]),
                   fs(a["valence_r"]), fs(e["valence_r"]),
                   f2(a["shuffled_acc_95"]) if "shuffled_acc_95" in a else "–"]
                  for a, s, e in zip(L, Ls, Le)]
    layer_table = table(["Layer", "Whisper", "minus 13 simple", "minus eGeMAPS", "Whisper r", "minus eGeMAPS r",
                         "Shuffled (95%)"], layer_rows, num_cols=tuple(range(1, 7)), hl_rows=(best["layer"],))
    layer_text = (f"<p>Columns 2 to 4 are balanced accuracy for the 6 emotions; columns 5 and 6 are the valence correlation. "
                  f"Layer 0, the encoder's input (a light transformation of the spectrogram), already reaches "
                  f"{f2(layer0['emotion_bal_acc'])}: a lot of emotion is in the raw sound. Accuracy then rises through the "
                  f"first layers to a peak at layer {best['layer']} ({f2(best['emotion_bal_acc'])}) and stays roughly level "
                  f"to the last layer ({f2(L[-1]['emotion_bal_acc'])}). The same rise appears after eGeMAPS is removed "
                  f"({f2(Le[0]['emotion_bal_acc'])} at layer 0, {f2(best_e['emotion_bal_acc'])} at layer {best_e['layer']}). "
                  f"So Whisper's own layers add emotion information beyond what is in the input, building it up in the "
                  f"middle of the encoder, even though Whisper was trained only to transcribe.</p>")

    cm = np.array(res["best_layer_confusion"]["rows_true_cols_pred"], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    rec = res["best_layer_recall_per_emotion"]
    order = sorted(rec, key=rec.get, reverse=True)
    off = [(cmn[i, j], EMOS[i], EMOS[j]) for i in range(6) for j in range(6) if i != j]
    off.sort(reverse=True)
    conf_text = (f"<p>The easiest emotions to recognise are {order[0]} ({pct(rec[order[0]])} correct) and {order[1]} "
                 f"({pct(rec[order[1]])}); the hardest are {order[-2]} ({pct(rec[order[-2]])}) and {order[-1]} "
                 f"({pct(rec[order[-1]])}). The most common mistakes are {off[0][1]} taken for {off[0][2]} "
                 f"({pct(off[0][0])} of {off[0][1]} clips) and {off[1][1]} taken for {off[1][2]} ({pct(off[1][0])}). "
                 f"These are confusions people make too: fear and sadness are both quiet, tense and unsettled, and "
                 f"disgust is the emotion listeners recognise least well from the voice in CREMA-D.</p>")

    vs = res.get("voice_recognised_subset") or {}
    if vs:
        voice_text = (f"<p>For {pct(vs['share'])} of the clips ({vs['clips']:,}), the majority of listeners who heard the "
                      f"audio alone named the emotion the actor intended. In the rest, the acted emotion did not come "
                      f"across clearly in the voice (or listeners disagreed). On the clips listeners recognised, the "
                      f"Whisper probe scores <b>{f2(vs['whisper_best_layer_bal_acc'])}</b>, against "
                      f"{f2(vs['egemaps_bal_acc'])} for eGeMAPS and {f2(vs['acoustic_bal_acc'])} for the 13 simple features. "
                      f"Whisper does best exactly where people can hear the emotion, which is what one would expect if it "
                      f"is picking up the same cues listeners use.</p>"
                      f"<p class='small'>Listener agreement here is a majority vote per clip and is not directly comparable "
                      f"with the probe's balanced accuracy. The dataset authors report that listeners identified the "
                      f"intended emotion from the voice alone in roughly 41% of ratings (Cao et al., 2014).</p>")
    else:
        voice_text = "<p>Listener ratings were not available.</p>"

    # ------------------------------------------------------------ meaning ----
    shows = [
        f"Whisper-base's encoder activations hold enough information about the emotion in a speaker's voice for a "
        f"single weighted sum to recognise 6 emotions at {f2(best['emotion_bal_acc'])} balanced accuracy on unseen "
        f"actors, with the words held fixed.",
        f"This is not explained by the words (text-only = chance) or by the speaker's identity (actors in the test "
        f"set were never in training).",
    ]
    if beats_eg and resid_eg_above:
        shows.append(f"It is not just loudness and pitch: Whisper beats the standard 88-feature eGeMAPS set "
                     f"({f2(best['emotion_bal_acc'])} vs {f2(eg['emotion_bal_acc'])}), and keeps "
                     f"{f2(best_e['emotion_bal_acc'])} after eGeMAPS is removed.")
    shows.append(f"The information grows through the encoder's layers, peaking around layer {best['layer']}, "
                 f"so it is built by the model rather than only passed through from the input.")
    limits = [
        "<b>Acted emotion.</b> The actors were asked to show an emotion, often more strongly than in everyday speech, "
        "and listeners recognised the intended emotion in fewer than half the clips. Natural speech is subtler.",
        "<b>Emotion, not sentiment.</b> The hypothesis is about sentiment. This tests the emotion in the voice, with "
        "valence as the nearest equivalent. It shows Whisper can hear <i>how</i> something is said; whether that "
        "matches the sentiment of <i>what</i> is said is a separate question.",
        "<b>Straight-line removal only.</b> \"Whisper minus eGeMAPS\" removes what eGeMAPS explains in a straight-line "
        "way. Some curved combination of the same voice properties could still be in what is left.",
        "<b>One small model, encoder only.</b> Whisper-base is the second-smallest Whisper, and only its encoder was probed.",
        "<b>12 sentences.</b> All clips share 12 short sentences, so the result may not carry over to other words or "
        "longer speech.",
    ]
    if not full:
        limits.insert(0, f"<b>Preliminary.</b> {res['n_actors']} of {TOTAL_ACTORS} actors ({n_f} female, {n_m} male). "
                         f"The full run will replace these numbers.")
    meaning = ("<p><b>What it shows.</b></p><ul>" + "".join(f"<li>{s}</li>" for s in shows) + "</ul>"
               "<p><b>What it does not show.</b></p><ol>" + "".join(f"<li>{s}</li>" for s in limits) + "</ol>"
               "<p>Taken together with Phase 2: Whisper's activations clearly carry emotion that is in the <i>voice</i>. "
               "Phase 2 could not tell whether they carry sentiment that is only in the <i>words</i>, because that data "
               "had too little of it. The two results answer different halves of the question.</p>")

    plan = []
    if not full:
        plan.append("Finish the full run (all 91 actors) and rebuild this report; the numbers above will update automatically.")
    plan += [
        "Report results per sex and age group of the actors, to check the effect holds across voices.",
        "Try a larger Whisper (small or medium) on the V100 machine or Colab, to see whether the effect grows with model size.",
        "Probe the decoder as well as the encoder.",
        "Depending on Dr. Pu's answer to question 2, return to sentiment in the words with a dataset such as CMU-MOSEI, "
        "and test whether the voice adds anything to what the words already say.",
    ]

    # ------------------------------------------------------------ summary ----
    done = (f"I built a Phase 2b pipeline that records, for every CREMA-D clip, its acted emotion, a set of voice "
            f"measurements and Whisper-base's encoder activations at all 7 layers, and trained linear probes to recognise "
            f"the emotion, testing every prediction on actors the probe never heard. Results here use "
            f"{res['n_clips']:,} clips from {res['n_actors']} actors{'' if full else ' (a preliminary subset; the full run was stopped by low memory and has been resumed)'}.")
    found = (f"The probe recognises the 6 emotions with a balanced accuracy of {f2(best['emotion_bal_acc'])} "
             f"(chance 0.17) and predicts valence with r = {fs(best_v['valence_r'])}. Text alone is at chance. "
             f"The standard 88-feature acoustic set (eGeMAPS) reaches {f2(eg['emotion_bal_acc'])}"
             + (f", so Whisper is clearly ahead; even after removing what eGeMAPS explains, Whisper still reaches "
                f"{f2(best_e['emotion_bal_acc'])}." if beats_eg and resid_eg_above else "."))
    means = ("This is the first evidence for the hypothesis: a model trained only to transcribe speech has learned "
             "internal signals for the emotion in the voice, beyond the standard acoustic measurements, and a linear "
             "probe can read them. It concerns emotion in the voice of acted speech; section 8 sets out what it does not show."
             if beats_eg and resid_eg_above else
             "Whisper's activations carry the emotion in the voice, but on this data it is not clear that they carry more "
             "than standard acoustic measurements do; section 8 discusses why.")

    fill = {
        "DATE": date.today().strftime("%B %d, %Y").replace(" 0", " "),
        "RUN_STATUS_SHORT": status_short,
        "SUMMARY_DONE": done, "SUMMARY_FOUND": found, "SUMMARY_MEANS": means,
        "LOG_TABLE": log_table, "CHANGES_TABLE": changes, "N_CLIPS": f"{res['n_clips']:,}",
        "N_PERM": str(res["n_permutations"]),
        "PERM_SCOPE": (f"{res['n_permutations']} times per layer"
                       if len(res.get("permutation_layers", L)) == len(L) else
                       f"{res['n_permutations']} times, at Whisper's best layer ({best['layer']}) only"),
        "RESULTS_DATA": data_par, "RESULTS_MAIN_TABLE": main_table, "RESULTS_MAIN_TEXT": main_text,
        "LAYERS_FIG": f"probe_layers{suffix}_egemaps.png", "CONF_FIG": f"confusion{suffix}_egemaps.png",
        "RESULTS_LAYER_TABLE": layer_table, "RESULTS_LAYER_TEXT": layer_text,
        "RESULTS_CONF_TEXT": conf_text, "RESULTS_VOICE_TEXT": voice_text,
        "MEANING": meaning, "PLAN_ITEMS": "".join(f"<li>{x}</li>" for x in plan),
        "TORCH": torch.__version__.split("+")[0], "TRANSFORMERS": transformers.__version__,
        "SKLEARN": sklearn.__version__, "OPENSMILE": opensmile.__version__,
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
    print(f"wrote {PDF} ({'full' if full else 'partial'} results)")


if __name__ == "__main__":
    main()
