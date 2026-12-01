"""Phase 2b: steps 1 to 3 on CREMA-D (acted emotional speech).

Why a second dataset: in Phase 2 the audiobook clips carried almost no
sentiment in the voice, and the labels came from the words. In CREMA-D, 91
actors say the same 12 sentences in 6 emotions, so the words are fixed and any
emotion the probe finds has to come from HOW the sentence is said.

What changes from Phase 2 (Phase2/pipeline.py is untouched):
  labels      the emotion the actor was asked to express (6 classes), plus a
              valence score from it: happy +1, neutral 0, anger/disgust/fear/sad -1.
              The Phase 2 text scorer is still run on each sentence, to show the
              text alone carries (almost) no emotion here.
  unit        one row per CLIP (2 to 3 s), not per word: the label belongs to the
              whole clip. No transcription is needed, since the text is known.
  windows     none: every clip fits in one Whisper window. Whisper pads each clip
              to 30 s with silence, so only the frames covering the real audio
              are averaged.
  acoustics   simple voice measurements per clip (loudness, pitch, duration,
              brightness), the baseline Whisper has to beat in probe.py.

Output (Phase2b/output/):
  clips.csv          one row per clip: file, actor, sentence, emotion, intensity,
                     valence, voice_vote (what listeners heard, audio only),
                     duration, text_score, ac_* acoustic features
  activations.npy    float32 (n_clips, n_layers + 1, width): mean of the Whisper encoder
                     frames over the clip, layer 0 (input) to the last; row i = row i of
                     clips.csv. Whisper-base gives (n_clips, 7, 512), large-v3 (n_clips, 33, 1280)
  meta.json          models, settings, skipped clips
  Models other than whisper-base add their name to each file: clips_whisper-medium.csv, ...

Usage (from the Thesis folder):
  python Phase2b/download_cremad.py
  python Phase2b/pipeline.py               # all 7,442 clips, resumable
  python Phase2b/pipeline.py --limit 60    # quick test on 60 clips
  python Phase2b/pipeline.py --partial     # use only the chunks a stopped run saved
  python Phase2b/pipeline.py --model openai/whisper-large-v3   # other model: files tagged _whisper-large-v3

Uses a CUDA GPU when one is visible (pick a card with CUDA_VISIBLE_DEVICES), else the CPU.
"""

import argparse
import json
import math
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          WhisperFeatureExtractor, WhisperModel)

SR = 16_000
FRAME_S = 0.02           # one Whisper encoder frame = 20 ms
N_FRAMES = 1500          # frames per 30 s window
HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "cremad"
OUT = HERE / "output"

SENTENCES = {
    "IEO": "It's eleven o'clock.",
    "TIE": "That is exactly what happened.",
    "IOM": "I'm on my way to the meeting.",
    "IWW": "I wonder what this is about.",
    "TAI": "The airplane is almost full.",
    "MTI": "Maybe tomorrow it will be cold.",
    "IWL": "I would like a new alarm clock.",
    "ITH": "I think I have a doctor's appointment.",
    "DFA": "Don't forget a jacket.",
    "ITS": "I think I've seen this before.",
    "TSI": "The surface is slick.",
    "WSI": "We'll stop in a couple of minutes.",
}
EMOTIONS = {"ANG": "anger", "DIS": "disgust", "FEA": "fear", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
VALENCE = {"happy": 1.0, "neutral": 0.0, "anger": -1.0, "disgust": -1.0, "fear": -1.0, "sad": -1.0}
VOTE_LETTER = {"A": "anger", "D": "disgust", "F": "fear", "H": "happy", "N": "neutral", "S": "sad"}
INTENSITY = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}
MIN_S, MAX_S = 0.5, 10.0  # outside this range = a broken file (the dataset README lists two)


# ------------------------------------------------------------------ files ----

def list_clips(limit: int | None) -> pd.DataFrame:
    rows = []
    for p in sorted((DATA / "AudioWAV").glob("*.wav")):
        actor, sent, emo, level = p.stem.split("_")
        rows.append({"file": p.name, "actor": int(actor), "sentence": sent,
                     "sentence_text": SENTENCES[sent], "emotion": EMOTIONS[emo],
                     "intensity": INTENSITY.get(level, level), "valence": VALENCE[EMOTIONS[emo]]})
    df = pd.DataFrame(rows)
    if limit:  # spread a small test across actors and emotions
        df = df.sample(n=min(limit, len(df)), random_state=0).sort_values("file")
    votes_path = DATA / "summaryTable.csv"
    if votes_path.exists():
        votes = pd.read_csv(votes_path)
        votes = votes.assign(file=votes["FileName"].astype(str) + ".wav")[["file", "VoiceVote"]]
        df = df.merge(votes, on="file", how="left")
        # a single-letter vote = listeners agreed on one emotion from the voice alone
        df["voice_vote"] = df["VoiceVote"].map(lambda v: VOTE_LETTER.get(v, "tie") if isinstance(v, str) else "")
        df = df.drop(columns="VoiceVote")
    return df.reset_index(drop=True)


def load_audio(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


# -------------------------------------------------------------- acoustics ----

def frames(x: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def acoustic_features(x: np.ndarray) -> dict:
    """Simple voice measurements: the things a listener would call loud, high, fast, bright.

    Pitch: autocorrelation per 40 ms frame, 75 to 400 Hz; a frame counts as voiced
    when its autocorrelation peak is above 0.5 and it is not near-silent.
    """
    f = frames(x, 640, 160)                       # 40 ms frames, 10 ms hop
    rms = np.sqrt((f ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    loud = db > db.max() - 35                     # ignore silence around the speech

    win = np.hanning(640)
    w = f * win[None, :]
    spec = np.abs(np.fft.rfft(w, n=2048, axis=1)) ** 2
    ac = np.fft.irfft(spec, axis=1)[:, :640]
    ac = ac / (ac[:, :1] + 1e-12)
    # divide out the window's own autocorrelation, which otherwise biases toward short lags (Boersma 1993)
    ac_win = np.fft.irfft(np.abs(np.fft.rfft(win, n=2048)) ** 2)[:640]
    ac = ac / (ac_win / ac_win[0] + 1e-12)[None, :]
    lo, hi = SR // 400, SR // 75                  # lags for 400 Hz .. 75 Hz
    lag = lo + ac[:, lo:hi].argmax(axis=1)
    peak = ac[np.arange(len(ac)), lag]
    voiced = (peak > 0.5) & loud
    f0 = SR / lag[voiced]
    st = 12 * np.log2(f0 / 100.0) if len(f0) else np.array([np.nan])   # semitones re 100 Hz

    freqs = np.fft.rfftfreq(2048, 1 / SR)
    centroid = (spec * freqs).sum(axis=1) / (spec.sum(axis=1) + 1e-12)
    zcr = (np.diff(np.sign(f), axis=1) != 0).mean(axis=1)

    def q(a, p):
        return float(np.nanpercentile(a, p)) if np.isfinite(a).any() else np.nan

    return {
        "ac_duration": len(x) / SR,
        "ac_speech_s": float(loud.sum() * 0.01),
        "ac_db_mean": float(db[loud].mean()),
        "ac_db_std": float(db[loud].std()),
        "ac_db_max": float(db.max()),
        "ac_pitch_mean": q(st, 50) if len(f0) else np.nan,
        "ac_pitch_p10": q(st, 10),
        "ac_pitch_p90": q(st, 90),
        "ac_pitch_std": float(np.std(st)) if len(f0) > 1 else np.nan,
        "ac_voiced_frac": float(voiced.sum() / max(loud.sum(), 1)),
        "ac_centroid_mean": float(centroid[loud].mean()),
        "ac_centroid_std": float(centroid[loud].std()),
        "ac_zcr_mean": float(zcr[loud].mean()),
    }


# ---------------------------------------------------------------- whisper ----

@torch.no_grad()
def encoder_means(fe, enc, clips: list[np.ndarray]) -> np.ndarray:
    """Mean encoder state over each clip's real frames: (batch, n_layers + 1, dim)."""
    feats = fe(clips, sampling_rate=SR, return_tensors="pt").input_features.to(enc.device)
    hs = torch.stack(enc(feats, output_hidden_states=True).hidden_states, dim=1)  # (B, L, 1500, D)
    out = []
    for b, x in enumerate(clips):
        n = min(max(math.ceil(len(x) / SR / FRAME_S), 1), N_FRAMES)
        out.append(hs[b, :, :n].mean(dim=1))
    return torch.stack(out).float().cpu().numpy()


@torch.no_grad()
def text_scores(texts: list[str]) -> dict:
    """Phase 2's stand-in scorer, P(pos) - P(neg), on each of the 12 sentences."""
    name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    lab = {v.lower(): k for k, v in model.config.id2label.items()}
    p = torch.softmax(model(**tok(texts, padding=True, return_tensors="pt")).logits, dim=-1).numpy()
    return {t: float(r[lab["positive"]] - r[lab["negative"]]) for t, r in zip(texts, p)}


# ------------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="process only N clips (a quick test)")
    ap.add_argument("--model", default="openai/whisper-base")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=400, help="clips per saved chunk (lets a long run resume)")
    ap.add_argument("--partial", action="store_true",
                    help="process nothing new: assemble only the chunks already saved, into *_partial files")
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    df = list_clips(args.limit)
    if df.empty:
        raise SystemExit(f"No clips in {DATA / 'AudioWAV'}; run Phase2b/download_cremad.py first")
    OUT.mkdir(parents=True, exist_ok=True)
    # whisper-base keeps its original, untagged file names so earlier chunks still resume
    mtag = "" if args.model == "openai/whisper-base" else "_" + args.model.split("/")[-1]
    tag = (f"limit{args.limit}" if args.limit else "all") + mtag
    chunk_dir = OUT / "_chunks" / tag
    chunk_dir.mkdir(parents=True, exist_ok=True)

    print(f"{len(df)} clips, {df['actor'].nunique()} actors")
    fe = WhisperFeatureExtractor.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # .float(): large-v3's weights are stored in half precision, but the input features are float32
    enc =WhisperModel.from_pretrained(args.model).get_encoder().float().eval().to(device)
    n_hidden, dim = enc.config.encoder_layers + 1, enc.config.d_model
    print(f"{args.model} on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    t0 = time.time()

    for c0 in range(0, len(df), args.chunk):
        path = chunk_dir / f"{c0:05d}.npz"
        if path.exists() or args.partial:
            continue
        part = df.iloc[c0:c0 + args.chunk]
        acts, feats, keep = [], [], []
        audio = [load_audio(DATA / "AudioWAV" / f) for f in part["file"]]
        for i in range(0, len(part), args.batch):
            batch = []
            for j in range(i, min(i + args.batch, len(part))):
                x = audio[j]
                ok = MIN_S <= len(x) / SR <= MAX_S
                keep.append(ok)
                if ok:
                    batch.append(x)
                    feats.append(acoustic_features(x))
            if batch:
                acts.append(encoder_means(fe, enc, batch))
        np.savez(path, acts=np.concatenate(acts) if acts else np.zeros((0, n_hidden, dim), np.float32),
                 keep=np.array(keep), feats=json.dumps(feats))
        done = min(c0 + args.chunk, len(df))
        el = time.time() - t0
        print(f"  {done}/{len(df)} clips  ({el / 60:.1f} min elapsed)")

    acts, feats, keep, parts = [], [], [], []
    for c0 in range(0, len(df), args.chunk):
        path = chunk_dir / f"{c0:05d}.npz"
        if not path.exists():  # only possible with --partial
            continue
        z = np.load(path)
        acts.append(z["acts"]); keep.extend(z["keep"].tolist()); feats.extend(json.loads(str(z["feats"])))
        parts.append(df.iloc[c0:c0 + args.chunk])
    if not parts:
        raise SystemExit(f"No saved chunks in {chunk_dir}")
    n_total = len(df)
    df = pd.concat(parts).reset_index(drop=True)
    if args.partial:
        print(f"--partial: {len(df)} of {n_total} clips from {len(parts)} saved chunks, "
              f"{df['actor'].nunique()} actors ({df['actor'].min()} to {df['actor'].max()})")
    keep = np.array(keep)
    skipped = df.loc[~keep, "file"].tolist()
    df = df.loc[keep].reset_index(drop=True)
    df = pd.concat([df, pd.DataFrame(feats)], axis=1)
    A = np.concatenate(acts).astype(np.float32)
    assert len(A) == len(df)

    scores = text_scores(list(SENTENCES.values()))
    df.insert(df.columns.get_loc("sentence_text") + 1, "text_score", df["sentence_text"].map(scores).round(4))

    suffix = (f"_limit{args.limit}" if args.limit else "") + mtag + ("_partial" if args.partial else "")
    df.to_csv(OUT / f"clips{suffix}.csv", index=False, encoding="utf-8")
    np.save(OUT / f"activations{suffix}.npy", A)
    (OUT / f"meta{suffix}.json").write_text(json.dumps({
        "dataset": "CREMA-D (github.com/CheyneyComputerScience/CREMA-D), ODbL",
        "encoder": args.model,
        "activation": f"mean of encoder frames covering the clip's real audio (padding excluded), layers 0-{n_hidden - 1}",
        "activations_shape": list(A.shape),
        "labels": {"emotion": "acted (intended) emotion from the filename",
                   "valence": VALENCE,
                   "voice_vote": "majority emotion from crowd raters who heard the audio only ('tie' = no single winner)",
                   "text_score": "cardiffnlp/twitter-roberta-base-sentiment-latest, P(pos) - P(neg) of the sentence"},
        "text_scores": scores,
        "skipped_clips": skipped,
        "clip_length_limits_s": [MIN_S, MAX_S],
    }, indent=2), encoding="utf-8")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {len(df)} clips kept, {len(skipped)} skipped {skipped}")
    print(f"activations: {A.shape}")
    print("clips per emotion:", df["emotion"].value_counts().to_dict())
    print("text score per sentence:", {k: round(v, 2) for k, v in scores.items()})


if __name__ == "__main__":
    main()
