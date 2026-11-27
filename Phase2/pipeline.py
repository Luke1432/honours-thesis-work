"""Phase 2 prototype: steps 1-3 of Dr. Pu's plan.

  Step 1  speech-to-text  -> (word w_i, timestamp t_i)
  Step 2  sentiment score -> s_i in [-1, +1] for the sentence so far at w_i
  Step 3  activations     -> z_i = Whisper encoder hidden state at t_i

Output (in --out):
  words.csv          one row per word: clip, speaker, word, start, end, prefix, score, ...
  activations.npy    float32 array, shape (n_words, n_layers + 1, hidden_dim);
                     row i lines up with row i of words.csv; layer 0 = encoder input embeddings
  transcripts.txt    the full transcript of each clip, for reading
  meta.json          models used and settings, so a run can be reproduced

Step 2 here uses a small local sentiment classifier as a STAND-IN for the LLM
in the plan, so the pipeline runs end to end. Swap `score_sentiment` out once
the LLM and prompt are decided.

Usage (from the Thesis folder):
  python Phase2/pipeline.py                       # 4 clips, one per speaker
  python Phase2/pipeline.py --n-clips 10
  python Phase2/pipeline.py --clips path/a.wav path/b.wav
"""

import argparse
import json
import math
import re
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline as hf_pipeline,
)

SR = 16_000            # Whisper expects 16 kHz audio
WINDOW_S = 30.0        # Whisper processes 30-second windows
FRAME_S = 0.02         # encoder output: 1500 frames per 30 s = 20 ms per frame
N_FRAMES = 1500

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIO = ROOT / "Phase1" / "audio" / "50_speakers_audio_data"


# ---------------------------------------------------------------- audio ----

def load_audio(path: Path) -> np.ndarray:
    """Read a file as mono float32 at 16 kHz."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def windows(x: np.ndarray):
    """Split audio into back-to-back 30 s windows; yields (offset_seconds, chunk).

    Words that straddle a window boundary may be cut or dropped. Fine for a
    prototype; a later version should use overlapping windows.
    """
    n = int(WINDOW_S * SR)
    for i in range(0, len(x), n):
        chunk = x[i:i + n]
        if len(chunk) < SR:          # skip tails under 1 s
            continue
        yield i / SR, chunk


def pick_clips(audio_dir: Path, n: int) -> list[Path]:
    """First clip from each of the first n speakers (deterministic)."""
    speakers = sorted(p for p in audio_dir.iterdir() if p.is_dir())
    clips = []
    for spk in speakers[:n]:
        wavs = sorted(spk.glob("*.wav"))
        if wavs:
            clips.append(wavs[0])
    return clips


# -------------------------------------------------------------- step 1 ----

def transcribe_words(asr, chunk: np.ndarray) -> list[dict]:
    """Word-level timestamps (seconds, relative to the window)."""
    out = asr({"raw": chunk, "sampling_rate": SR}, return_timestamps="word",
              generate_kwargs={"language": "en", "task": "transcribe"})
    words = []
    for c in out.get("chunks", []):
        start, end = c["timestamp"]
        text = c["text"].strip()
        if not text or start is None:
            continue
        if end is None:
            end = min(start + 0.5, WINDOW_S)
        words.append({"word": text, "start": float(start), "end": float(end)})
    return words


# -------------------------------------------------------------- step 3 ----

@torch.no_grad()
def encoder_states(asr, chunk: np.ndarray) -> np.ndarray:
    """All encoder hidden states for one window: (n_layers + 1, 1500, dim)."""
    feats = asr.feature_extractor(chunk, sampling_rate=SR, return_tensors="pt").input_features
    enc = asr.model.get_encoder()
    out = enc(feats.to(asr.model.device, asr.model.dtype), output_hidden_states=True)
    return torch.stack(out.hidden_states, dim=0)[:, 0].float().cpu().numpy()


def pool_word(states: np.ndarray, start: float, end: float) -> np.ndarray:
    """Average the encoder frames covering [start, end): (n_layers + 1, dim)."""
    a = min(int(math.floor(start / FRAME_S)), N_FRAMES - 1)
    b = min(max(int(math.ceil(end / FRAME_S)), a + 1), N_FRAMES)
    return states[:, a:b].mean(axis=1)


# -------------------------------------------------------------- step 2 ----

SENTENCE_END = re.compile(r"[.!?]$")


def sentence_prefixes(words: list[str]) -> list[str]:
    """For each word, the text of its sentence up to and including it."""
    prefixes, current = [], []
    for w in words:
        current.append(w)
        prefixes.append(" ".join(current))
        if SENTENCE_END.search(w):
            current = []
    return prefixes


class SentimentScorer:
    """Stand-in for the LLM: a RoBERTa sentiment classifier (neg / neu / pos).

    score = P(positive) - P(negative), which lies in [-1, +1].
    """

    MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(self.MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.MODEL).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_neg, self.i_neu, self.i_pos = labels["negative"], labels["neutral"], labels["positive"]

    @torch.no_grad()
    def __call__(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        probs = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                           max_length=128, return_tensors="pt")
            probs.append(torch.softmax(self.model(**enc).logits, dim=-1).numpy())
        p = np.concatenate(probs) if probs else np.zeros((0, 3))
        return p[:, [self.i_neg, self.i_neu, self.i_pos]]


# ---------------------------------------------------------------- main ----

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*", type=Path, help="audio files to process")
    ap.add_argument("--n-clips", type=int, default=4, help="if --clips is not given: one clip from each of the first N speakers")
    ap.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO)
    ap.add_argument("--model", default="openai/whisper-base")
    ap.add_argument("--out", type=Path, default=ROOT / "Phase2" / "output")
    args = ap.parse_args()

    clips = args.clips or pick_clips(args.audio_dir, args.n_clips)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Loading {args.model} ...")
    asr = hf_pipeline("automatic-speech-recognition", model=args.model, device="cpu")
    print(f"Loading sentiment stand-in {SentimentScorer.MODEL} ...")
    scorer = SentimentScorer()

    rows, acts, transcripts = [], [], []
    for clip in clips:
        print(f"\n[{clip.parent.name}/{clip.name}]")
        x = load_audio(clip)
        clip_words = []
        for offset, chunk in windows(x):
            words = transcribe_words(asr, chunk)             # step 1
            states = encoder_states(asr, chunk)              # step 3 (whole window)
            for w in words:
                acts.append(pool_word(states, w["start"], w["end"]))
                clip_words.append({
                    "clip": clip.name,
                    "speaker": clip.parent.name,
                    "word": w["word"],
                    "start": round(offset + w["start"], 3),
                    "end": round(offset + w["end"], 3),
                })
            print(f"  window @{offset:4.0f}s: {len(words)} words")

        # step 2: score each word's sentence-so-far
        prefixes = sentence_prefixes([w["word"] for w in clip_words])
        p = scorer(prefixes)
        for w, pre, (pn, pu, pp) in zip(clip_words, prefixes, p):
            w.update(prefix=pre, score=round(float(pp - pn), 4),
                     p_neg=round(float(pn), 4), p_neu=round(float(pu), 4), p_pos=round(float(pp), 4))
        rows.extend(clip_words)
        text = " ".join(w["word"] for w in clip_words)
        transcripts.append(f"## {clip.parent.name}/{clip.name}\n{text}\n")
        print(f"  {text[:160]}{'...' if len(text) > 160 else ''}")

    df = pd.DataFrame(rows)
    A = np.stack(acts).astype(np.float32) if acts else np.zeros((0,), np.float32)
    assert len(df) == len(A)
    df.to_csv(args.out / "words.csv", index=False, encoding="utf-8")
    np.save(args.out / "activations.npy", A)
    (args.out / "transcripts.txt").write_text("\n".join(transcripts), encoding="utf-8")
    (args.out / "meta.json").write_text(json.dumps({
        "stt_model": args.model,
        "sentiment_model": SentimentScorer.MODEL + " (stand-in for LLM)",
        "score": "P(pos) - P(neg) of the sentence so far",
        "activation": "mean of Whisper encoder frames over the word's span, every layer",
        "activations_shape": list(A.shape),
        "frame_seconds": FRAME_S,
        "window_seconds": WINDOW_S,
        "clips": [str(c) for c in clips],
    }, indent=2), encoding="utf-8")

    print(f"\nDone in {time.time() - t0:.0f}s: {len(df)} words from {len(clips)} clips")
    print(f"activations: {A.shape}  (words, encoder layers + input, hidden dim)")
    if len(df):
        s = df["score"]
        print(f"sentiment score: mean {s.mean():+.3f}, std {s.std():.3f}, "
              f"min {s.min():+.3f}, max {s.max():+.3f}")
        print(f"  |score| > 0.5 for {(s.abs() > 0.5).mean():.0%} of words")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
