# Phase 2b: does Whisper hear emotion in the voice?

Phase 2 ran Dr. Pu's four-step plan on audiobook narration. That speech has very
little emotion in the voice, and its sentiment labels came from the words, so the
result was inconclusive. Phase 2b reruns the experiment on **CREMA-D**. In CREMA-D,
91 actors say the same 12 sentences in 6 emotions. The words are fixed, so any
emotion a probe finds in Whisper's activations has to come from *how* the sentence
was said.

Phase 2 is untouched. Everything here lives in `Phase2b/`.

## What changed from Phase 2

| | Phase 2 | Phase 2b |
|---|---|---|
| Data | 4 audiobook clips (LibriVox), 4 speakers | CREMA-D: 7,442 acted clips, 91 actors |
| Unit | one word | one clip (2 to 3 s, one sentence) |
| Label | text sentiment of the sentence so far | the acted emotion (6 classes), plus valence: happy +1, neutral 0, others -1 |
| Transcription | Whisper, for words and timestamps | not needed: the 12 sentences are known |
| Activations | encoder frames averaged over each word | encoder frames averaged over the clip's real audio (padding excluded) |
| Testing | leave one speaker out (4 folds) | 5 folds split by actor; metrics averaged over folds |
| Key control | word position in time | **simple acoustics**: loudness, pitch, duration, brightness |
| Other controls | shuffled scores, text only | shuffled labels, text only (sentence + text score) |

## Files

| File | What it does | Writes |
|---|---|---|
| `download_cremad.py` | Downloads the 7,442 WAV files plus crowd ratings and actor demographics | `data/cremad/` (about 600 MB; git-ignored) |
| `pipeline.py` | Steps 1 to 3: labels, acoustic features, Whisper-base encoder activations | `output/clips.csv`, `output/activations.npy`, `output/meta.json` |
| `probe.py` | Step 4: linear probes per layer, with all baselines | `output/probe_results.json`, `output/probe_layers.png`, `output/confusion.png` |

## Run it (from the Thesis folder)

```
python Phase2b/download_cremad.py
python Phase2b/pipeline.py            # about 2 h on CPU; resumes if stopped
python Phase2b/probe.py --n-perm 30
```

Quick test: `python Phase2b/pipeline.py --limit 60`, then `python Phase2b/probe.py --suffix _limit60 --n-perm 2`.

## Reading the result

- **Whisper above the acoustic baseline:** Whisper's activations carry emotional
  information beyond loudness, pitch and duration. That is evidence for the hypothesis.
- **Whisper about equal to the acoustic baseline:** Whisper knows the emotion only
  as well as simple voice measurements do.
- **"Whisper, acoustic removed" above the shuffled band:** there is emotion
  information left after the linear acoustic part is taken out.
- **Text baseline:** should sit at chance (1/6 = 0.167), because every sentence is
  spoken in every emotion.

## Dataset

CREMA-D, Cao et al. (2014), *IEEE Transactions on Affective Computing* 5(4):377-390.
Open Database License. Source: <https://github.com/CheyneyComputerScience/CREMA-D>.
The dataset authors ask users who take it from GitHub to fill in a short
registration form, linked from their README.
