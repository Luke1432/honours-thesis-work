"""A stronger acoustic baseline: eGeMAPS features for every CREMA-D clip.

eGeMAPS (the extended Geneva Minimalistic Acoustic Parameter Set, Eyben et al.
2016) is the standard hand-designed feature set in speech-emotion research:
88 numbers per clip describing pitch, loudness, voice quality (jitter, shimmer,
harmonics-to-noise ratio), spectral shape (formants, MFCCs, spectral slope)
and rhythm (rate of loudness peaks, lengths of voiced and unvoiced stretches).
It is computed with openSMILE, the reference implementation.

The 13 simple features in pipeline.py are a weak baseline. If Whisper still
beats eGeMAPS, its advantage is not just "it measures loudness and pitch
better than my 13 features do".

Output: Phase2b/output/egemaps.csv, one row per clip (file + 88 eg_* columns).
It is keyed by file name, so probe.py can join it to any clips*.csv.
Usage:  python Phase2b/acoustic_egemaps.py      (all 7,442 clips; a few minutes)
"""

import time
from pathlib import Path

import opensmile
import pandas as pd

HERE = Path(__file__).resolve().parent
WAVS = HERE / "data" / "cremad" / "AudioWAV"
OUT = HERE / "output" / "egemaps.csv"


PART = OUT.with_name("egemaps_inprogress.csv")  # saved every 250 clips, so a stopped run resumes


def main():
    files = sorted(WAVS.glob("*.wav"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(PART) if PART.exists() else pd.DataFrame()
    seen = set(done["file"]) if len(done) else set()
    todo = [f for f in files if f.name not in seen]
    print(f"{len(seen)} clips already done, {len(todo)} to go", flush=True)
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)
    t0, rows = time.time(), []

    def save():
        nonlocal done, rows
        if rows:
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(PART, index=False)
            rows = []

    for i, f in enumerate(todo, 1):
        try:
            feats = smile.process_file(str(f)).iloc[0]
            row = {"file": f.name, **{f"eg_{k}": float(v) for k, v in feats.items()}}
        except Exception as e:  # a broken file (the dataset README lists two) stays as NaN
            print(f"  {f.name}: {e}", flush=True)
            row = {"file": f.name}
        rows.append(row)
        if i % 250 == 0 or i == len(todo):
            save()
            print(f"  {len(seen) + i}/{len(files)}  ({time.time() - t0:.0f}s)", flush=True)
    save()
    done.sort_values("file").to_csv(OUT, index=False)
    PART.unlink(missing_ok=True)
    print(f"wrote {OUT}: {len(done)} clips x {done.shape[1] - 1} features", flush=True)


if __name__ == "__main__":
    main()
