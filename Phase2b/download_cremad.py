"""Download CREMA-D (audio only) into Phase2b/data/cremad/.

CREMA-D: 7,442 short clips from 91 actors (48 male, 43 female, ages 20 to 74),
each saying one of 12 fixed sentences in one of 6 emotions (anger, disgust,
fear, happy, neutral, sad). Licence: Open Database License (ODbL).
Source: https://github.com/CheyneyComputerScience/CREMA-D
Paper:  Cao et al. (2014), IEEE Transactions on Affective Computing 5(4).

The repository stores audio with git-lfs, so this script lists the AudioWAV
folder through the GitHub API and fetches each file from the LFS media host.
It also fetches the crowd ratings (processedResults/summaryTable.csv) and the
actor demographics (VideoDemographics.csv). Safe to re-run: files already on
disk are skipped.

Usage (from the Thesis folder):  python Phase2b/download_cremad.py
"""

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

REPO = "CheyneyComputerScience/CREMA-D"
TREE_API = f"https://api.github.com/repos/{REPO}/git/trees/master"
MEDIA = f"https://media.githubusercontent.com/media/{REPO}/master"
RAW = f"https://raw.githubusercontent.com/{REPO}/master"
OUT = Path(__file__).resolve().parent / "data" / "cremad"
HEADERS = {"User-Agent": "thesis-dataset-download"}


def list_wavs() -> list[str]:
    top = requests.get(TREE_API, headers=HEADERS, timeout=30).json()
    sha = next(t["sha"] for t in top["tree"] if t["path"] == "AudioWAV")
    tree = requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{sha}",
                        headers=HEADERS, timeout=60).json()
    assert not tree.get("truncated"), "file listing was truncated"
    return sorted(t["path"] for t in tree["tree"] if t["path"].endswith(".wav"))


def fetch(url: str, dest: Path, tries: int = 4) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200 and r.content:
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return True
        except requests.RequestException:
            pass
    return False


def main():
    (OUT / "AudioWAV").mkdir(parents=True, exist_ok=True)
    for name in ["processedResults/summaryTable.csv", "VideoDemographics.csv", "LICENSE.txt"]:
        ok = fetch(f"{RAW}/{name}", OUT / Path(name).name)
        print(f"{name}: {'ok' if ok else 'FAILED'}")

    wavs = list_wavs()
    print(f"{len(wavs)} WAV files listed")
    failed = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        jobs = {pool.submit(fetch, f"{MEDIA}/AudioWAV/{w}", OUT / "AudioWAV" / w): w for w in wavs}
        for i, job in enumerate(as_completed(jobs), 1):
            if not job.result():
                failed.append(jobs[job])
            if i % 500 == 0 or i == len(wavs):
                print(f"  {i}/{len(wavs)}")
    if failed:
        print(f"{len(failed)} files failed (re-run to retry): {failed[:10]}")
        sys.exit(1)
    print(f"Done: {OUT}")


if __name__ == "__main__":
    main()
