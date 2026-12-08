"""Download what Pipeline B+ needs from the private DAIC-WOZ copy on the Hugging Face hub.

* the four AVEC 2017 split files (train / dev / test labels)  -> data/
* the transcript of every session, taken out of <id>_P.zip  -> data/transcripts/

Only the transcript file is read from each zip (range requests), so the audio and video
are never downloaded. DAIC-WOZ is licensed by USC ICT: keep the repository private and do
not publish anything inside data/. Set HF_TOKEN in the environment before running.
"""
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfFileSystem, hf_hub_download

REPO_ID = "zoyazahid152/diacwoz-dataset"
SPLITS = ["train_split_Depression_AVEC2017.csv", "dev_split_Depression_AVEC2017.csv",
          "test_split_Depression_AVEC2017.csv", "full_test_split.csv"]

os.makedirs("data/transcripts", exist_ok=True)
for name in SPLITS:
    hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir="data")

fs = HfFileSystem()
repo_path = f"datasets/{REPO_ID}"
session_ids = sorted({f.split("/")[-1].split("_")[0] for f in fs.ls(repo_path, detail=False) if f.endswith("_P.zip")})


def is_transcript(member):
    # some zips also contain macOS resource files (__MACOSX/._xxx), which are not the transcript
    base = member.split("/")[-1]
    return member.endswith("TRANSCRIPT.csv") and "__MACOSX" not in member and not base.startswith("._")


def fetch(sid):
    target = f"data/transcripts/{sid}_TRANSCRIPT.csv"
    if os.path.exists(target):
        return "cached"
    with fs.open(f"{repo_path}/{sid}_P.zip", "rb", block_size=2 ** 20) as fh:
        zf = zipfile.ZipFile(fh)
        member = next(m for m in zf.namelist() if is_transcript(m))
        with open(target, "wb") as out:
            out.write(zf.read(member))
    return "downloaded"


with ThreadPoolExecutor(6) as pool:
    status = list(pool.map(fetch, session_ids))
print(f"{len(status)} transcripts ({status.count('downloaded')} downloaded now)")
