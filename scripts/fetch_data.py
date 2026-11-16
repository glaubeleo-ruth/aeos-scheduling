"""EOS-Bench 묶음을 받아 data/raw/에 푼다. Colab 세션에서 실행한다.

사용: python scripts/fetch_data.py [묶음 이름 ...]   (기본값: output_s1 output_re_s1)
이미 풀려 있으면 건너뛴다.
"""
import pathlib
import sys

from huggingface_hub import hf_hub_download
import py7zr

REPO = "Ethan19YQ/EOS-Bench"
RAW = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw" if "__file__" in globals() else pathlib.Path("data/raw")


def fetch(name: str) -> None:
    if (RAW / name).is_dir():
        print(f"{name}: already extracted")
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(REPO, f"{name}.7z", repo_type="dataset", local_dir=str(RAW))
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(RAW)
    print(f"{name}: {sorted(p.name for p in (RAW / name).iterdir())}")


if __name__ == "__main__":
    for bundle in sys.argv[1:] or ["output_s1", "output_re_s1"]:
        fetch(bundle)
