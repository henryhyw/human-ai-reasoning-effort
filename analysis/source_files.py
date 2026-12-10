"""Retrieve the source releases used by the analysis."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

SOURCE_DIR = Path(__file__).resolve().parent / "source_data"

EDITING_DATA = {
    "CogARC.zip": (
        "https://zenodo.org/records/18177487/files/CogARC-dataRepository.zip?download=1",
        "eb6c5f7522d5b5e593439da6a709dee22db30be7e1873f9e16437f802b0da122",
    ),
    "LARC.zip": (
        "https://codeload.github.com/samacqua/LARC/zip/068abeaa4563c2ff56cd5276e09fd99e8c17cfec",
        "88304417d82e4c65609ccfb500a83683f07dc87050fa65343599ccc86a317dbc",
    ),
}

MODEL_RESPONSES = {
    "results_parallel_R1.csv": (
        "https://osf.io/download/68c08e6043900ed89a035924/",
        "8dafc01399202b016aeed527871abd2920fd9dc779b8600772f15d11e293e4e5",
    ),
    "zai-org_GLM-4.5-Air-FP8.csv": (
        "https://osf.io/download/68c08e52b13765b1edd65ad6/",
        "10e2047fae77056b864b1853b86d2345138d97dc1f024a68f27a99287dfc5e46",
    ),
    "Qwen_QwQ-32B.csv": (
        "https://osf.io/download/cdybj/",
        "07bfbcf307bbb8742cacdad797c3f642390c38dfff6d2b838bdbe6a8ea535c31",
    ),
}


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def fetch(name, sources):
    """Return a local copy of the specified release after checking its hash."""
    url, expected = sources[name]
    path = SOURCE_DIR / name
    if path.exists():
        if checksum(path) != expected:
            raise ValueError(f"Unexpected checksum for {path}")
        return path

    SOURCE_DIR.mkdir(exist_ok=True)
    partial = path.with_suffix(".download")
    print(f"Downloading {name}", flush=True)
    try:
        with urlopen(url, timeout=60) as download, partial.open("wb") as file:
            copyfileobj(download, file)
        if checksum(partial) != expected:
            raise ValueError(f"Unexpected checksum for {url}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path
