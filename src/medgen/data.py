"""Download MedMNIST v2 files and serve them as arrays.

MedMNIST (Yang et al., 2023, CC BY 4.0) ships fixed train/val/test splits, used here as is.
"""

from __future__ import annotations

import hashlib
import http.client
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_URL = "https://zenodo.org/records/10519652/files"
_ATTEMPTS = 6
_CHUNK = 1 << 16


@dataclass(frozen=True)
class Source:
    file: str
    md5: str
    classes: tuple[str, ...]


SOURCES = {
    "xray": Source(
        "pneumoniamnist.npz", "28209eda62fecd6e6a2d98b1501bb15f", ("normal", "pneumonia")
    ),
    "blood": Source(
        "bloodmnist.npz",
        "7053d0359d879ad8a5505303e11de1dc",
        (
            "basophil",
            "eosinophil",
            "erythroblast",
            "immature granulocyte",
            "lymphocyte",
            "monocyte",
            "neutrophil",
            "platelet",
        ),
    ),
}
XRAY_NORMAL = 0


@dataclass(frozen=True)
class Split:
    """Images in [0, 1] with shape (n, 28, 28, channels) and integer labels."""

    images: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.images)

    def only(self, label: int) -> Split:
        keep = self.labels == label
        return Split(self.images[keep], self.labels[keep])


@dataclass(frozen=True)
class Dataset:
    train: Split
    val: Split
    test: Split
    classes: tuple[str, ...]


def _md5(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def _fetch(url: str, path: Path) -> None:
    """Download `url` to `path`, resuming after dropped connections."""
    for attempt in range(1, _ATTEMPTS + 1):
        done = path.stat().st_size if path.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                # 206 continues the partial file; 200 means the server sent it from the start.
                with path.open("ab" if response.status == 206 else "wb") as file:
                    while chunk := response.read(_CHUNK):
                        file.write(chunk)
                    expected = response.headers.get("Content-Length")
                    written = file.tell() - (done if response.status == 206 else 0)
            if expected is None or written == int(expected):
                return
        except urllib.error.HTTPError as error:
            if error.code == 416:  # nothing left to download
                return
            if error.code < 500 and error.code != 429:
                raise
        except (OSError, http.client.HTTPException):
            pass
        if attempt < _ATTEMPTS:
            time.sleep(2**attempt)
    raise RuntimeError(f"could not download {url} after {_ATTEMPTS} attempts")


def download(name: str, root: Path | str = "data") -> Path:
    """Fetch one dataset and verify its checksum; a cached file is reused."""
    source, root = SOURCES[name], Path(root)
    path = root / source.file
    if path.exists():
        return path
    root.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    print(f"downloading {source.file} ...", flush=True)
    _fetch(f"{BASE_URL}/{source.file}?download=1", partial)
    if _md5(partial) != source.md5:
        partial.unlink()
        raise RuntimeError(f"{source.file}: checksum mismatch, please run the download again")
    partial.replace(path)
    return path


def load(name: str, root: Path | str = "data") -> Dataset:
    """Return the `xray` (28x28x1) or `blood` (28x28x3) dataset."""
    with np.load(download(name, root)) as arrays:

        def split(part: str) -> Split:
            images = arrays[f"{part}_images"].astype("float32") / 255.0
            if images.ndim == 3:
                images = images[..., None]
            return Split(images, arrays[f"{part}_labels"].astype("int64").reshape(-1))

        return Dataset(split("train"), split("val"), split("test"), SOURCES[name].classes)
