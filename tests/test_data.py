import hashlib
import io

import numpy as np
import pytest

from medgen import data


class Response(io.BytesIO):
    def __init__(self, body, status, length=None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


@pytest.fixture
def server(monkeypatch):
    """Serve a tiny npz whose first two connections fail: one drops half way, one times out."""
    rng = np.random.default_rng(0)
    arrays = {}
    for part, n in (("train", 6), ("val", 4), ("test", 4)):
        arrays[f"{part}_images"] = rng.integers(0, 256, (n, 28, 28), dtype=np.uint8)
        arrays[f"{part}_labels"] = (np.arange(n) % 2).reshape(-1, 1).astype(np.uint8)
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    body = buffer.getvalue()
    source = data.Source("tiny.npz", hashlib.md5(body).hexdigest(), ("normal", "pneumonia"))
    requests = []

    def urlopen(request, timeout):
        start = request.get_header("Range")
        requests.append(start)
        if len(requests) == 1:
            return Response(body[:100], 200, length=len(body))
        if len(requests) == 2:
            raise TimeoutError
        return Response(body[100:], 206)

    monkeypatch.setitem(data.SOURCES, "xray", source)
    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    return arrays, requests


def test_download_resumes_and_caches(server, tmp_path):
    arrays, requests = server
    dataset = data.load("xray", tmp_path)
    assert requests == [None, "bytes=100-", "bytes=100-"]
    assert dataset.train.images.shape == (6, 28, 28, 1)
    assert dataset.test.labels.tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(dataset.val.images[..., 0] * 255, arrays["val_images"], atol=1e-3)
    data.load("xray", tmp_path)
    assert len(requests) == 3


def test_corrupt_download_is_rejected(server, tmp_path, monkeypatch):
    wrong = data.Source("tiny.npz", "0" * 32, ("normal", "pneumonia"))
    monkeypatch.setitem(data.SOURCES, "xray", wrong)
    with pytest.raises(RuntimeError, match="checksum"):
        data.download("xray", tmp_path)
    assert not list(tmp_path.iterdir())


def test_only_keeps_one_class(xray):
    healthy = xray.train.only(0)
    assert len(healthy) == 128
    assert set(healthy.labels) == {0}
