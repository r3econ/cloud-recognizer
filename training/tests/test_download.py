import pytest

from cloudrec import download
from cloudrec.download import fetch, select_negative_ids


def write_open_images_csvs(tmp_path):
    classes = tmp_path / "c.csv"
    classes.write_text("LabelName,DisplayName\n/m/01bqvp,Sky\n/m/0csby,Cloud\n/m/01g317,Person\n")
    labels = tmp_path / "l.csv"
    labels.write_text(
        "ImageID,Source,LabelName,Confidence\n"
        "img1,human,/m/01g317,1\nimg2,human,/m/01bqvp,1\n"
        "img3,human,/m/01g317,1\nimg3,human,/m/0csby,0\nimg4,human,/m/0csby,1\n"
        + "".join(f"extra{i},human,/m/01g317,1\n" for i in range(20)))
    return labels, classes


def test_select_negative_ids_excludes_sky_and_cloud(tmp_path):
    labels, classes = write_open_images_csvs(tmp_path)
    selected = select_negative_ids(labels, classes, count=100)
    assert "img1" in selected and "img3" in selected
    assert "img2" not in selected and "img4" not in selected
    assert len(selected) == 22


def test_select_negative_ids_deterministic(tmp_path):
    labels, classes = write_open_images_csvs(tmp_path)
    first = select_negative_ids(labels, classes, count=5, seed=7)
    assert len(first) == 5
    assert first == select_negative_ids(labels, classes, count=5, seed=7)


class FakeResponse:
    def __init__(self, chunks, fail_after=None):
        self.chunks, self.fail_after = chunks, fail_after

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i == self.fail_after:
                raise ConnectionError("connection dropped")
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_skips_existing(tmp_path, monkeypatch):
    dest = tmp_path / "x.zip"
    dest.write_bytes(b"data")
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: pytest.fail("network used"))
    assert fetch("https://example.invalid/x.zip", dest) == dest


def test_fetch_downloads(tmp_path, monkeypatch):
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: FakeResponse([b"ab", b"cd"]))
    assert fetch("https://example.invalid/x.zip", tmp_path / "x.zip").read_bytes() == b"abcd"


def test_fetch_writes_atomically(tmp_path, monkeypatch):
    monkeypatch.setattr(download.requests, "get", lambda *a, **k: FakeResponse([b"ab", b"cd"], fail_after=1))
    with pytest.raises(ConnectionError):
        fetch("https://example.invalid/x.zip", tmp_path / "x.zip")
    assert list(tmp_path.iterdir()) == []
