import hashlib
import urllib.error
from pathlib import Path

import pytest

from scfm_bench.data import download
from scfm_bench.data.download import DownloadError, ensure_file
from scfm_bench.data.spec import SourceFile

CONTENT = b"twelve bytes"


def _source(content: bytes = CONTENT) -> SourceFile:
    return SourceFile(
        role="h5ad",
        url="https://example.invalid/file.bin",
        filename="file.bin",
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        md5=hashlib.md5(content, usedforsecurity=False).hexdigest(),
    )


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download.time, "sleep", lambda _seconds: None)


def test_downloads_verifies_and_renames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download, "_fetch", lambda _url, dest: dest.write_bytes(CONTENT))
    dest = tmp_path / "raw" / "file.bin"
    assert ensure_file(_source(), dest) is True
    assert dest.read_bytes() == CONTENT
    assert not dest.with_name("file.bin.part").exists()


def test_existing_verified_file_is_not_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_url: str, _dest: Path) -> None:
        raise AssertionError("must not download")

    monkeypatch.setattr(download, "_fetch", fail)
    dest = tmp_path / "file.bin"
    dest.write_bytes(CONTENT)
    assert ensure_file(_source(), dest) is False


@pytest.mark.parametrize(
    ("served", "message"),
    [(b"short", "expected 12 bytes"), (b"twelve bytez", "expected sha256")],
)
def test_wrong_download_fails_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, served: bytes, message: str
) -> None:
    monkeypatch.setattr(download, "_fetch", lambda _url, dest: dest.write_bytes(served))
    dest = tmp_path / "file.bin"
    with pytest.raises(DownloadError, match=message):
        ensure_file(_source(), dest)
    assert list(tmp_path.iterdir()) == []


def test_wrong_md5_fails(tmp_path: Path) -> None:
    dest = tmp_path / "file.bin"
    dest.write_bytes(CONTENT)
    source = _source().model_copy(update={"md5": "0" * 32})
    with pytest.raises(DownloadError, match="expected md5"):
        ensure_file(source, dest)


def test_retries_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def flaky(_url: str, dest: Path) -> None:
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("temporary")
        dest.write_bytes(CONTENT)

    monkeypatch.setattr(download, "_fetch", flaky)
    assert ensure_file(_source(), tmp_path / "file.bin") is True
    assert len(calls) == 3


def test_gives_up_after_the_attempt_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def down(_url: str, _dest: Path) -> None:
        calls.append(1)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(download, "_fetch", down)
    with pytest.raises(DownloadError, match="could not download"):
        ensure_file(_source(), tmp_path / "file.bin")
    assert len(calls) == 3
    assert list(tmp_path.iterdir()) == []
