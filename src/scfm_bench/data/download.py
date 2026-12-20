"""Download source files and verify them against the size and hashes in the config."""

from __future__ import annotations

import hashlib
import logging
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from scfm_bench.data.spec import SourceFile

logger = logging.getLogger(__name__)

USER_AGENT = "scfm-bench-data-build"
_CHUNK_BYTES = 1 << 20
_TIMEOUT_S = 120
_MAX_ATTEMPTS = 3
_BACKOFF_S = 5.0


class DownloadError(RuntimeError):
    """Raised when a file cannot be fetched or does not match its expected size or hash."""


def file_digests(path: Path) -> tuple[str, str]:
    """Return (sha256, md5) of a file, read in chunks."""
    sha256, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def verify_file(path: Path, source: SourceFile) -> None:
    """Check a downloaded file against the config.

    Raises:
        DownloadError: naming the expected and found size or hash.
    """
    size = path.stat().st_size
    if size != source.size_bytes:
        raise DownloadError(f"{path}: expected {source.size_bytes} bytes, found {size}")
    sha256, md5 = file_digests(path)
    if sha256 != source.sha256:
        raise DownloadError(f"{path}: expected sha256 {source.sha256}, found {sha256}")
    if source.md5 is not None and md5 != source.md5:
        raise DownloadError(f"{path}: expected md5 {source.md5}, found {md5}")


def manual_instructions(missing: Sequence[SourceFile], directory: Path) -> str:
    """What a person must do about manual files that are not in `directory`."""
    pages = sorted({source.url for source in missing})
    listed = "\n".join(f"  {source.filename} ({source.size_bytes} bytes)" for source in missing)
    return (
        f"{len(missing)} manually downloaded file(s) are missing from {directory}. This build "
        f"does not fetch them (the source needs a sign-in). Download them from "
        f"{', '.join(pages)} and place them there with their names unchanged:\n{listed}"
    )


def _fetch(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out, _CHUNK_BYTES)


def ensure_file(source: SourceFile, dest: Path) -> bool:
    """Make sure `dest` holds the verified file, downloading it if needed.

    The download goes to a `.part` file that is renamed only after verification, so
    `dest` either does not exist or is complete and correct.

    Returns:
        True if the file was downloaded now, False if a verified copy already existed.

    Raises:
        DownloadError: if the existing or downloaded file fails verification, the
            download fails `_MAX_ATTEMPTS` times, or a manual file is missing (it is
            never fetched).
    """
    if dest.is_file():
        verify_file(dest, source)
        logger.info("have %s (verified)", dest)
        return False
    if source.manual:
        raise DownloadError(manual_instructions([source], dest.parent))

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        logger.info("download %s (attempt %d of %d)", source.url, attempt, _MAX_ATTEMPTS)
        try:
            _fetch(source.url, part)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            part.unlink(missing_ok=True)
            if attempt == _MAX_ATTEMPTS:
                raise DownloadError(f"could not download {source.url}: {exc}") from exc
            time.sleep(_BACKOFF_S * attempt)
            continue
        break
    try:
        verify_file(part, source)
    except DownloadError:
        part.unlink(missing_ok=True)
        raise
    part.rename(dest)
    return True
