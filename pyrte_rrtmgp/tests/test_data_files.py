"""Offline regression tests for the shared RRTMGP data cache."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
import requests
from urllib3.response import HTTPResponse

from pyrte_rrtmgp.rrtmgp import data_files

Cache = tuple[Path, bytes, Mock]


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cache:
    monkeypatch.setattr(data_files, "get_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(data_files, "REF", "v1.9")
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tar:
        for name in ("coefficients", "examples/input"):
            member = tarfile.TarInfo(f"rrtmgp-data-1.9/{name}")
            content = name.encode()
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))

    def respond(url: str, *, stream: bool) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response.raw = HTTPResponse(
            body=io.BytesIO(payload.getvalue()), preload_content=False
        )
        return response

    get = Mock(side_effect=respond)
    monkeypatch.setattr(data_files.requests, "get", get)
    return tmp_path, payload.getvalue(), get


def test_warm_cache_is_read_only(cache: Cache, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _, get = cache
    path = data_files.download_rrtmgp_data()
    assert path == str(root / "rrtmgp-data-1.9")
    table = Path(path) / "coefficients"
    os.utime(table, (1000, 1000))
    monkeypatch.setattr(tarfile.TarFile, "extractall", Mock(side_effect=AssertionError))

    assert data_files.download_rrtmgp_data() == path
    assert table.stat().st_mtime == 1000
    assert get.call_count == 1


def test_shared_cold_start(cache: Cache, monkeypatch: pytest.MonkeyPatch) -> None:
    root, payload, get = cache
    writing, release = Event(), Event()

    def paused_stream(self: requests.Response, chunk_size: int) -> Iterator[bytes]:
        yield payload[:10]
        writing.set()
        assert release.wait(10)
        yield payload[10:]

    monkeypatch.setattr(requests.Response, "iter_content", paused_stream)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(data_files.download_rrtmgp_data)
        try:
            assert writing.wait(10)
            second = pool.submit(data_files.download_rrtmgp_data)
            # A caller must not see an incomplete archive at the shared path.
            assert not (root / "v1.9.tar.gz").exists()
        finally:
            release.set()
        assert first.result() == second.result()

    assert (Path(first.result()) / "examples/input").read_bytes() == b"examples/input"
    assert get.call_count == 1


@pytest.mark.parametrize("step", ["download", "extract"])
def test_interrupted_population_can_retry(
    cache: Cache, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    root, payload, _ = cache

    def broken_stream(self: requests.Response, chunk_size: int) -> Iterator[bytes]:
        yield payload[:10]
        raise requests.ConnectionError("download interrupted")

    def broken_extract(self: tarfile.TarFile, path: Path, **kwargs: object) -> None:
        member = self.next()
        assert member is not None
        self.extract(member, path, filter="data")
        raise OSError("extraction interrupted")

    with monkeypatch.context() as patch:
        if step == "download":
            patch.setattr(requests.Response, "iter_content", broken_stream)
        else:
            patch.setattr(tarfile.TarFile, "extractall", broken_extract)
        with pytest.raises((requests.ConnectionError, OSError), match="interrupted"):
            data_files.download_rrtmgp_data()
    assert not (root / "rrtmgp-data-1.9").exists()

    table = Path(data_files.download_rrtmgp_data()) / "examples/input"
    assert table.read_bytes() == b"examples/input"


def test_incomplete_legacy_extraction_preserves_good_files(cache: Cache) -> None:
    root, payload, get = cache
    (root / "v1.9.tar.gz").write_bytes(payload)
    # The old downloader accepted archives without a checksum sidecar, too.
    directory = root / "rrtmgp-data-1.9"
    directory.mkdir()
    good = directory / "coefficients"
    good.write_bytes(b"coefficients")
    os.utime(good, (1000, 1000))

    assert data_files.download_rrtmgp_data() == str(directory)
    assert good.stat().st_mtime == 1000
    assert (directory / "examples/input").read_bytes() == b"examples/input"
    get.assert_not_called()


def test_mismatched_archive_checksum_is_not_accepted(cache: Cache) -> None:
    root, payload, get = cache
    path = data_files.download_rrtmgp_data()
    (root / "v1.9.tar.gz").write_bytes(b"incomplete")

    assert data_files.download_rrtmgp_data() == path
    assert (root / "v1.9.tar.gz").read_bytes() == payload
    assert (root / "v1.9.tar.gz.sha256").read_text() == (
        hashlib.sha256(payload).hexdigest()
    )
    assert get.call_count == 2
