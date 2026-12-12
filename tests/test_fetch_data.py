"""Tests for src.fetch_data. They use a fake session, so no network is needed."""

import pandas as pd
import pytest
import requests

from src import fetch_data


class FakeResponse:
    def __init__(self, payload=None, chunks=None, status=200):
        self._payload = payload
        self._chunks = chunks or []
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self):
        return self._payload

    def iter_content(self, chunk_size=1):
        yield from self._chunks

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeSession:
    """Returns the queued responses in order and records each request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, **kwargs):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


def _page(ids, more):
    return FakeResponse({"features": [{"attributes": {"ObjectId": i}} for i in ids],
                         "exceededTransferLimit": more})


def test_fetch_feature_layer_pages_until_done():
    session = FakeSession([_page([1, 2], True), _page([3, 4], True), _page([5], False)])
    df = fetch_data.fetch_feature_layer("https://x/FeatureServer/0", page_size=2,
                                        pause=0, session=session)
    assert df["ObjectId"].tolist() == [1, 2, 3, 4, 5]
    assert [c[1]["resultOffset"] for c in session.calls] == [0, 2, 4]
    assert all(c[0] == "https://x/FeatureServer/0/query" for c in session.calls)


def test_fetch_feature_layer_empty_layer():
    session = FakeSession([_page([], False)])
    df = fetch_data.fetch_feature_layer("https://x/FeatureServer/0", pause=0, session=session)
    assert isinstance(df, pd.DataFrame) and df.empty


def test_fetch_feature_layer_raises_on_arcgis_error():
    session = FakeSession([FakeResponse({"error": {"code": 400}})])
    with pytest.raises(RuntimeError):
        fetch_data.fetch_feature_layer("https://x/FeatureServer/0", pause=0, session=session)


def test_download_csv_writes_chunks(tmp_path):
    dest = tmp_path / "out.csv"
    session = FakeSession([FakeResponse(chunks=[b"a,b\n", b"1,2\n"])])
    assert fetch_data.download_csv("https://x/data", dest, session=session) == dest
    assert dest.read_bytes() == b"a,b\n1,2\n"


def test_download_csv_raises_on_http_error(tmp_path):
    session = FakeSession([FakeResponse(status=404)])
    with pytest.raises(requests.HTTPError):
        fetch_data.download_csv("https://x/data", tmp_path / "out.csv", session=session)


def test_main_skips_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_data, "RAW_DIR", tmp_path)
    for name in list(fetch_data.CSV_ITEMS) + list(fetch_data.FEATURE_SERVICES):
        (tmp_path / name).write_text("x\n")

    def fail(*args, **kwargs):
        raise AssertionError("should not download")

    monkeypatch.setattr(fetch_data, "download_csv", fail)
    monkeypatch.setattr(fetch_data, "fetch_feature_layer", fail)
    assert fetch_data.main([]) == 0
