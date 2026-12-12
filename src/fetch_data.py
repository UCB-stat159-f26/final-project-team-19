"""Download raw BPD Transparency Hub data into ``data/raw/``.

Run from the repository root with ``make data`` or ``python -m src.fetch_data``.
Files that already exist are skipped; pass ``--force`` to download again.

Sources (all public, listed on
https://bpd-transparency-initiative-berkeleypd.hub.arcgis.com, checked 2026-12-10):

* Calls for Service: ArcGIS feature service ``callsforservice_csv`` (2021 to now)
* Crime Cases: ArcGIS feature service ``Berkeley_PD_Cases_2016_to_Current``
* Stop Data, Oct 2020 to Dec 2023: Hub CSV item 35cc0ccb17ba400b93cba5db5a37b140
* Stop Data, 2024 to now: Hub CSV item 078f7d987228453ca30cf7a99311d8de

Feature-service dates come back as epoch milliseconds in UTC and are written
to the raw CSV unchanged; the clean steps convert them to Berkeley local time.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

SERVICE_ROOT = "https://services7.arcgis.com/vIHhVXjE1ToSg0Fz/arcgis/rest/services"
ITEM_ROOT = "https://www.arcgis.com/sharing/rest/content/items"

FEATURE_SERVICES = {
    "calls_raw.csv": f"{SERVICE_ROOT}/callsforservice_csv/FeatureServer/0",
    "crime_raw.csv": f"{SERVICE_ROOT}/Berkeley_PD_Cases_2016_to_Current/FeatureServer/0",
}

CSV_ITEMS = {
    "stops_2020_2023_raw.csv": f"{ITEM_ROOT}/35cc0ccb17ba400b93cba5db5a37b140/data",
    "stops_2024_current_raw.csv": f"{ITEM_ROOT}/078f7d987228453ca30cf7a99311d8de/data",
}


def fetch_feature_layer(layer_url, page_size=1000, pause=0.1, session=None):
    """Download every record of an ArcGIS feature layer as a DataFrame.

    Pages through the layer's ``/query`` endpoint ordered by ``ObjectId``.

    Parameters
    ----------
    layer_url : str
        URL of the layer, ending in ``/FeatureServer/<n>``.
    page_size : int, default 1000
        Records per request (the BPD layers cap this at 1000).
    pause : float, default 0.1
        Seconds to sleep between requests, to be polite to the server.
    session : requests.Session or None
        Optional session to reuse connections.

    Returns
    -------
    pandas.DataFrame
        One row per feature, one column per attribute. Date fields stay as
        epoch milliseconds (UTC).
    """
    session = session or requests.Session()
    rows, offset = [], 0
    while True:
        params = {
            "where": "1=1",
            "outFields": "*",
            "orderByFields": "ObjectId",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "returnGeometry": "false",
            "f": "json",
        }
        resp = session.get(f"{layer_url}/query", params=params, timeout=120)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ArcGIS error from {layer_url}: {payload['error']}")
        feats = payload.get("features", [])
        rows.extend(f["attributes"] for f in feats)
        offset += len(feats)
        if not feats or not payload.get("exceededTransferLimit", False):
            break
        if offset % 20000 < page_size:
            print(f"  ... {offset:,} records", flush=True)
        time.sleep(pause)
    return pd.DataFrame(rows)


def download_csv(url, dest, session=None):
    """Stream a file from ``url`` to ``dest`` without loading it into memory.

    Parameters
    ----------
    url : str
        Direct download URL, for example a Hub item's ``/data`` endpoint.
    dest : pathlib.Path
        Local path to write. An existing file is overwritten.
    session : requests.Session or None
        Optional session to reuse connections.

    Returns
    -------
    pathlib.Path
        ``dest``, after the download finishes.

    Raises
    ------
    requests.HTTPError
        If the server answers with an error status.
    """
    session = session or requests.Session()
    with session.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    return dest


def main(argv=None):
    """Download every raw file listed in ``CSV_ITEMS`` and ``FEATURE_SERVICES``.

    Files that already exist in ``data/raw/`` are skipped unless ``--force``
    is given.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments; ``None`` reads them from ``sys.argv``.

    Returns
    -------
    int
        Exit status, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for name, url in CSV_ITEMS.items():
        dest = RAW_DIR / name
        if dest.exists() and not args.force:
            print(f"skip {name} (exists)")
            continue
        print(f"download {name}")
        download_csv(url, dest, session=session)

    for name, url in FEATURE_SERVICES.items():
        dest = RAW_DIR / name
        if dest.exists() and not args.force:
            print(f"skip {name} (exists)")
            continue
        print(f"download {name} (paged, a few minutes)")
        df = fetch_feature_layer(url, session=session)
        df.to_csv(dest, index=False)
        print(f"  wrote {len(df):,} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
