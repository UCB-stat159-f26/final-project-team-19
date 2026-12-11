"""Stop Data and lagged calls analysis (owner: Tiffany)."""

import numpy as np
import pandas as pd

from src.common import (
    WINDOW_START,
    WINDOW_END,
    CONTRACT_COLUMNS,
    add_time_columns,
    restrict_window,
    aggregate_counts,
)


def clean_stops(old_raw, new_raw, start=WINDOW_START, end=WINDOW_END):
    """Clean the two raw stop datasets into a single stop-level table.

    Cleaning steps:

    1. Parse timestamps from the older dataset using DateTimeOfStop.
    2. Combine StopDate and StopTime to parse the newer dataset.
    3. Drop invalid timestamps and separate the files at January 1,
       2024 to avoid double-counting records across schemas.
    4. Keep one row per stop ID and count the number of valid person
       records associated with each stop.
    5. Harmonize stop types across the two reporting schemas.
    6. Convert response-to-call flags to nullable Boolean values.
    7. Add standardized time columns and restrict to the study window.
    8. Return the shared data contract followed by stop-specific columns.

    Parameters
    ----------
    old_raw : pandas.DataFrame
        Raw stop records from 2020 through 2023.
    new_raw : pandas.DataFrame
        Raw stop records from 2024 onward.
    start, end : str
        Inclusive study window bounds in YYYY-MM-DD format.

    Returns
    -------
    pandas.DataFrame
        One row per stop, sorted by timestamp, with standardized
        time columns, stop_id, resp_to_call, stop_type,
        n_persons and source_file.

    Raises
    ------
    ValueError
        If required columns are missing, the study window is invalid,
        or retained stop IDs are missing or overlap across files.
    """
    old = old_raw.copy()
    new = new_raw.copy()

    old_required = [
        "LEA_RecordID", "DateTimeOfStop",
        "RespToServiceCall", "TypeOfStop"
    ]

    new_required = [
        "LEA_Record_ID", "StopDate", "StopTime",
        "CallForService", "TypeOfStopDesc"
    ]

    for df, required in [(old, old_required), (new, new_required)]:
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

    if pd.Timestamp(start) > pd.Timestamp(end):
        raise ValueError("start must be before or equal to end")

    # 1. Parse old timestamps
    old["timestamp"] = pd.to_datetime(
        old["DateTimeOfStop"],
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    # 2. Parse new timestamps
    new["timestamp"] = pd.to_datetime(
        new["StopDate"].astype("string") + " " +
        new["StopTime"].astype("string"),
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    old = old.rename(columns={
        "LEA_RecordID": "stop_id",
        "RespToServiceCall": "resp_to_call",
        "TypeOfStop": "stop_type"
    })

    new = new.rename(columns={
        "LEA_Record_ID": "stop_id",
        "CallForService": "resp_to_call",
        "TypeOfStopDesc": "stop_type"
    })

    old["source_file"] = "2020_2023"
    new["source_file"] = "2024_current"

    # 3. Remove invalid timestamps and enforce the schema boundary
    old = old.dropna(subset=["timestamp"])
    new = new.dropna(subset=["timestamp"])

    boundary = pd.Timestamp("2024-01-01")

    old = old.loc[old["timestamp"] < boundary].copy()
    new = new.loc[new["timestamp"] >= boundary].copy()

    cols = [
        "timestamp", "stop_id", "resp_to_call",
        "stop_type", "source_file"
    ]

    df = pd.concat(
        [old[cols], new[cols]],
        ignore_index=True
    )

    df["stop_id"] = df["stop_id"].astype("string").str.strip()

    if df["stop_id"].isna().any() or df["stop_id"].eq("").any():
        raise ValueError("Missing stop IDs")

    # Check that IDs do not refer to stops in both files
    if df.groupby("stop_id")["source_file"].nunique().gt(1).any():
        raise ValueError("Stop IDs overlap across source files")

    # 4. Aggregate person-level records into stop-level records
    df["n_persons"] = df.groupby("stop_id")["stop_id"].transform("size")
    df = df.drop_duplicates(subset="stop_id", keep="first").copy()

    # 5. Harmonize stop types
    stop_types = df["stop_type"].astype("string").str.lower()

    df["stop_type"] = "other"

    df.loc[
        stop_types.str.contains("vehic", na=False),
        "stop_type"
    ] = "vehicle"

    df.loc[
        stop_types.str.contains("pedestrian", na=False),
        "stop_type"
    ] = "pedestrian"

    df.loc[
        stop_types.str.contains("bicycle", na=False),
        "stop_type"
    ] = "bicycle"

    # 6. Harmonize response-to-call flags
    df["resp_to_call"] = (
        df["resp_to_call"]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "yes": True,
            "y": True,
            "no": False,
            "n": False
        })
        .astype("boolean")
    )

    # 7. Apply shared time columns and study window
    df = add_time_columns(df, "timestamp")
    df = restrict_window(df, start, end)

    # 8. Enforce the shared column order
    output_cols = CONTRACT_COLUMNS + [
        "stop_id",
        "resp_to_call",
        "stop_type",
        "n_persons",
        "source_file"
    ]

    return (
        df[output_cols]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )