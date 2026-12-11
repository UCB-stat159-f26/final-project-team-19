
"""Calls for Service cleaning and campus event analysis.

Owner: Darren
"""

import numpy as np
import pandas as pd

from src.common import (
    WINDOW_START,
    WINDOW_END,
    epoch_ms_to_local,
    add_time_columns,
    restrict_window,
)


def clean_cfs(raw, start=WINDOW_START, end=WINDOW_END):
    """Clean raw Berkeley Police Calls for Service records.

    Cleaning steps
    --------------
    1. Convert UTC epoch milliseconds to Berkeley local time and
       remove records with missing or invalid timestamps.
    2. Remove duplicate incident numbers, keeping the first
       valid record per incident.
    3. Strip whitespace from source values and classify calls
       as public-initiated when the source is nonmissing and
       is not Officer Initiated, On View, or Traffic Stop.
    4. Standardize priority values by treating blank levels
       as missing and retain the original call type.
    5. Add standardized time columns and restrict records
       to the common study window.
    6. Select the required output columns and sort by timestamp.
       Address fields are excluded to reduce file size.

    Parameters
    ----------
    raw : pandas.DataFrame
        Raw Calls for Service records.
    start : str
        Inclusive start date in YYYY-MM-DD format.
    end : str
        Inclusive end date in YYYY-MM-DD format.

    Returns
    -------
    pandas.DataFrame
        Cleaned incident-level records with standardized time
        columns, incident number, call type, source, priority,
        and a boolean public_initiated indicator.

    Raises
    ------
    ValueError
        If required columns are missing or the date range
        is invalid.
    """
    required = [
        "Incident_Number",
        "CreateDatetime",
        "Call_Type",
        "Source",
        "Priority",
    ]

    missing = [col for col in required if col not in raw.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    start_date = pd.to_datetime(start, errors="coerce")
    end_date = pd.to_datetime(end, errors="coerce")

    if (
        pd.isna(start_date)
        or pd.isna(end_date)
        or start_date > end_date
    ):
        raise ValueError("Invalid study window.")

    df = raw.copy()

    # 1. Convert timestamps and remove missing times
    df["timestamp"] = epoch_ms_to_local(df["CreateDatetime"])
    df = df.dropna(subset=["timestamp"]).copy()

    # 2. Remove duplicate incidents
    df = df.drop_duplicates(
        subset="Incident_Number", keep="first"
    ).copy()

    # 3. Classify call sources
    df["source"] = df["Source"].astype("string").str.strip()
    df["source"] = df["source"].replace("", pd.NA)

    officer_sources = {
        "Officer Initiated",
        "On View",
        "Traffic Stop",
    }

    df["public_initiated"] = (
        df["source"].notna()
        & ~df["source"].isin(officer_sources)
    ).astype(bool)

    # 4. Standardize priority and incident information
    df["priority"] = df["Priority"].astype("string").str.strip()
    df["priority"] = df["priority"].replace(
        {"Level": pd.NA, "": pd.NA}
    )

    df["incident_number"] = df["Incident_Number"]
    df["call_type"] = df["Call_Type"]

    # 5. Add time columns and restrict study window
    df = add_time_columns(df, "timestamp")
    df = restrict_window(df, start=start, end=end)

    # 6. Select and order output columns
    columns = [
        "timestamp",
        "date",
        "hour",
        "dow",
        "beat",
        "incident_number",
        "call_type",
        "source",
        "priority",
        "public_initiated",
    ]

    return (
        df[columns]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
