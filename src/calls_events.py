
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



def flag_event_days(dates, events):
    """Identify campus event days and holiday closures.

    Football games take priority when event periods overlap.
    Holiday closures are flagged independently.

    Parameters
    ----------
    dates : array-like
        Dates to classify.
    events : pandas.DataFrame
        Campus calendar containing event_type, start_date,
        end_date, and flag columns. Date ranges are inclusive.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by date with event_type, flag,
        is_event, and is_holiday columns.

    Raises
    ------
    ValueError
        If required columns are missing or dates are invalid.
    """
    required = {"event_type", "start_date", "end_date", "flag"}

    if not required.issubset(events.columns):
        raise ValueError("Missing required event columns.")

    calendar = events.copy()

    calendar["start_date"] = pd.to_datetime(
        calendar["start_date"], errors="coerce"
    )
    calendar["end_date"] = pd.to_datetime(
        calendar["end_date"], errors="coerce"
    )

    if calendar[["start_date", "end_date"]].isna().any().any():
        raise ValueError("Invalid event dates.")

    if (calendar["start_date"] > calendar["end_date"]).any():
        raise ValueError("Event start date exceeds end date.")

    index = pd.DatetimeIndex(
        pd.to_datetime(dates, errors="coerce")
    ).normalize()

    if index.isna().any():
        raise ValueError("Invalid dates.")

    index = index.unique().sort_values()

    result = pd.DataFrame(index=index)
    result.index.name = "date"

    result["event_type"] = pd.Series(
        pd.NA, index=index, dtype="string"
    )
    result["flag"] = pd.Series(
        pd.NA, index=index, dtype="string"
    )
    result["is_event"] = False
    result["is_holiday"] = False

    # Process football games last so they take priority.
    calendar["_priority"] = (
        calendar["event_type"] == "home_football_game"
    ).astype(int)

    calendar = calendar.sort_values(
        "_priority", kind="stable"
    )

    for _, event in calendar.iterrows():
        mask = (
            (result.index >= event["start_date"])
            & (result.index <= event["end_date"])
        )

        if event["event_type"] == "holiday_closure":
            result.loc[mask, "is_holiday"] = True
        else:
            result.loc[mask, "event_type"] = event["event_type"]
            result.loc[mask, "flag"] = event["flag"]
            result.loc[mask, "is_event"] = True

    return result


def matched_controls(flags, max_weeks=4):
    """Find nearby non-event dates with matching weekdays.

    Parameters
    ----------
    flags : pandas.DataFrame
        Date-indexed output from flag_event_days.
    max_weeks : int
        Maximum number of weeks before or after an event.

    Returns
    -------
    pandas.DataFrame
        Matched pairs containing event_date, event_type,
        control_date, and offset_weeks.

    Raises
    ------
    ValueError
        If required columns are missing or max_weeks
        is not a positive integer.
    """
    required = {"event_type", "is_event", "is_holiday"}

    if not required.issubset(flags.columns):
        raise ValueError("Missing required flag columns.")

    if not isinstance(max_weeks, (int, np.integer)) or max_weeks < 1:
        raise ValueError("max_weeks must be a positive integer.")

    df = flags.copy()
    df.index = pd.to_datetime(df.index)

    if not df.index.is_unique:
        raise ValueError("Date index must be unique.")

    event_days = df[df["is_event"] & ~df["is_holiday"]]

    valid_controls = set(
        df.index[~df["is_event"] & ~df["is_holiday"]]
    )

    records = []

    for event_date, event in event_days.iterrows():
        for offset in range(-max_weeks, max_weeks + 1):

            if offset == 0:
                continue

            control_date = event_date + pd.Timedelta(
                weeks=offset
            )

            if control_date in valid_controls:
                records.append({
                    "event_date": event_date,
                    "event_type": event["event_type"],
                    "control_date": control_date,
                    "offset_weeks": offset,
                })

    return pd.DataFrame(
        records,
        columns=[
            "event_date",
            "event_type",
            "control_date",
            "offset_weeks",
        ],
    )


def permutation_test(group_a, group_b, n_iter=10000, seed=159):
    """Perform a two-sided permutation test of mean differences.

    The null distribution is generated by randomly assigning
    pooled observations to groups of the original sizes.

    Parameters
    ----------
    group_a : array-like
        Numeric observations in the first group.
    group_b : array-like
        Numeric observations in the second group.
    n_iter : int
        Number of random permutations.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        observed : float
            Difference between the original group means.
        p_value : float
            Two-sided permutation p-value.
        null : numpy.ndarray
            Permutation null distribution.

    Raises
    ------
    ValueError
        If either group is empty, contains nonfinite values,
        is not one-dimensional, or n_iter is invalid.
    """
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Groups must be one-dimensional.")

    if a.size == 0 or b.size == 0:
        raise ValueError("Both groups must be nonempty.")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Groups must contain finite values.")

    if not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
        raise ValueError("n_iter must be a positive integer.")

    rng = np.random.default_rng(seed)

    observed = float(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_a = len(a)

    null = np.empty(n_iter)

    for i in range(n_iter):
        shuffled = rng.permutation(pooled)

        null[i] = (
            shuffled[:n_a].mean()
            - shuffled[n_a:].mean()
        )

    p_value = (
        np.sum(np.abs(null) >= np.abs(observed)) + 1
    ) / (n_iter + 1)

    return {
        "observed": observed,
        "p_value": float(p_value),
        "null": null,
    }
