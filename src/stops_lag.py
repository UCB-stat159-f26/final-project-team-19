"""Stop Data and lagged calls analysis (owner: Tiffany)."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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
    import statsmodels.formula.api as smf


def lagged_crosscorr(x, y, max_lag=14):
    """Calculate Pearson correlations between two series at different lags.

    Positive lag k compares x at time t with y at time t+k.

    Parameters
    ----------
    x, y : array-like
        Equal-length, one-dimensional time series.
    max_lag : int, default 14
        Maximum absolute lag.

    Returns
    -------
    pandas.DataFrame
        Columns lag, corr and n. The approximate white-noise
        reference band is +/- 1.96 / sqrt(n).

    Raises
    ------
    ValueError
        If dimensions, lengths or maximum lag are invalid.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("Inputs must be one-dimensional")

    if len(x) != len(y):
        raise ValueError("Inputs must have equal lengths")

    if (
        not isinstance(max_lag, (int, np.integer))
        or max_lag < 0
        or max_lag >= len(x)
    ):
        raise ValueError("Invalid maximum lag")

    rows = []

    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            a, b = x[:-lag], y[lag:]
        elif lag < 0:
            a, b = x[-lag:], y[:lag]
        else:
            a, b = x, y

        valid = np.isfinite(a) & np.isfinite(b)
        a, b = a[valid], b[valid]

        n = len(a)

        if n < 2 or np.std(a) == 0 or np.std(b) == 0:
            corr = np.nan
        else:
            corr = np.corrcoef(a, b)[0, 1]

        rows.append({"lag": lag, "corr": corr, "n": n})

    return pd.DataFrame(rows)


def remove_calendar_effects(daily, col):
    """Remove weekday, month and year effects from daily counts.

    Fits OLS to log1p(count) using categorical calendar controls.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily observations with dow, month, year and count columns.
    col : str
        Name of the count column.

    Returns
    -------
    pandas.Series
        OLS residuals in the original observation order.

    Raises
    ------
    ValueError
        If required columns are missing or counts are invalid.
    """
    df = daily.copy()

    required = {col, "dow", "month", "year"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    values = pd.to_numeric(df[col]).to_numpy(
        dtype=float, na_value=np.nan
    )

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Counts must be finite and non-negative")

    if df[["dow", "month", "year"]].isna().any().any():
        raise ValueError("Calendar controls cannot be missing")

    df["_log_count"] = np.log1p(values)

    model = smf.ols(
        "_log_count ~ C(dow) + C(month) + C(year)",
        data=df
    ).fit()

    return model.resid


def fit_lagged_nb(
    daily,
    y="stops",
    x="calls",
    lags=range(0, 8),
    controls="C(dow) + C(month) + C(year)"
):
    """Fit an NB2 regression using lagged daily predictor counts.

    Predictors are scaled per 100 events. The dispersion
    parameter is estimated, and HAC standard errors account
    for potential serial dependence.

    Parameters
    ----------
    daily : pandas.DataFrame
        Chronologically ordered daily counts and calendar controls.
    y : str
        Outcome count column.
    x : str
        Predictor count column.
    lags : iterable of int
        Non-negative predictor lags in days.
    controls : str
        Additional regression terms in Patsy formula syntax.

    Returns
    -------
    result : statsmodels NegativeBinomialResultsWrapper
        Fitted negative binomial regression.
    tidy : pandas.DataFrame
        Columns term, irr, ci_lower, ci_upper and p_value.
        Lag estimates are incidence rate ratios per 100 events.
        The alpha row contains the untransformed dispersion
        estimate rather than an incidence rate ratio.

    Raises
    ------
    ValueError
        If required columns, counts, dates or lags are invalid.
    RuntimeError
        If the negative binomial model fails to converge.
    """
    df = daily.copy()
    lags = list(lags)

    missing = {y, x} - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if y == x:
        raise ValueError("Outcome and predictor must be different")

    if (
        not lags
        or any(
            not isinstance(k, (int, np.integer)) or k < 0
            for k in lags
        )
        or len(set(lags)) != len(lags)
        or max(lags) >= len(df)
    ):
        raise ValueError("Invalid lags")

    if "date" in df.columns:
        dates = pd.to_datetime(df["date"])

        if (
            dates.isna().any()
            or not dates.diff().iloc[1:].eq(
                pd.Timedelta(days=1)
            ).all()
        ):
            raise ValueError("Dates must be consecutive and ordered")

    for col in [y, x]:
        values = pd.to_numeric(df[col]).to_numpy(
            dtype=float, na_value=np.nan
        )

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Counts must be finite and non-negative")

        df[col] = values

    if not np.equal(df[y], np.floor(df[y])).all():
        raise ValueError("Outcome must contain integer counts")

    lag_terms = []

    for lag in sorted(lags):
        term = f"{x}_lag{lag}"
        df[term] = df[x].shift(lag) / 100
        lag_terms.append(term)

    df = df.dropna(subset=lag_terms).copy()

    if df[y].nunique() < 2:
        raise ValueError("Outcome must vary after lagging")

    formula = f"{y} ~ " + " + ".join(lag_terms)

    if controls:
        formula += " + " + controls

    result = smf.negativebinomial(
        formula,
        data=df,
        loglike_method="nb2"
    ).fit(
        disp=False,
        maxiter=300,
        cov_type="HAC",
        cov_kwds={"maxlags": 7}
    )

    if not result.mle_retvals.get("converged", False):
        raise RuntimeError("Negative binomial model did not converge")

    ci = result.conf_int()
    rows = []

    for term in lag_terms:
        rows.append({
            "term": term,
            "irr": np.exp(result.params[term]),
            "ci_lower": np.exp(ci.loc[term].iloc[0]),
            "ci_upper": np.exp(ci.loc[term].iloc[1]),
            "p_value": result.pvalues[term]
        })

    rows.append({
        "term": "alpha",
        "irr": result.params["alpha"],
        "ci_lower": ci.loc["alpha"].iloc[0],
        "ci_upper": ci.loc["alpha"].iloc[1],
        "p_value": result.pvalues["alpha"]
    })

    return result, pd.DataFrame(rows)