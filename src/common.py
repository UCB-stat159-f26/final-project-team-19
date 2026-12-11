"""Shared helpers and the Crime Cases lane (owner: Philip).

Every dataset loader writes ``data/processed/{stops,calls,crime}.csv`` following
the data contract:

* ``timestamp``: Berkeley local time (America/Los_Angeles), timezone-naive
* ``date``: local calendar date (``YYYY-MM-DD``)
* ``hour``: 0-23
* ``dow``: day of week, 0 = Monday ... 6 = Sunday
* ``beat``: nullable; none of the three Hub datasets has a police beat field
* plus dataset-specific columns

Use :func:`add_time_columns` and :func:`restrict_window` in every loader so all
three files share the same columns and the same overlapping date window.
"""

import numpy as np
import pandas as pd

TZ = "America/Los_Angeles"

# Overlap of Calls for Service (starts 2021-01-01) and Stop Data (the 2024-current
# file ends 2026-05-26 as of 2026-12-10). Crime Cases covers both ends.
WINDOW_START = "2021-01-01"
WINDOW_END = "2026-05-26"  # inclusive

CONTRACT_COLUMNS = ["timestamp", "date", "hour", "dow", "beat"]


def add_time_columns(df, ts_col):
    """Add the data-contract time columns to a copy of ``df``.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    ts_col : str
        Name of a column holding local, timezone-naive datetimes
        (``datetime64[ns]``). Convert UTC sources first, e.g. with
        :func:`epoch_ms_to_local`.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with ``timestamp``, ``date`` (str ``YYYY-MM-DD``),
        ``hour`` (int 0-23), ``dow`` (int, 0=Monday) and ``beat`` (all missing
        unless the column already exists).
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["timestamp"] = ts
    out["date"] = ts.dt.strftime("%Y-%m-%d")
    out["hour"] = ts.dt.hour.astype(int)
    out["dow"] = ts.dt.day_of_week.astype(int)
    if "beat" not in out.columns:
        out["beat"] = pd.NA
    return out


def epoch_ms_to_local(values, tz=TZ):
    """Convert epoch milliseconds (UTC), as returned by ArcGIS, to local naive datetimes.

    Parameters
    ----------
    values : array-like of int or float
        Milliseconds since 1970-01-01 UTC. Missing values become ``NaT``.
    tz : str, default "America/Los_Angeles"
        Target time zone.

    Returns
    -------
    pandas.Series of datetime64[ns]
        Wall-clock local time with the time zone dropped.
    """
    s = pd.to_datetime(pd.Series(values, dtype="float64"), unit="ms", utc=True)
    return s.dt.tz_convert(tz).dt.tz_localize(None)


def restrict_window(df, start=WINDOW_START, end=WINDOW_END, date_col="date"):
    """Keep rows whose date falls in the inclusive window ``[start, end]``.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain ``date_col`` as ``YYYY-MM-DD`` strings or datetimes.
    start, end : str
        Inclusive bounds, ``YYYY-MM-DD``.
    date_col : str, default "date"

    Returns
    -------
    pandas.DataFrame
        Filtered copy with the index reset.
    """
    d = pd.to_datetime(df[date_col])
    keep = (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
    return df.loc[keep].reset_index(drop=True)


def clean_crime(raw, start=WINDOW_START, end=WINDOW_END):
    """Clean the raw Crime Cases table into the data contract.

    Steps, each documented because it changes counts:

    1. Convert ``Occurred_Datetime`` (epoch ms, UTC) to Berkeley local time.
    2. Drop rows with a missing occurrence time (1 row in the Dec 2026 pull).
    3. Keep one row per ``Case_Number`` (the earliest-listed one): a case with
       several statutes appears several times, and we count incidents, not
       charges.
    4. Restrict to the overlapping study window.
    5. Flag ``on_the_hour`` (minute == 0): a sign that the time was rounded or
       estimated, which matters for hour-of-day analyses.

    Parameters
    ----------
    raw : pandas.DataFrame
        Raw table as written by ``src.fetch_data`` (columns ``Case_Number``,
        ``Occurred_Datetime``, ``Incident_Type``, ``Statute_Type``,
        ``Block_Address`` among others).
    start, end : str
        Inclusive window bounds, ``YYYY-MM-DD``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``timestamp``, ``date``, ``hour``, ``dow``, ``beat``,
        ``case_number``, ``incident_type``, ``statute_type``,
        ``block_address``, ``on_the_hour``. Sorted by ``timestamp``.
    """
    df = raw.copy()
    df["occurred_local"] = epoch_ms_to_local(df["Occurred_Datetime"])
    df = df.dropna(subset=["occurred_local"])
    df = df.drop_duplicates(subset="Case_Number", keep="first")
    df = add_time_columns(df, "occurred_local")
    df = restrict_window(df, start, end)
    df = df.rename(
        columns={
            "Case_Number": "case_number",
            "Incident_Type": "incident_type",
            "Statute_Type": "statute_type",
            "Block_Address": "block_address",
        }
    )
    df["on_the_hour"] = df["timestamp"].dt.minute.eq(0)
    cols = CONTRACT_COLUMNS + [
        "case_number",
        "incident_type",
        "statute_type",
        "block_address",
        "on_the_hour",
    ]
    return df[cols].sort_values("timestamp").reset_index(drop=True)


def aggregate_counts(df, time_col="timestamp", freq="D", by=None, start=None, end=None):
    """Count events per time bin, filling empty bins with zero.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per event.
    time_col : str, default "timestamp"
        Datetime column to bin on.
    freq : str, default "D"
        pandas offset alias, e.g. "D" (day), "h" (hour), "W" (Monday-Sunday week,
        labelled by its Monday).
    by : str or None
        Optional grouping column; output then has one row per (bin, group).
    start, end : str or None
        Optional range for the bins, so series from different datasets line
        up even if one has no events on the first or last day. Defaults to
        the data's own min and max.

    Returns
    -------
    pandas.DataFrame
        Columns ``[time_col, "count"]`` or ``[time_col, by, "count"]``,
        ``count`` is int64, every bin in the range present.
    """
    ts = pd.to_datetime(df[time_col])
    lo = pd.Timestamp(start) if start is not None else ts.min()
    hi = pd.Timestamp(end) if end is not None else ts.max()
    bins = pd.period_range(lo, hi, freq=freq).start_time
    binned = ts.dt.to_period(freq).dt.start_time

    if by is None:
        counts = binned.value_counts().reindex(bins, fill_value=0).sort_index()
        return pd.DataFrame({time_col: counts.index, "count": counts.to_numpy(dtype="int64")})

    groups = pd.Index(df[by].dropna().unique()).sort_values()
    tab = (
        pd.DataFrame({time_col: binned, by: df[by].to_numpy()})
        .groupby([time_col, by])
        .size()
    )
    full = pd.MultiIndex.from_product([bins, groups], names=[time_col, by])
    tab = tab.reindex(full, fill_value=0)
    out = tab.rename("count").reset_index()
    out["count"] = out["count"].astype("int64")
    return out


def hour_of_week_profile(df, normalize=True):
    """Build a 7 x 24 table of events by weekday and hour.

    Parameters
    ----------
    df : pandas.DataFrame
        Must have integer ``dow`` (0=Monday) and ``hour`` (0-23) columns.
    normalize : bool, default True
        If True, divide by the total so the 168 cells sum to 1.

    Returns
    -------
    pandas.DataFrame
        Index ``dow`` 0..6, columns ``hour`` 0..23; counts (int) or shares
        (float). Cells with no events are 0.
    """
    tab = pd.crosstab(df["dow"], df["hour"]).reindex(
        index=range(7), columns=range(24), fill_value=0
    )
    tab.index.name, tab.columns.name = "dow", "hour"
    if normalize:
        total = tab.to_numpy().sum()
        tab = tab / total if total > 0 else tab.astype(float)
    return tab


def js_divergence(p, q):
    """Jensen-Shannon divergence (base 2) between two discrete distributions.

    Parameters
    ----------
    p, q : array-like of non-negative numbers, same shape
        Counts or probabilities; each is rescaled to sum to 1. A 7 x 24
        hour-of-week table works directly.

    Returns
    -------
    float
        Value in [0, 1]: 0 means identical profiles, 1 means no overlap.

    Raises
    ------
    ValueError
        If shapes differ, any value is negative, or either input sums to 0.
    """
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    if p.shape != q.shape:
        raise ValueError("p and q must have the same number of cells")
    if (p < 0).any() or (q < 0).any():
        raise ValueError("p and q must be non-negative")
    if p.sum() == 0 or q.sum() == 0:
        raise ValueError("p and q must each have positive mass")
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def bootstrap_js_ci(df_a, df_b, n_boot=1000, seed=159, level=0.95):
    """Block-bootstrap confidence interval for the JS divergence of two hour-of-week profiles.

    Calendar weeks are resampled with replacement, and the *same* weeks are
    used for both datasets in each replicate. This keeps within-week
    dependence (daily counts are autocorrelated) and the co-movement of the
    two series.

    The plug-in JSD is biased upward (sampling noise looks like divergence),
    and resampling adds that bias a second time, so a plain percentile
    interval can sit entirely above the estimate. We therefore return the
    *basic* (reverse-percentile) interval ``[2*est - q_hi, 2*est - q_lo]``,
    which subtracts the bootstrap's estimate of the bias, clipped at 0, plus
    the bias itself. When ``bias`` is comparable to ``estimate`` the two
    profiles are not distinguishable from noise.

    Parameters
    ----------
    df_a, df_b : pandas.DataFrame
        Event tables with ``timestamp``, ``dow`` and ``hour`` columns.
    n_boot : int, default 1000
        Number of bootstrap replicates.
    seed : int, default 159
        Seed for ``numpy.random.default_rng``, for reproducibility.
    level : float, default 0.95
        Confidence level of the percentile interval.

    Returns
    -------
    dict
        ``estimate`` (float, plug-in JSD on the full data), ``lower`` and
        ``upper`` (floats, basic bootstrap interval clipped at 0), ``bias``
        (float, ``boot.mean() - estimate``), ``boot`` (numpy.ndarray of the
        replicate values).
    """

    def _week_cells(df):
        week = pd.to_datetime(df["timestamp"]).dt.to_period("W-SUN").dt.start_time
        cell = df["dow"].astype(int) * 24 + df["hour"].astype(int)
        return pd.crosstab(week, cell).reindex(columns=range(168), fill_value=0)

    wa, wb = _week_cells(df_a), _week_cells(df_b)
    weeks = wa.index.union(wb.index)
    wa = wa.reindex(weeks, fill_value=0).to_numpy()
    wb = wb.reindex(weeks, fill_value=0).to_numpy()

    estimate = js_divergence(wa.sum(axis=0), wb.sum(axis=0))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(weeks), size=len(weeks))
        boot[i] = js_divergence(wa[idx].sum(axis=0), wb[idx].sum(axis=0))
    alpha = (1 - level) / 2
    q_lo, q_hi = np.quantile(boot, [alpha, 1 - alpha])
    lower = max(0.0, 2 * estimate - q_hi)
    upper = max(0.0, 2 * estimate - q_lo)
    return {
        "estimate": estimate,
        "lower": float(lower),
        "upper": float(upper),
        "bias": float(boot.mean() - estimate),
        "boot": boot,
    }
