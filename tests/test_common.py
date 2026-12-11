"""Tests for src/common.py (owner: Philip). Run with `make test`."""

import numpy as np
import pandas as pd
import pytest

from src.common import (
    CONTRACT_COLUMNS,
    add_time_columns,
    aggregate_counts,
    bootstrap_js_ci,
    clean_crime,
    epoch_ms_to_local,
    hour_of_week_profile,
    js_divergence,
    restrict_window,
)


@pytest.fixture
def raw_crime():
    """Four real rows from the Hub's Crime Cases layer (pulled 2026-12-10), plus
    a duplicate case number and a missing timestamp to exercise the cleaning."""
    return pd.DataFrame(
        {
            "Case_Number": [
                "2026-00054436",
                "2026-00051906",
                "2026-00048410",
                "2026-00047553",
                "2026-00047553",  # same case, second statute
                "2026-99999999",  # missing time
            ],
            "Occurred_Datetime": [
                1796719140000,
                1794937620000,
                1793314200000,
                1792864800000,
                1792864800000,
                np.nan,
            ],
            "Incident_Type": [
                "Assault/Battery Misdemeanor",
                "Disturbance",
                "Assault/Battery Felony",
                "Assault/Battery Felony",
                "Fraud/Forgery",
                "Vandalism",
            ],
            "Statute_Type": ["Penal Code"] * 6,
            "Block_Address": ["1900 SHATTUCK AVE"] * 6,
        }
    )


def test_epoch_ms_to_local_handles_dst_and_missing():
    out = epoch_ms_to_local([1796719140000, 1793314200000, np.nan])
    assert out.iloc[0] == pd.Timestamp("2026-12-08 00:39")  # PST, UTC-8
    assert out.iloc[1] == pd.Timestamp("2026-10-29 15:50")  # PDT, UTC-7
    assert pd.isna(out.iloc[2])


def test_add_time_columns_contract():
    df = pd.DataFrame({"t": pd.to_datetime(["2024-01-01 13:05", "2024-01-07 00:00"])})
    out = add_time_columns(df, "t")
    assert list(out.columns[-5:]) == CONTRACT_COLUMNS
    assert out["date"].tolist() == ["2024-01-01", "2024-01-07"]
    assert out["hour"].tolist() == [13, 0]
    assert out["dow"].tolist() == [0, 6]  # Monday, Sunday
    assert out["beat"].isna().all()
    assert "timestamp" not in df.columns  # input not modified


def test_restrict_window_is_inclusive():
    df = pd.DataFrame({"date": ["2020-12-31", "2021-01-01", "2026-05-26", "2026-05-27"]})
    out = restrict_window(df, "2021-01-01", "2026-05-26")
    assert out["date"].tolist() == ["2021-01-01", "2026-05-26"]


def test_clean_crime(raw_crime):
    out = clean_crime(raw_crime, start="2026-01-01", end="2026-12-31")
    assert list(out.columns[:5]) == CONTRACT_COLUMNS
    assert len(out) == 4  # duplicate case and missing time dropped
    assert out["case_number"].is_unique
    assert out["timestamp"].is_monotonic_increasing
    first = out.iloc[0]
    assert first["case_number"] == "2026-00047553"
    assert first["incident_type"] == "Assault/Battery Felony"  # first listed row kept
    assert (first["date"], first["hour"], first["dow"]) == ("2026-10-24", 11, 5)
    assert bool(first["on_the_hour"]) is True
    assert out["on_the_hour"].sum() == 1


def test_clean_crime_default_window_drops_late_rows(raw_crime):
    # All fixture rows are after 2026-05-26, the end of the study window.
    assert len(clean_crime(raw_crime)) == 0


def test_aggregate_counts_fills_zero_days():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 23:00", "2024-01-03 12:00"])})
    out = aggregate_counts(df, freq="D")
    assert out["count"].tolist() == [2, 0, 1]
    assert out["timestamp"].iloc[1] == pd.Timestamp("2024-01-02")


def test_aggregate_counts_explicit_range_and_groups():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-02 10:00", "2024-01-02 11:00", "2024-01-03 09:00"]),
            "kind": ["a", "b", "a"],
        }
    )
    out = aggregate_counts(df, by="kind", start="2024-01-01", end="2024-01-03")
    assert len(out) == 6  # 3 days x 2 groups
    assert out["count"].sum() == 3
    day1 = out[out["timestamp"] == pd.Timestamp("2024-01-01")]
    assert day1["count"].tolist() == [0, 0]


def test_aggregate_counts_weekly():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2024-01-01", "2024-01-07", "2024-01-08"])})
    out = aggregate_counts(df, freq="W")
    assert out["timestamp"].tolist() == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-08")]
    assert out["count"].tolist() == [2, 1]


def test_hour_of_week_profile_shape_and_normalization():
    df = pd.DataFrame({"dow": [0, 0, 6], "hour": [5, 5, 23]})
    counts = hour_of_week_profile(df, normalize=False)
    assert counts.shape == (7, 24)
    assert counts.loc[0, 5] == 2 and counts.loc[6, 23] == 1
    shares = hour_of_week_profile(df)
    assert shares.to_numpy().sum() == pytest.approx(1.0)
    assert shares.loc[0, 5] == pytest.approx(2 / 3)


def test_js_divergence_known_values():
    assert js_divergence([1, 2, 3], [2, 4, 6]) == pytest.approx(0.0)
    assert js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)
    # symmetric
    a, b = [0.7, 0.2, 0.1], [0.1, 0.3, 0.6]
    assert js_divergence(a, b) == pytest.approx(js_divergence(b, a))
    assert 0 < js_divergence(a, b) < 1


@pytest.mark.parametrize(
    "p,q",
    [([1, 2], [1, 2, 3]), ([-1, 2], [1, 2]), ([0, 0], [1, 2])],
)
def test_js_divergence_rejects_bad_input(p, q):
    with pytest.raises(ValueError):
        js_divergence(p, q)


def _synthetic_events(n, seed, hour_probs):
    rng = np.random.default_rng(seed)
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 140, n), unit="D")
    hours = rng.choice(24, size=n, p=hour_probs)
    ts = days + pd.to_timedelta(hours, unit="h")
    return add_time_columns(pd.DataFrame({"t": ts}), "t")


def test_bootstrap_js_ci_reproducible_and_covers_estimate():
    flat = np.full(24, 1 / 24)
    peaked = np.r_[np.full(12, 0.5 / 12), np.full(12, 0.5 / 12)]
    peaked[20] += 0.2  # 20:00 spike
    peaked /= peaked.sum()
    a = _synthetic_events(20000, 1, flat)
    b = _synthetic_events(20000, 2, peaked)
    r1 = bootstrap_js_ci(a, b, n_boot=200, seed=7)
    r2 = bootstrap_js_ci(a, b, n_boot=200, seed=7)
    assert np.array_equal(r1["boot"], r2["boot"])
    assert len(r1["boot"]) == 200
    assert 0 <= r1["lower"] <= r1["upper"]
    assert r1["bias"] == pytest.approx(r1["boot"].mean() - r1["estimate"])
    # A real difference (peaked vs flat) is detected: interval excludes 0
    assert r1["lower"] > 0
    assert r1["lower"] <= r1["estimate"] <= r1["upper"]


def test_bootstrap_js_ci_identical_profiles_near_zero():
    flat = np.full(24, 1 / 24)
    a = _synthetic_events(5000, 3, flat)
    b = _synthetic_events(5000, 4, flat)
    r = bootstrap_js_ci(a, b, n_boot=200, seed=7)
    # Same generating process: the bias-corrected interval reaches down to ~0
    assert r["lower"] < 0.005
    assert r["bias"] > 0
