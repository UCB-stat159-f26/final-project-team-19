
"""Tests for Calls for Service and campus event functions.

Owner: Darren
"""

import pandas as pd
import pytest

from src.calls_events import clean_cfs


def to_epoch_ms(value):
    """Convert a UTC datetime string to epoch milliseconds."""
    return pd.Timestamp(value, tz="UTC").value // 10**6


@pytest.fixture
def raw_calls():
    """Create a small synthetic Calls for Service dataset."""
    return pd.DataFrame({
        "Incident_Number": ["A", "A", "B", "C", "D", "E", "F"],
        "CreateDatetime": [
            to_epoch_ms("2024-07-01 08:00"),
            to_epoch_ms("2024-07-01 08:30"),
            to_epoch_ms("2024-07-01 09:00"),
            to_epoch_ms("2024-07-01 10:00"),
            to_epoch_ms("2024-07-01 11:00"),
            None,
            to_epoch_ms("2020-12-01 12:00"),
        ],
        "Call_Type": [
            "Disturbance",
            "Disturbance",
            "Traffic",
            "Alarm",
            "Wireless 911",
            "Alarm",
            "Traffic",
        ],
        "Source": [
            " Telephone ",
            "Telephone",
            "Officer Initiated",
            None,
            "911 Call",
            "Telephone",
            "Telephone",
        ],
        "Priority": [
            "Level 2",
            "Level 2",
            "Level 3",
            "Level ",
            "Level 1",
            "Level 2",
            "Level 3",
        ],
    })


def test_clean_cfs_columns(raw_calls):
    """Verify the required output schema."""
    result = clean_cfs(raw_calls)

    expected = [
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

    assert result.columns.tolist() == expected


def test_clean_cfs_filtering(raw_calls):
    """Remove duplicates, missing times and out-of-window rows."""
    result = clean_cfs(raw_calls)

    assert len(result) == 4
    assert result["incident_number"].is_unique
    assert result["timestamp"].notna().all()
    assert result["incident_number"].tolist() == [
        "A", "B", "C", "D"
    ]


def test_clean_cfs_public_initiated(raw_calls):
    """Verify public-initiated call classification."""
    result = clean_cfs(raw_calls)

    assert result["public_initiated"].tolist() == [
        True, False, False, True
    ]

    assert result.loc[0, "source"] == "Telephone"


def test_clean_cfs_priority(raw_calls):
    """Treat a blank priority level as missing."""
    result = clean_cfs(raw_calls)

    assert pd.isna(result.loc[2, "priority"])
    assert result.loc[0, "priority"] == "Level 2"


def test_clean_cfs_timezone(raw_calls):
    """Verify conversion to Berkeley daylight saving time."""
    result = clean_cfs(raw_calls)

    # 08:00 UTC is 01:00 PDT in July.
    assert result.loc[0, "timestamp"] == pd.Timestamp(
        "2024-07-01 01:00:00"
    )
    assert result.loc[0, "hour"] == 1
    assert result.loc[0, "dow"] == 0
    assert str(result.loc[0, "date"]) == "2024-07-01"


def test_clean_cfs_missing_columns(raw_calls):
    """Reject input with missing required columns."""
    invalid = raw_calls.drop(columns=["Source"])

    with pytest.raises(ValueError, match="Missing required"):
        clean_cfs(invalid)


def test_clean_cfs_invalid_window(raw_calls):
    """Reject a study window with reversed dates."""
    with pytest.raises(ValueError, match="Invalid study window"):
        clean_cfs(
            raw_calls,
            start="2025-01-01",
            end="2024-01-01",
        )


def test_clean_cfs_does_not_modify_input(raw_calls):
    """Ensure that cleaning does not modify the original data."""
    original = raw_calls.copy(deep=True)

    clean_cfs(raw_calls)

    pd.testing.assert_frame_equal(raw_calls, original)


def test_clean_cfs_officer_sources(raw_calls):
    """Exclude all specified officer-originated categories."""
    raw = raw_calls.iloc[[0, 2, 3]].copy()

    raw["Source"] = [
        "Officer Initiated",
        "On View",
        "Traffic Stop",
    ]

    result = clean_cfs(raw)

    assert not result["public_initiated"].any()



import numpy as np

from src.calls_events import (
    flag_event_days,
    matched_controls,
    permutation_test,
)


@pytest.fixture
def campus_calendar():
    """Create a synthetic campus event calendar."""
    return pd.DataFrame({
        "event_type": [
            "welcome_period",
            "home_football_game",
            "holiday_closure",
        ],
        "start_date": [
            "2024-08-19",
            "2024-08-24",
            "2024-09-02",
        ],
        "end_date": [
            "2024-08-25",
            "2024-08-24",
            "2024-09-02",
        ],
        "flag": [
            None,
            "big_game",
            None,
        ],
    })


def test_flag_event_days(campus_calendar):
    """Verify inclusive event dates and normal days."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    result = flag_event_days(dates, campus_calendar)

    assert result.loc["2024-08-19", "is_event"]
    assert result.loc["2024-08-25", "is_event"]
    assert not result.loc["2024-08-26", "is_event"]

    assert result.loc["2024-08-20", "event_type"] == (
        "welcome_period"
    )


def test_flag_event_overlap(campus_calendar):
    """Football games take priority over other events."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    result = flag_event_days(dates, campus_calendar)

    assert result.loc["2024-08-24", "event_type"] == (
        "home_football_game"
    )

    assert result.loc["2024-08-24", "flag"] == "big_game"


def test_flag_event_holiday(campus_calendar):
    """Holiday closures are flagged separately."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    result = flag_event_days(dates, campus_calendar)

    assert result.loc["2024-09-02", "is_holiday"]
    assert not result.loc["2024-09-02", "is_event"]


def test_flag_event_invalid_columns(campus_calendar):
    """Reject an incomplete campus calendar."""
    invalid = campus_calendar.drop(columns=["start_date"])

    with pytest.raises(ValueError):
        flag_event_days(["2024-08-19"], invalid)


def test_matched_controls_weekdays(campus_calendar):
    """Matched dates must share the event day's weekday."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    flags = flag_event_days(dates, campus_calendar)

    pairs = matched_controls(flags)

    assert len(pairs) > 0

    assert (
        pairs["event_date"].dt.day_of_week
        == pairs["control_date"].dt.day_of_week
    ).all()

    assert pairs["offset_weeks"].abs().between(1, 4).all()


def test_matched_controls_exclusions(campus_calendar):
    """Control days must not contain events or holidays."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    flags = flag_event_days(dates, campus_calendar)

    pairs = matched_controls(flags)
    controls = flags.loc[pairs["control_date"]]

    assert not controls["is_event"].any()
    assert not controls["is_holiday"].any()


def test_matched_controls_known_dates():
    """Verify matching against a simple known calendar."""
    events = pd.DataFrame({
        "event_type": ["home_football_game"],
        "start_date": ["2024-09-14"],
        "end_date": ["2024-09-14"],
        "flag": [None],
    })

    dates = pd.date_range("2024-09-01", "2024-09-30")
    flags = flag_event_days(dates, events)

    pairs = matched_controls(flags, max_weeks=1)

    expected = {
        pd.Timestamp("2024-09-07"),
        pd.Timestamp("2024-09-21"),
    }

    assert set(pairs["control_date"]) == expected


def test_matched_controls_invalid_window(campus_calendar):
    """Reject a nonpositive matching window."""
    dates = pd.date_range("2024-08-01", "2024-09-30")
    flags = flag_event_days(dates, campus_calendar)

    with pytest.raises(ValueError):
        matched_controls(flags, max_weeks=0)


def test_permutation_identical_groups():
    """Identical groups have zero observed difference."""
    result = permutation_test(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        n_iter=1000,
    )

    assert result["observed"] == 0
    assert result["p_value"] == 1.0


def test_permutation_shifted_groups():
    """Clearly separated groups produce a small p-value."""
    result = permutation_test(
        np.arange(20) + 100,
        np.arange(20),
        n_iter=2000,
    )

    assert result["observed"] == 100
    assert result["p_value"] < 0.01


def test_permutation_reproducibility():
    """Identical random seeds produce identical results."""
    first = permutation_test(
        [1, 2, 3], [4, 5, 6], n_iter=500, seed=159
    )

    second = permutation_test(
        [1, 2, 3], [4, 5, 6], n_iter=500, seed=159
    )

    assert first["p_value"] == second["p_value"]

    np.testing.assert_array_equal(
        first["null"], second["null"]
    )


def test_permutation_invalid_input():
    """Reject empty groups and nonfinite observations."""
    with pytest.raises(ValueError):
        permutation_test([], [1, 2, 3])

    with pytest.raises(ValueError):
        permutation_test([1, np.nan], [2, 3])
