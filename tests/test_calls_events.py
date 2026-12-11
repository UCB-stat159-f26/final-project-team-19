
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
