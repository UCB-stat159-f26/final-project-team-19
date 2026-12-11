"""Tests for the Stop Data and lagged calls analysis."""
import numpy as np
import pandas as pd
import pytest

from src.stops_lag import (
    clean_stops,
    lagged_crosscorr,
    remove_calendar_effects,
    fit_lagged_nb
)
@pytest.fixture
def raw_stops():
    old = pd.DataFrame({
        "LEA_RecordID": ["A1", "A1", "A2", "A3"],
        "PersonNum": [1, 2, 1, 1],
        "DateTimeOfStop": [
            "12/31/2023 10:30",
            "12/31/2023 10:30",
            "01/01/2024 12:00",
            "bad timestamp"
        ],
        "RespToServiceCall": ["Yes", "Yes", "No", "No"],
        "TypeOfStop": [
            "Vehicle", "Vehicle",
            "Pedestrian", "Bicycle"
        ]
    })

    new = pd.DataFrame({
        "LEA_Record_ID": ["B1", "B2", "B3", "B4"],
        "PersonNum": [1, 1, 1, 1],
        "StopDate": [
            "01/01/2024",
            "01/02/2024",
            "01/03/2024",
            "12/31/2023"
        ],
        "StopTime": ["01:20", "14:30", "15:00", "12:00"],
        "CallForService": ["Y", "N", "Unknown", "N"],
        "TypeOfStopDesc": [
            "Vehicular Stop",
            "Pedestrian Stop",
            "Bicycle Stop",
            "Vehicular Stop"
        ]
    })

    return old, new


def test_clean_stops_correctness(raw_stops):
    old, new = raw_stops
    result = clean_stops(old, new)

    assert len(result) == 4
    assert result["stop_id"].is_unique
    assert result["stop_id"].tolist() == ["A1", "B1", "B2", "B3"]

    first = result.iloc[0]

    assert first["n_persons"] == 2
    assert first["hour"] == 10
    assert first["dow"] == 6
    assert first["stop_type"] == "vehicle"
    assert bool(first["resp_to_call"]) is True

    assert result["stop_type"].tolist() == [
        "vehicle", "vehicle", "pedestrian", "bicycle"
    ]

    assert bool(result.iloc[2]["resp_to_call"]) is False
    assert pd.isna(result.iloc[3]["resp_to_call"])


def test_clean_stops_contract(raw_stops):
    old, new = raw_stops
    result = clean_stops(old, new)

    assert result.columns.tolist() == [
        "timestamp", "date", "hour", "dow", "beat",
        "stop_id", "resp_to_call", "stop_type",
        "n_persons", "source_file"
    ]

    assert result["beat"].isna().all()
    assert result["timestamp"].is_monotonic_increasing


def test_clean_stops_window(raw_stops):
    old, new = raw_stops

    result = clean_stops(
        old, new,
        start="2024-01-01",
        end="2024-01-01"
    )

    assert len(result) == 1
    assert result.iloc[0]["stop_id"] == "B1"


def test_clean_stops_missing_column(raw_stops):
    old, new = raw_stops
    old = old.drop(columns=["DateTimeOfStop"])

    with pytest.raises(ValueError, match="Missing required columns"):
        clean_stops(old, new)


def test_clean_stops_does_not_modify_inputs(raw_stops):
    old, new = raw_stops

    old_copy = old.copy(deep=True)
    new_copy = new.copy(deep=True)

    clean_stops(old, new)

    pd.testing.assert_frame_equal(old, old_copy)
    pd.testing.assert_frame_equal(new, new_copy)


def test_clean_stops_real_examples():
    old = pd.DataFrame({
        "LEA_RecordID": ["BPD000021015"],
        "PersonNum": [1],
        "DateTimeOfStop": ["10/01/2020 00:13"],
        "RespToServiceCall": ["No"],
        "TypeOfStop": ["Pedestrian"]
    })

    new = pd.DataFrame({
        "LEA_Record_ID": ["B00000000024"],
        "PersonNum": [1],
        "StopDate": ["01/01/2024"],
        "StopTime": ["01:20"],
        "CallForService": ["Y"],
        "TypeOfStopDesc": ["Vehicular Stop"]
    })

    result = clean_stops(old, new, start="2020-10-01")

    assert len(result) == 2
    assert result["hour"].tolist() == [0, 1]
    assert result["stop_type"].tolist() == ["pedestrian", "vehicle"]
    assert result["resp_to_call"].tolist() == [False, True]

    import numpy as np

from src.stops_lag import (
    lagged_crosscorr,
    remove_calendar_effects,
    fit_lagged_nb
)


def test_crosscorr_known_lag():
    rng = np.random.default_rng(159)

    x = rng.normal(size=500)
    y = np.concatenate([np.zeros(3), x[:-3]])

    result = lagged_crosscorr(x, y, max_lag=14)

    peak = result.loc[result["corr"].idxmax()]

    assert peak["lag"] == 3
    assert np.isclose(peak["corr"], 1.0)
    assert peak["n"] == 497
    assert len(result) == 29


def test_crosscorr_missing_values():
    x = [1, 2, np.nan, 4, 5]
    y = [1, 2, 3, 4, 5]

    result = lagged_crosscorr(x, y, max_lag=0)

    assert result.iloc[0]["n"] == 4
    assert np.isclose(result.iloc[0]["corr"], 1.0)


def test_crosscorr_invalid_inputs():
    with pytest.raises(ValueError):
        lagged_crosscorr([1, 2], [1, 2, 3], max_lag=1)

    with pytest.raises(ValueError):
        lagged_crosscorr([1, 2], [1, 2], max_lag=2)


def test_remove_calendar_effects():
    dates = pd.date_range("2024-01-01", periods=70)

    daily = pd.DataFrame({
        "dow": dates.day_of_week,
        "month": dates.month,
        "year": dates.year,
        "calls": 10 + 5 * dates.day_of_week
    })

    residuals = remove_calendar_effects(daily, "calls")

    assert len(residuals) == len(daily)
    assert np.allclose(residuals, 0, atol=1e-8)


def test_remove_calendar_effects_invalid():
    daily = pd.DataFrame({"calls": [10, 20]})

    with pytest.raises(ValueError):
        remove_calendar_effects(daily, "calls")


def test_fit_lagged_nb_recovery():
    rng = np.random.default_rng(159)

    n = 1500
    calls = rng.integers(50, 250, size=n)

    lagged_calls = np.concatenate([
        [100], calls[:-1]
    ])

    # Simulate a positive association at lag 1
    mu = np.exp(1.0 + 0.8 * lagged_calls / 100)

    alpha = 0.3
    size = 1 / alpha
    probability = size / (size + mu)

    stops = rng.negative_binomial(size, probability)

    daily = pd.DataFrame({
        "date": pd.date_range("2021-01-01", periods=n),
        "calls": calls,
        "stops": stops
    })

    result, tidy = fit_lagged_nb(
        daily,
        y="stops",
        x="calls",
        lags=[0, 1, 2],
        controls=""
    )

    lag1 = tidy.loc[
        tidy["term"] == "calls_lag1"
    ].iloc[0]

    assert result.mle_retvals["converged"]
    assert lag1["irr"] > 1
    assert lag1["ci_lower"] > 1
    assert "alpha" in tidy["term"].values


def test_fit_lagged_nb_invalid_inputs():
    daily = pd.DataFrame({
        "calls": [10, 20, 30],
        "stops": [2, 3, 4]
    })

    with pytest.raises(ValueError):
        fit_lagged_nb(daily, lags=[-1], controls="")

    with pytest.raises(ValueError):
        fit_lagged_nb(daily, lags=[3], controls="")

    with pytest.raises(ValueError):
        fit_lagged_nb(daily, y="missing", controls="")