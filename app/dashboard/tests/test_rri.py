"""Unit tests for the Purrception Behavioral Diversity Index (BDI) welfare framework
(Shepherdson et al., 1993; Miller et al., 2020; Mellor et al., 2020 Five Domains Model),
including synthetic stress-anomaly validation without stressing real cats.

Run:  python -m pytest app/dashboard/tests
"""
import datetime
import importlib.util
import math
import pathlib

import pandas as pd

# Load data.py directly so we don't trigger the package __init__ (which imports Streamlit).
_DATA_PATH = pathlib.Path(__file__).resolve().parents[1] / "meowtion_dash" / "data.py"
_spec = importlib.util.spec_from_file_location("mw_data", _DATA_PATH)
mw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mw)


def _make_day(date_str, eating=20.0, drinking=10.0, grooming=15.0, moving=25.0, playing=15.0,
              resting=900.0, active_hour="06:00", dusk_hour="18:00"):
    return [
        {"cat": "Mochi", "activity": "Eating", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": active_hour, "event_duration": eating},
        {"cat": "Mochi", "activity": "Drinking", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": active_hour, "event_duration": drinking},
        {"cat": "Mochi", "activity": "Grooming", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": dusk_hour, "event_duration": grooming},
        {"cat": "Mochi", "activity": "Moving", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": dusk_hour, "event_duration": moving},
        {"cat": "Mochi", "activity": "Playing", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": dusk_hour, "event_duration": playing},
        {"cat": "Mochi", "activity": "Resting", "event_date": date_str,
         "event_weekday_name": "Monday", "start_time": "12:00", "event_duration": resting},
    ]


def test_hourly_activity_buckets_dawn_dusk_offpeak():
    rows = _make_day("2026-03-01", eating=10.0, drinking=5.0, grooming=15.0, moving=20.0, playing=0.0, resting=200.0)
    df = pd.DataFrame(rows)
    hdf = mw.hourly_activity(df)
    assert len(hdf) == 24
    # Resting at 12:00 must be excluded from active minutes
    assert float(hdf.loc[hdf["hour"] == 12, "minutes"].iloc[0]) == 0.0
    assert float(hdf.loc[hdf["hour"] == 6, "minutes"].iloc[0]) == 15.0
    assert float(hdf.loc[hdf["hour"] == 18, "minutes"].iloc[0]) == 35.0
    assert hdf.loc[hdf["hour"] == 6, "window"].iloc[0] == "Dawn (05-08)"
    assert hdf.loc[hdf["hour"] == 18, "window"].iloc[0] == "Dusk (17-20)"


def test_bdi_exact_shannon_and_pielou_excludes_resting():
    """Equal active durations across all k=5 active classes must yield H' = ln(5) and BDI = 100%,
    even when Resting accounts for 16 hours (960 min) of the day."""
    df = pd.DataFrame(_make_day("2026-03-01", eating=20.0, drinking=20.0, grooming=20.0, moving=20.0, playing=20.0, resting=960.0))
    bdi = mw.behavioral_diversity_index(df)
    assert abs(bdi["shannon_h"] - round(math.log(5), 3)) < 1e-3
    assert bdi["score"] == 100.0
    assert bdi["tier"] == "High Behavioral Diversity"
    assert bdi["active_classes_seen"] == 5
    # Resting tracked separately: 960 / (100 + 960) = 90.6%
    assert bdi["resting_pct"] == 90.6
    # Five Domains mapping (Mellor et al., 2020)
    assert bdi["domains"]["nutrition_min"] == 40.0
    assert bdi["domains"]["health_min"] == 980.0
    assert bdi["domains"]["interactions_min"] == 40.0


def test_bdi_high_for_balanced_stable_proxy():
    start = datetime.date(2026, 3, 1)
    rows = []
    for i in range(10):
        d = (start + datetime.timedelta(days=i)).isoformat()
        rows.extend(_make_day(d))
    df = pd.DataFrame(rows)
    bdi = mw.behavioral_diversity_index(df)
    assert bdi["crepuscular_score"] == 100.0
    assert bdi["stability_score"] == 100.0
    assert bdi["score"] >= 75.0
    assert bdi["tier"] == "High Behavioral Diversity"
    assert bdi["flags"] == []


def test_bdi_flags_synthetic_stress_drop_in_eating():
    """Synthetic validation: 7 normal baseline days followed by 3 days of sharp appetite drop
    plus a partial latest day. Validates z-score anomaly detection without stressing real animals."""
    start = datetime.date(2026, 3, 1)
    rows = []
    for i in range(7):
        d = (start + datetime.timedelta(days=i)).isoformat()
        rows.extend(_make_day(d, eating=25.0))
    for i in range(7, 11):
        d = (start + datetime.timedelta(days=i)).isoformat()
        rows.extend(_make_day(d, eating=3.0))
    df = pd.DataFrame(rows)
    bdi = mw.behavioral_diversity_index(df)
    assert bdi["stability_score"] is not None
    assert bdi["stability_score"] < 80.0
    assert any("Eating" in f and "below baseline" in f for f in bdi["flags"])


def test_bdi_report_csv_contains_key_sections():
    df = pd.DataFrame(_make_day("2026-03-01"))
    bdi = mw.behavioral_diversity_index(df)
    csv_text = mw.bdi_report_csv(df, bdi, signals=mw.health_signals(df))
    assert "Normalized BDI Score" in csv_text
    assert "Shannon Diversity (H')" in csv_text
    assert "Resting Share (Separate)" in csv_text
    assert "Domain 1: Nutrition" in csv_text
    assert "Total Duration,Eating" in csv_text
