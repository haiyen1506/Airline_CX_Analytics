import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data_processing import clean_for_analysis
from kpi import compute_kpis


def test_kpi_counts_and_rates():
    raw = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "id": [10, 11, 12],
            "Gender": ["Female"] * 3,
            "Customer Type": ["Loyal Customer"] * 3,
            "Age": [20, 30, 40],
            "Type of Travel": ["Business travel"] * 3,
            "Class": ["Business"] * 3,
            "Flight Distance": [100, 200, 300],
            "Departure Delay in Minutes": [0, 10, 20],
            "Arrival Delay in Minutes": [0, 20, None],
            "satisfaction": ["satisfied", "neutral or dissatisfied", "satisfied"],
            "Inflight wifi service": [5, 2, 0],
            "Departure/Arrival time convenient": [5, 5, 5],
            "Ease of Online booking": [5, 5, 5],
            "Gate location": [5, 5, 5],
            "Food and drink": [5, 5, 5],
            "Online boarding": [5, 5, 5],
            "Seat comfort": [5, 5, 5],
            "Inflight entertainment": [5, 5, 5],
            "On-board service": [5, 5, 5],
            "Leg room service": [5, 5, 5],
            "Baggage handling": [5, 5, 5],
            "Checkin service": [5, 5, 5],
            "Inflight service": [5, 5, 5],
            "Cleanliness": [5, 5, 5],
        }
    )
    cleaned = clean_for_analysis(raw)
    kpis = compute_kpis(cleaned)
    assert kpis["total_passengers"] == 3
    assert kpis["satisfied_count"] == 2
    assert round(kpis["satisfaction_rate_pct"], 4) == round(2 / 3 * 100, 4)
    assert round(kpis["arrival_delay_over_15_rate_pct"], 4) == 50.0
