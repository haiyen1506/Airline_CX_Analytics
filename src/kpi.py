from __future__ import annotations

import numpy as np
import pandas as pd

from config import RATING_COLUMNS, TARGET_BINARY


def compute_kpis(df: pd.DataFrame) -> dict[str, float | int]:
    n = int(len(df))
    satisfied = int(df[TARGET_BINARY].sum()) if n else 0
    not_satisfied = int(n - satisfied)
    delay = pd.to_numeric(df["Arrival Delay in Minutes"], errors="coerce")
    valid_delay = delay.notna()
    delay_rate = float((delay[valid_delay] > 15).mean() * 100) if valid_delay.any() else np.nan
    ratings = df[RATING_COLUMNS].apply(pd.to_numeric, errors="coerce")
    valid_ratings = ratings.where((ratings >= 1) & (ratings <= 5))
    low_rate = float((valid_ratings <= 2).sum().sum() / valid_ratings.notna().sum().sum() * 100)
    return {
        "total_passengers": n,
        "satisfied_count": satisfied,
        "satisfaction_rate_pct": float(satisfied / n * 100) if n else np.nan,
        "neutral_or_dissatisfied_count": not_satisfied,
        "neutral_or_dissatisfied_rate_pct": float(not_satisfied / n * 100) if n else np.nan,
        "arrival_delay_over_15_rate_pct": delay_rate,
        "average_service_score": float(valid_ratings.stack().mean()),
        "low_rating_rate_pct": low_rate,
    }


def group_satisfaction(df: pd.DataFrame, column: str) -> pd.DataFrame:
    grouped = (
        df.groupby(column, dropna=False)[TARGET_BINARY]
        .agg(["count", "sum", "mean"])
        .reset_index()
        .rename(
            columns={
                "count": "passenger_count",
                "sum": "satisfied_count",
                "mean": "satisfaction_rate",
            }
        )
    )
    grouped["satisfaction_rate_pct"] = grouped["satisfaction_rate"] * 100
    grouped["neutral_or_dissatisfied_count"] = (
        grouped["passenger_count"] - grouped["satisfied_count"]
    )
    overall = float(df[TARGET_BINARY].mean() * 100)
    grouped["satisfaction_gap_pp"] = grouped["satisfaction_rate_pct"] - overall
    grouped["contribution_rate_pct"] = (
        grouped["neutral_or_dissatisfied_count"]
        / max(int((1 - df[TARGET_BINARY]).sum()), 1)
        * 100
    )
    return grouped.sort_values("satisfaction_rate_pct", ascending=False)


def service_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for service in RATING_COLUMNS:
        values = pd.to_numeric(df[service], errors="coerce")
        valid = values.between(1, 5)
        rows.append(
            {
                "service": service,
                "average_score": float(values[valid].mean()),
                "median_score": float(values[valid].median()),
                "valid_rating_count": int(valid.sum()),
                "rating_coverage_pct": float(valid.mean() * 100),
                "low_rating_count": int((values[valid] <= 2).sum()),
                "low_rating_rate_pct": float((values[valid] <= 2).mean() * 100),
                "satisfied_average": float(values[valid & (df[TARGET_BINARY] == 1)].mean()),
                "not_satisfied_average": float(values[valid & (df[TARGET_BINARY] == 0)].mean()),
            }
        )
    result = pd.DataFrame(rows)
    result["score_gap"] = result["satisfied_average"] - result["not_satisfied_average"]
    return result.sort_values("average_score", ascending=False)

