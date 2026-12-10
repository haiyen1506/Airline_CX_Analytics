from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from config import RATING_COLUMNS, TARGET_BINARY
from kpi import service_summary


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n if n else 0.0
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(n - 1, 1)
    denominator = max(min(kcorr - 1, rcorr - 1), 1e-12)
    return float(np.sqrt(phi2corr / denominator))


def service_priority_matrix(df: pd.DataFrame) -> pd.DataFrame:
    summary = service_summary(df)
    associations = []
    for service in RATING_COLUMNS:
        values = pd.to_numeric(df[service], errors="coerce")
        valid = values.between(1, 5)
        associations.append(
            {
                "service": service,
                "cramers_v": cramers_v(values[valid].astype(int), df.loc[valid, TARGET_BINARY]),
            }
        )
    result = summary.merge(pd.DataFrame(associations), on="service", how="left")
    result["shap_importance"] = np.nan
    result["low_rating_median"] = result["low_rating_rate_pct"].median()
    result["cramers_v_median"] = result["cramers_v"].median()
    result["priority_zone"] = np.select(
        [
            (result["low_rating_rate_pct"] >= result["low_rating_median"])
            & (result["cramers_v"] >= result["cramers_v_median"]),
            (result["low_rating_rate_pct"] < result["low_rating_median"])
            & (result["cramers_v"] >= result["cramers_v_median"]),
            (result["low_rating_rate_pct"] >= result["low_rating_median"])
            & (result["cramers_v"] < result["cramers_v_median"]),
        ],
        ["Ưu tiên khảo sát cải thiện", "Duy trì điểm mạnh", "Xem xét cải thiện"],
        default="Theo dõi",
    )
    return result.sort_values(["priority_zone", "cramers_v"], ascending=[True, False])


def pareto_segments(df: pd.DataFrame) -> pd.DataFrame:
    result = (
        df.groupby(["Class", "Type of Travel"], dropna=False)[TARGET_BINARY]
        .agg(passenger_count="count", satisfied_count="sum")
        .reset_index()
    )
    result["neutral_or_dissatisfied_count"] = result["passenger_count"] - result["satisfied_count"]
    total = result["neutral_or_dissatisfied_count"].sum()
    result["contribution_rate_pct"] = result["neutral_or_dissatisfied_count"] / max(total, 1) * 100
    result = result.sort_values("neutral_or_dissatisfied_count", ascending=False).reset_index(drop=True)
    result["cumulative_contribution_pct"] = result["contribution_rate_pct"].cumsum()
    return result


def statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ["Class", "Customer Type", "Type of Travel", "Age Group", "Distance Group", "Arrival Delay Group"]:
        table = pd.crosstab(df[column], df[TARGET_BINARY])
        if table.shape[0] > 1 and table.shape[1] > 1:
            chi2, p_value, _, _ = chi2_contingency(table, correction=False)
        else:
            chi2, p_value = np.nan, np.nan
        rows.append(
            {
                "variable": column,
                "chi2": chi2,
                "p_value": p_value,
                "cramers_v": cramers_v(df[column], df[TARGET_BINARY]),
                "n": len(df),
            }
        )
    for service in RATING_COLUMNS:
        values = pd.to_numeric(df[service], errors="coerce")
        valid = values.between(1, 5)
        rows.append(
            {
                "variable": service,
                "chi2": np.nan,
                "p_value": np.nan,
                "cramers_v": cramers_v(values[valid].astype(int), df.loc[valid, TARGET_BINARY]),
                "n": int(valid.sum()),
            }
        )
    return pd.DataFrame(rows)

