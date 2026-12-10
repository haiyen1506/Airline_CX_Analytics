from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from config import RATING_COLUMNS, TARGET, TARGET_BINARY


def load_csv(path: str | Path) -> pd.DataFrame:
    """Read a raw airline satisfaction CSV."""
    return pd.read_csv(path)


def _delay_group(series: pd.Series) -> pd.Series:
    bins = [-np.inf, 0, 15, 30, 60, np.inf]
    labels = ["0 phút", "1–15 phút", "16–30 phút", "31–60 phút", ">60 phút"]
    grouped = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    return grouped.astype("object").where(series.notna(), "Thiếu dữ liệu")


def clean_for_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Create a clean analysis table without destroying the raw input."""
    result = df.copy()

    # This is an exported row index, not a business feature.
    if "Unnamed: 0" in result.columns:
        result = result.drop(columns=["Unnamed: 0"])

    result[TARGET_BINARY] = (result[TARGET].astype(str).str.lower() == "satisfied").astype(int)

    result["Age Group"] = pd.cut(
        result["Age"],
        bins=[0, 18, 30, 45, 60, 100],
        labels=["≤18", "19–30", "31–45", "46–60", ">60"],
        include_lowest=True,
    ).astype("object")

    result["Distance Group"] = pd.cut(
        result["Flight Distance"],
        bins=[0, 500, 1000, 2000, 3000, np.inf],
        labels=["≤500 km", "501–1.000 km", "1.001–2.000 km", "2.001–3.000 km", ">3.000 km"],
        include_lowest=True,
    ).astype("object")

    result["Departure Delay Group"] = _delay_group(result["Departure Delay in Minutes"])
    result["Arrival Delay Group"] = _delay_group(result["Arrival Delay in Minutes"])
    result["Passenger Segment"] = (
        result["Class"].astype(str) + " | " + result["Type of Travel"].astype(str)
    )

    for column in RATING_COLUMNS:
        if column in result.columns:
            numeric = pd.to_numeric(result[column], errors="coerce")
            # 0 is retained for auditability; low-rating analyses use only 1–5.
            result[f"{column} - Low Rating"] = numeric.between(1, 2).astype(int)
            result[f"{column} - Valid Rating"] = numeric.between(1, 5).astype(int)

    return result


def data_quality_report(df: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = []
    for column in df.columns:
        rows.append(
            {
                "dataset": name,
                "column": column,
                "dtype": str(df[column].dtype),
                "rows": len(df),
                "missing_count": int(df[column].isna().sum()),
                "missing_rate_pct": float(df[column].isna().mean() * 100),
                "unique_count": int(df[column].nunique(dropna=False)),
            }
        )
    return pd.DataFrame(rows)


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    descriptions: Dict[str, str] = {
        "id": "Mã định danh hành khách, chỉ dùng để tra cứu",
        "Gender": "Giới tính hành khách",
        "Customer Type": "Loại khách hàng",
        "Age": "Tuổi hành khách",
        "Type of Travel": "Mục đích chuyến đi",
        "Class": "Hạng ghế",
        "Flight Distance": "Khoảng cách chuyến bay, km",
        "Departure Delay in Minutes": "Số phút chậm khởi hành",
        "Arrival Delay in Minutes": "Số phút chậm đến nơi",
        "satisfaction": "Nhãn mức độ hài lòng sau chuyến bay",
    }
    rows = []
    for column in df.columns:
        group = "Khác"
        if column in RATING_COLUMNS:
            group = "Đánh giá dịch vụ"
        elif column in {"Gender", "Age"}:
            group = "Nhân khẩu học"
        elif column in {"Customer Type", "Type of Travel", "Class"}:
            group = "Phân khúc hành khách"
        elif "Delay" in column or column == "Flight Distance":
            group = "Đặc điểm chuyến đi"
        elif column in {"id", "Unnamed: 0"}:
            group = "Định danh"
        elif column == "satisfaction":
            group = "Biến mục tiêu"
        rows.append(
            {
                "Tên biến": column,
                "Ý nghĩa": descriptions.get(column, "Biến đánh giá dịch vụ hoặc biến dẫn xuất"),
                "Kiểu dữ liệu": str(df[column].dtype),
                "Nhóm biến": group,
                "Missing": int(df[column].isna().sum()),
                "Số giá trị khác nhau": int(df[column].nunique(dropna=False)),
            }
        )
    return pd.DataFrame(rows)


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {
        TARGET,
        TARGET_BINARY,
        "satisfaction_label_vi",
        "id",
        "Unnamed: 0",
    }
    return [column for column in df.columns if column not in excluded]

