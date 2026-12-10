from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import PALETTE, RATING_COLUMNS


def configure_style() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.25)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 18,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save(fig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def satisfaction_chart(df: pd.DataFrame, path: str | Path) -> None:
    counts = df["satisfaction"].value_counts().reindex(["satisfied", "neutral or dissatisfied"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    colors = [PALETTE["satisfied"], PALETTE["neutral or dissatisfied"]]
    bars = ax.bar(["Hài lòng", "Trung lập / Không hài lòng"], counts.values, color=colors)
    ax.set_title("Mức độ hài lòng của hành khách")
    ax.set_ylabel("Số hành khách")
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value):,}", ha="center", va="bottom", fontsize=13)
    save(fig, path)


def group_rate_chart(grouped: pd.DataFrame, label_col: str, path: str | Path, title: str) -> None:
    table = grouped.sort_values("satisfaction_rate_pct")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    colors = [PALETTE["neutral_or_dissatisfied"] if x < 50 else PALETTE["satisfied"] for x in table["satisfaction_rate_pct"]]
    bars = ax.barh(table[label_col].astype(str), table["satisfaction_rate_pct"], color=colors)
    ax.set_title(title)
    ax.set_xlabel("Tỷ lệ hài lòng (%)")
    ax.set_xlim(0, max(100, table["satisfaction_rate_pct"].max() * 1.15))
    for bar, value, count in zip(bars, table["satisfaction_rate_pct"], table["passenger_count"]):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}% (n={int(count):,})", va="center", fontsize=11)
    save(fig, path)


def service_ranking_chart(summary: pd.DataFrame, path: str | Path) -> None:
    table = summary.sort_values("average_score")
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    bars = ax.barh(table["service"], table["average_score"], color="#0D9488")
    ax.set_title("Xếp hạng điểm trung bình các dịch vụ")
    ax.set_xlabel("Điểm trung bình hợp lệ (1–5)")
    ax.set_xlim(0, 5.5)
    for bar, value in zip(bars, table["average_score"]):
        ax.text(value + 0.05, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=11)
    save(fig, path)


def low_rating_chart(summary: pd.DataFrame, path: str | Path) -> None:
    table = summary.sort_values("low_rating_rate_pct")
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    bars = ax.barh(table["service"], table["low_rating_rate_pct"], color="#EA8A43")
    ax.set_title("Tỷ lệ đánh giá thấp theo dịch vụ")
    ax.set_xlabel("Tỷ lệ điểm 1–2 trên điểm hợp lệ (%)")
    for bar, value in zip(bars, table["low_rating_rate_pct"]):
        ax.text(value + 0.2, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=11)
    save(fig, path)


def service_gap_chart(summary: pd.DataFrame, path: str | Path) -> None:
    table = summary.sort_values("score_gap")
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    colors = [PALETTE["neutral_or_dissatisfied"] if x < 0 else PALETTE["satisfied"] for x in table["score_gap"]]
    bars = ax.barh(table["service"], table["score_gap"], color=colors)
    ax.axvline(0, color="#263238", linewidth=1)
    ax.set_title("Khoảng cách điểm dịch vụ giữa hai nhóm satisfaction")
    ax.set_xlabel("Điểm nhóm hài lòng trừ điểm nhóm còn lại")
    for bar, value in zip(bars, table["score_gap"]):
        ax.text(value + (0.03 if value >= 0 else -0.03), bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=11)
    save(fig, path)


def delay_chart(df: pd.DataFrame, path: str | Path) -> None:
    table = df.groupby("Arrival Delay Group", dropna=False)["satisfaction_binary"].agg(["count", "mean"]).reset_index()
    table["mean"] *= 100
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.bar(table["Arrival Delay Group"].astype(str), table["mean"], color="#8271BC")
    ax.set_title("Tỷ lệ hài lòng theo nhóm chậm đến")
    ax.set_ylabel("Tỷ lệ hài lòng (%)")
    ax.tick_params(axis="x", rotation=20)
    for bar, value, n in zip(bars, table["mean"], table["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%\n(n={int(n):,})", ha="center", fontsize=11)
    save(fig, path)


def pareto_chart(pareto: pd.DataFrame, path: str | Path) -> None:
    table = pareto.copy()
    labels = table["Class"].astype(str) + " | " + table["Type of Travel"].astype(str)
    fig, ax1 = plt.subplots(figsize=(10.5, 6.2))
    ax1.bar(labels, table["neutral_or_dissatisfied_count"], color="#EA8A43")
    ax1.set_ylabel("Số hành khách neutral / dissatisfied")
    ax1.tick_params(axis="x", rotation=25)
    ax2 = ax1.twinx()
    ax2.plot(labels, table["cumulative_contribution_pct"], color="#263238", marker="o", linewidth=2)
    ax2.set_ylabel("Đóng góp tích lũy (%)")
    ax2.set_ylim(0, 105)
    ax1.set_title("Pareto phân khúc đóng góp vào quy mô vấn đề")
    save(fig, path)


def priority_matrix_chart(matrix: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    colors = matrix["priority_zone"].map(
        {
            "Ưu tiên khảo sát cải thiện": "#EA8A43",
            "Duy trì điểm mạnh": "#0D9488",
            "Xem xét cải thiện": "#8271BC",
            "Theo dõi": "#94A3B8",
        }
    ).fillna("#94A3B8")
    ax.scatter(matrix["low_rating_rate_pct"], matrix["cramers_v"], c=colors, s=120, alpha=0.9, edgecolor="white")
    for _, row in matrix.iterrows():
        ax.annotate(row["service"], (row["low_rating_rate_pct"], row["cramers_v"]), xytext=(5, 5), textcoords="offset points", fontsize=9)
    ax.axvline(matrix["low_rating_median"].iloc[0], color="#94A3B8", linestyle="--")
    ax.axhline(matrix["cramers_v_median"].iloc[0], color="#94A3B8", linestyle="--")
    ax.set_title("Ma trận ưu tiên dịch vụ")
    ax.set_xlabel("Tỷ lệ đánh giá thấp (%)")
    ax.set_ylabel("Cramér's V với satisfaction")
    save(fig, path)


def model_comparison_chart(table: pd.DataFrame, path: str | Path) -> None:
    ordered = table.sort_values("f1_macro")
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    x = np.arange(len(ordered))
    width = 0.25
    ax.bar(x - width, ordered["accuracy"], width, label="Accuracy", color="#94A3B8")
    ax.bar(x, ordered["f1_macro"], width, label="Macro F1", color="#8271BC")
    ax.bar(x + width, ordered["recall_class_0"], width, label="Recall lớp 0", color="#EA8A43")
    ax.set_xticks(x, ordered["model"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Điểm số")
    ax.set_title("So sánh năng lực nhận diện của các mô hình")
    ax.legend()
    save(fig, path)


def confusion_matrix_chart(cm: np.ndarray, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.2))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="YlOrBr", cbar=False, ax=ax, annot_kws={"size": 14})
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title("Confusion Matrix của mô hình tốt nhất")
    ax.set_xticklabels(["0: Chưa hài lòng", "1: Hài lòng"])
    ax.set_yticklabels(["0: Chưa hài lòng", "1: Hài lòng"], rotation=0)
    save(fig, path)

