from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    DATA_PROCESSED,
    FIGURES,
    METRICS,
    MODELS_OFFICIAL,
    OUTPUTS,
    RANDOM_STATE,
    SHAP_OUTPUTS,
    STATISTICS,
    TABLES,
    TEST_PATH,
    TRAIN_PATH,
    ensure_directories,
)
from data_processing import (  # noqa: E402
    build_data_dictionary,
    clean_for_analysis,
    data_quality_report,
    load_csv,
)
from decision_support import pareto_segments, service_priority_matrix, statistical_summary  # noqa: E402
from kpi import compute_kpis, group_satisfaction, service_summary  # noqa: E402
from machine_learning import run_experiment, split_features_target, transformed_features  # noqa: E402
from visualization import (  # noqa: E402
    configure_style,
    confusion_matrix_chart,
    delay_chart,
    group_rate_chart,
    low_rating_chart,
    model_comparison_chart,
    pareto_chart,
    priority_matrix_chart,
    satisfaction_chart,
    service_gap_chart,
    service_ranking_chart,
)


def write_json(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, default=str)


def run_shap(best_result: dict, test_clean: pd.DataFrame) -> pd.DataFrame | None:
    try:
        import shap
        from sklearn.inspection import permutation_importance
    except Exception as error:
        (SHAP_OUTPUTS / "SHAP_NOT_AVAILABLE.txt").write_text(str(error), encoding="utf-8")
        return None

    pipeline = best_result["best_pipeline"]
    model = pipeline.named_steps["model"]
    X_holdout = best_result["X_holdout"]
    sample_size = min(1200, len(X_holdout))
    X_sample = X_holdout.sample(sample_size, random_state=RANDOM_STATE)
    transformed, names = transformed_features(pipeline, X_sample)

    try:
        if model.__class__.__name__.startswith("LGBM") or model.__class__.__name__.endswith("ForestClassifier"):
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(transformed)
            if isinstance(values, list):
                values = values[1] if len(values) > 1 else values[0]
        elif model.__class__.__name__ == "LogisticRegression":
            explainer = shap.LinearExplainer(model, transformed)
            values = explainer.shap_values(transformed)
            if isinstance(values, list):
                values = values[1] if len(values) > 1 else values[0]
        else:
            # Dummy is not an interpretable model; use a transparent fallback.
            result = permutation_importance(
                pipeline,
                X_sample,
                test_clean.loc[X_sample.index, "satisfaction_binary"],
                n_repeats=3,
                random_state=RANDOM_STATE,
                scoring="f1_macro",
            )
            table = pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": result.importances_mean})
            table.sort_values("mean_abs_shap", ascending=False).to_csv(SHAP_OUTPUTS / "global_importance.csv", index=False)
            return table
    except Exception as error:
        (SHAP_OUTPUTS / "SHAP_ERROR.txt").write_text(str(error), encoding="utf-8")
        return None

    values = np.asarray(values)
    importance = np.abs(values).mean(axis=0)
    shap_table = pd.DataFrame({"feature": names, "mean_abs_shap": importance}).sort_values(
        "mean_abs_shap", ascending=False
    )
    shap_table.to_csv(SHAP_OUTPUTS / "global_importance.csv", index=False)

    # Aggregate one-hot features back to a readable base feature.
    shap_table["base_feature"] = shap_table["feature"].map(
        lambda name: next((column for column in X_sample.columns if str(name).startswith(str(column))), str(name))
    )
    aggregated = (
        shap_table.groupby("base_feature", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
    )
    aggregated.to_csv(SHAP_OUTPUTS / "global_importance_by_base_feature.csv", index=False)

    top = aggregated.head(15).sort_values("mean_abs_shap")
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    ax.barh(top["base_feature"], top["mean_abs_shap"], color="#8271BC")
    ax.set_title("SHAP: các đặc trưng đóng góp nhiều nhất")
    ax.set_xlabel("Mean absolute SHAP")
    fig.tight_layout()
    fig.savefig(SHAP_OUTPUTS / "shap_global_importance.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    try:
        shap.summary_plot(values, transformed, feature_names=names, show=False, max_display=15, plot_size=(11, 7))
        plt.title("SHAP Beeswarm – mô hình tốt nhất", fontsize=18, pad=18)
        plt.tight_layout()
        plt.savefig(SHAP_OUTPUTS / "shap_beeswarm.png", dpi=220, bbox_inches="tight")
        plt.close()
    except Exception as error:
        (SHAP_OUTPUTS / "SHAP_BEESWARM_ERROR.txt").write_text(str(error), encoding="utf-8")

    return aggregated


def create_requirements_traceability() -> None:
    content = """# Requirements Traceability

| Mã | Yêu cầu | Triển khai | Sản phẩm | Trạng thái |
|---|---|---|---|---|
| P1-A1 | Kiểm tra dữ liệu và KPI chính xác | `01_Data_Quality.ipynb`, `src/data_processing.py`, `src/kpi.py` | Data quality report, KPI JSON/CSV | Đã triển khai |
| P1-A1 | Phân tích mô tả và chẩn đoán | `02_Descriptive_Analytics.ipynb`, `03_Diagnostic_Analytics.ipynb` | Figures, tables, findings | Đã triển khai |
| P1-A1 | Phân tích đa biến, dịch vụ, delay | `run_pipeline.py`, `src/decision_support.py` | Segment, service, delay outputs | Đã triển khai |
| P2 | Kiểm chứng thống kê | `04_Statistical_Analysis.ipynb` | Chi-square, Cramér's V | Đã triển khai |
| P2 | Machine Learning | `05_Machine_Learning.ipynb`, `src/machine_learning.py` | CV, holdout, confusion matrix | Đã triển khai |
| P2 | SHAP | `06_SHAP_Explainability.ipynb` | Global importance, beeswarm | Đã triển khai |
| P2 | Pareto và Service Priority Matrix | `07_Decision_Support.ipynb` | Pareto, priority matrix | Đã triển khai |
| P1-A2 | Dashboard đúng 2 tab | `app.py` | Streamlit dashboard | Đã triển khai |
| B1 | Data Storytelling | `deliverables/` | Slide outline, script | Đã triển khai |
| B3 | Vấn đáp cá nhân | `docs/QA.md` | Câu hỏi và trả lời | Đã triển khai |
"""
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "REQUIREMENTS_TRACEABILITY.md").write_text(content, encoding="utf-8")


def create_docs(test_clean: pd.DataFrame, train_clean: pd.DataFrame, kpis: dict, best_result: dict, service_matrix: pd.DataFrame) -> None:
    write_json(kpis, TABLES / "kpis.json")
    kpi_table = pd.DataFrame([kpis]).T.reset_index()
    kpi_table.columns = ["KPI", "Value"]
    kpi_table.to_csv(TABLES / "kpis.csv", index=False)

    best_name = best_result["best_name"]
    final = best_result["final_table"].set_index("model")
    best = final.loc[best_name]
    priority = service_matrix.sort_values("cramers_v", ascending=False).iloc[0]
    low = service_matrix.sort_values("low_rating_rate_pct", ascending=False).iloc[0]
    satisfied_rate = kpis["satisfaction_rate_pct"]
    findings = f"""# Findings generated from the official analysis dataset

## Phạm vi

- Bộ dữ liệu nghiệp vụ chính: `test.csv` ({len(test_clean):,} hành khách).
- Bộ train được giữ riêng và không ghép vào phân tích nghiệp vụ.
- Nhãn `satisfied` được mã hóa là 1; `neutral or dissatisfied` là 0.
- Các điểm 0 trong biến dịch vụ được giữ để audit và không đưa vào mẫu điểm hợp lệ khi tính tỷ lệ điểm thấp.

## Bốn KPI chính

- Tổng hành khách: **{kpis['total_passengers']:,}**.
- Tỷ lệ hài lòng: **{satisfied_rate:.2f}%**.
- Neutral hoặc dissatisfied: **{kpis['neutral_or_dissatisfied_count']:,} người ({kpis['neutral_or_dissatisfied_rate_pct']:.2f}%)**.
- Tỷ lệ chậm đến trên 15 phút: **{kpis['arrival_delay_over_15_rate_pct']:.2f}%** trên các bản ghi có Arrival Delay hợp lệ.

## Chẩn đoán

- Dịch vụ có tỷ lệ điểm thấp cao nhất: **{low['service']} ({low['low_rating_rate_pct']:.2f}%)**.
- Dịch vụ có mức liên hệ Cramér's V cao nhất: **{priority['service']} ({priority['cramers_v']:.4f})**.

## Machine Learning

- Chế độ chính thức: chia nội bộ test thành development và holdout theo tỷ lệ 80/20, có Stratified 5-Fold CV trên development.
- Mô hình có Macro F1 CV cao nhất: **{best_name}**.
- Holdout Accuracy: **{best['accuracy']:.4f}**.
- Holdout Macro F1: **{best['f1_macro']:.4f}**.
- Recall lớp 0: **{best['recall_class_0']:.4f}**.
- ROC-AUC: **{best['roc_auc']:.4f}**.

## Giới hạn

1. Dữ liệu là khảo sát sau chuyến bay, nên mô hình không phải dự báo trước chuyến bay.
2. SHAP giải thích đóng góp vào dự đoán của mô hình, không chứng minh nguyên nhân.
3. Không có dữ liệu chi phí can thiệp nên Service Priority Matrix không đo ROI.
4. Không khái quát kết quả cho mọi hãng hàng không nếu chưa có dữ liệu đại diện và kiểm định ngoài mẫu.
"""
    (ROOT / "docs" / "FINDINGS.md").write_text(findings, encoding="utf-8")

    qa = """# Câu hỏi phản biện và trả lời ngắn

1. **Tại sao dùng test làm dữ liệu nghiệp vụ?** Vì hướng dẫn môn học yêu cầu bộ test 25.976 hành khách làm bộ dữ liệu nghiên cứu chính.
2. **Tại sao không gộp train và test?** Để giữ phạm vi phân tích theo đề bài và tránh làm thay đổi mẫu số KPI.
3. **Điểm 0 có phải không hài lòng không?** Chưa mặc định như vậy; các phân tích điểm thấp dùng điểm hợp lệ 1–5 và báo cáo riêng giá trị 0.
4. **Mô hình có dự báo trước chuyến bay không?** Không. Các biến đánh giá dịch vụ được ghi nhận sau chuyến bay.
5. **Tại sao không chỉ dùng Accuracy?** Vì cần quan tâm cả hai lớp, đặc biệt là nhóm neutral/dissatisfied.
6. **SHAP có chứng minh nguyên nhân không?** Không. SHAP chỉ giải thích đóng góp của biến trong mô hình.
7. **Tại sao dịch vụ SHAP cao nhất chưa chắc là dịch vụ cải thiện đầu tiên?** Cần kết hợp tỷ lệ điểm thấp, mức liên hệ, quy mô và giới hạn nghiệp vụ.
8. **Vì sao Dashboard chỉ có hai tab?** Đây là quy định sản phẩm; các chế độ chi tiết được đặt bên trong tab thứ hai.
"""
    (ROOT / "docs" / "QA.md").write_text(qa, encoding="utf-8")

    train_rate = float(train_clean["satisfaction_binary"].mean() * 100)
    progress = f"""# PROGRESS

- Đã đọc và kiểm tra train/test.
- Đã tạo dữ liệu sạch và Data Dictionary.
- Đã tính KPI, phân khúc, dịch vụ, delay và thống kê.
- Đã huấn luyện 4 mô hình ở chế độ official.
- Đã tạo confusion matrix và bảng đánh giá.
- Đã tạo SHAP global nếu thư viện chạy thành công.
- Đã tạo khung Dashboard 2 tab.
- Tỷ lệ hài lòng test: {satisfied_rate:.2f}%.
- Tỷ lệ hài lòng train: {train_rate:.2f}%.
"""
    (ROOT / "PROGRESS.md").write_text(progress, encoding="utf-8")


def main() -> None:
    ensure_directories()
    configure_style()
    create_requirements_traceability()

    train_raw = load_csv(TRAIN_PATH)
    test_raw = load_csv(TEST_PATH)
    train_clean = clean_for_analysis(train_raw)
    test_clean = clean_for_analysis(test_raw)

    train_clean.to_csv(DATA_PROCESSED / "train_clean.csv", index=False)
    test_clean.to_csv(DATA_PROCESSED / "test_clean.csv", index=False)
    pd.concat(
        [data_quality_report(train_raw, "train"), data_quality_report(test_raw, "test")], ignore_index=True
    ).to_csv(TABLES / "data_quality_report.csv", index=False)
    build_data_dictionary(train_raw).to_csv(TABLES / "data_dictionary.csv", index=False)
    (ROOT / "docs" / "DATA_DICTIONARY.md").write_text(
        build_data_dictionary(train_raw).to_markdown(index=False), encoding="utf-8"
    )

    # Audit-level structural information.
    audit = {
        "train_shape": list(train_raw.shape),
        "test_shape": list(test_raw.shape),
        "train_duplicates": int(train_raw.duplicated().sum()),
        "test_duplicates": int(test_raw.duplicated().sum()),
        "id_overlap": int(len(set(train_raw["id"]) & set(test_raw["id"]))),
        "train_missing": train_raw.isna().sum().to_dict(),
        "test_missing": test_raw.isna().sum().to_dict(),
        "train_satisfaction": train_raw["satisfaction"].value_counts().to_dict(),
        "test_satisfaction": test_raw["satisfaction"].value_counts().to_dict(),
    }
    write_json(audit, TABLES / "data_audit.json")

    kpis = compute_kpis(test_clean)
    test_clean["satisfaction_label_vi"] = test_clean["satisfaction"].map(
        {"satisfied": "Hài lòng", "neutral or dissatisfied": "Trung lập / Không hài lòng"}
    )
    satisfaction_chart(test_clean, FIGURES / "01_satisfaction_overview.png")

    for column, filename, title in [
        ("Class", "02_satisfaction_by_class.png", "Tỷ lệ hài lòng theo hạng ghế"),
        ("Type of Travel", "03_satisfaction_by_travel_type.png", "Tỷ lệ hài lòng theo mục đích chuyến đi"),
        ("Customer Type", "04_satisfaction_by_customer_type.png", "Tỷ lệ hài lòng theo loại khách hàng"),
        ("Age Group", "05_satisfaction_by_age_group.png", "Tỷ lệ hài lòng theo nhóm tuổi"),
    ]:
        group_rate_chart(group_satisfaction(test_clean, column), column, FIGURES / filename, title)

    services = service_summary(test_clean)
    services.to_csv(TABLES / "service_summary.csv", index=False)
    service_ranking_chart(services, FIGURES / "06_service_ranking.png")
    low_rating_chart(services, FIGURES / "07_low_rating_rate.png")
    service_gap_chart(services, FIGURES / "08_service_gap.png")
    delay_chart(test_clean, FIGURES / "09_delay_satisfaction.png")

    pareto = pareto_segments(test_clean)
    pareto.to_csv(TABLES / "pareto_segments.csv", index=False)
    pareto_chart(pareto, FIGURES / "10_pareto_segments.png")

    priority = service_priority_matrix(test_clean)
    priority.to_csv(TABLES / "service_priority_matrix.csv", index=False)
    priority_matrix_chart(priority, FIGURES / "11_service_priority_matrix.png")
    statistical_summary(test_clean).to_csv(STATISTICS / "statistical_summary.csv", index=False)

    # Official mode: the lecturer's test set is the business dataset and is split internally for ML.
    ml_result = run_experiment(
        development_df=test_clean,
        holdout_df=None,
        output_dir=METRICS / "official",
        model_dir=MODELS_OFFICIAL,
        mode_name="official_test_internal_split",
    )
    model_comparison_chart(ml_result["final_table"], FIGURES / "12_model_comparison.png")
    confusion_matrix_chart(ml_result["confusion_matrix"], FIGURES / "13_confusion_matrix.png")
    shap_table = run_shap(ml_result, test_clean)
    if shap_table is not None:
        priority = priority.merge(shap_table.rename(columns={"base_feature": "service", "mean_abs_shap": "shap_importance"}), on="service", how="left", suffixes=("", "_shap"))
        if "shap_importance_shap" in priority.columns:
            priority["shap_importance"] = priority["shap_importance_shap"]
            priority = priority.drop(columns=["shap_importance_shap"])
            priority.to_csv(TABLES / "service_priority_matrix.csv", index=False)

    create_docs(test_clean, train_clean, kpis, ml_result, priority)
    write_json({"random_state": RANDOM_STATE, "official_model": ml_result["best_name"]}, ROOT / "config_snapshot.json")
    print("Pipeline completed successfully")
    print(json.dumps(kpis, ensure_ascii=False, indent=2))
    print("Best model:", ml_result["best_name"])


if __name__ == "__main__":
    main()

