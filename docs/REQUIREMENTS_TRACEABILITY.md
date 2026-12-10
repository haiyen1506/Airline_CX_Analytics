# Requirements Traceability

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
