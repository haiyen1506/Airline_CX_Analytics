# PROJECT PLAN

## Câu hỏi trung tâm

Nếu hãng hàng không có nguồn lực cải thiện dịch vụ giới hạn, nên ưu tiên dịch vụ nào và tập trung vào nhóm hành khách nào?

## Mạch phân tích

1. Data Quality: kiểm tra cấu trúc, missing, duplicate và nhãn.
2. Descriptive Analytics: KPI và bức tranh tổng thể.
3. Diagnostic Analytics: phân khúc, dịch vụ, delay và đa biến.
4. Statistical Analysis: Chi-square, Cramér's V và khoảng tin cậy khi phù hợp.
5. Predictive Analytics: so sánh bốn mô hình phân loại.
6. Explainable AI: SHAP toàn cục và đối chiếu với EDA.
7. Decision Support: Pareto và Service Priority Matrix.
8. Storytelling: What, Why, How to explore, What next.

## Sản phẩm

- Notebook 01–07.
- Dashboard Streamlit đúng hai tab.
- Slide 15 trang và PDF.
- Executive Summary 2 trang.
- Script thuyết trình.
- File phân công XLSX.
- Source code ZIP.

## Quyết định phương pháp

- Test.csv là dữ liệu nghiệp vụ chính.
- Chế độ ML official chia nội bộ test theo stratified 80/20.
- Không dùng ID và cột chỉ số làm biến mô hình.
- Điểm 0 trong các cột rating được giữ để audit và không gộp vào điểm thấp 1–2.
