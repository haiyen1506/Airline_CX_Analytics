# Findings generated from the official analysis dataset

## Phạm vi

- Bộ dữ liệu nghiệp vụ chính: `test.csv` (25,976 hành khách).
- Bộ train được giữ riêng và không ghép vào phân tích nghiệp vụ.
- Nhãn `satisfied` được mã hóa là 1; `neutral or dissatisfied` là 0.
- Các điểm 0 trong biến dịch vụ được giữ để audit và không đưa vào mẫu điểm hợp lệ khi tính tỷ lệ điểm thấp.

## Bốn KPI chính

- Tổng hành khách: **25,976**.
- Tỷ lệ hài lòng: **43.90%**.
- Neutral hoặc dissatisfied: **14,573 người (56.10%)**.
- Tỷ lệ chậm đến trên 15 phút: **22.87%** trên các bản ghi có Arrival Delay hợp lệ.

## Chẩn đoán

- Dịch vụ có tỷ lệ điểm thấp cao nhất: **Inflight wifi service (43.63%)**.
- Dịch vụ có mức liên hệ Cramér's V cao nhất: **Online boarding (0.6200)**.

## Machine Learning

- Chế độ chính thức: chia nội bộ test thành development và holdout theo tỷ lệ 80/20, có Stratified 5-Fold CV trên development.
- Mô hình có Macro F1 CV cao nhất: **LightGBM**.
- Holdout Accuracy: **0.9598**.
- Holdout Macro F1: **0.9592**.
- Recall lớp 0: **0.9640**.
- ROC-AUC: **0.9947**.

## Giới hạn

1. Dữ liệu là khảo sát sau chuyến bay, nên mô hình không phải dự báo trước chuyến bay.
2. SHAP giải thích đóng góp vào dự đoán của mô hình, không chứng minh nguyên nhân.
3. Không có dữ liệu chi phí can thiệp nên Service Priority Matrix không đo ROI.
4. Không khái quát kết quả cho mọi hãng hàng không nếu chưa có dữ liệu đại diện và kiểm định ngoài mẫu.
