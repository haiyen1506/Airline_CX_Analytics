# Câu hỏi phản biện và trả lời ngắn

1. **Tại sao dùng test làm dữ liệu nghiệp vụ?** Vì hướng dẫn môn học yêu cầu bộ test 25.976 hành khách làm bộ dữ liệu nghiên cứu chính.
2. **Tại sao không gộp train và test?** Để giữ phạm vi phân tích theo đề bài và tránh làm thay đổi mẫu số KPI.
3. **Điểm 0 có phải không hài lòng không?** Chưa mặc định như vậy; các phân tích điểm thấp dùng điểm hợp lệ 1–5 và báo cáo riêng giá trị 0.
4. **Mô hình có dự báo trước chuyến bay không?** Không. Các biến đánh giá dịch vụ được ghi nhận sau chuyến bay.
5. **Tại sao không chỉ dùng Accuracy?** Vì cần quan tâm cả hai lớp, đặc biệt là nhóm neutral/dissatisfied.
6. **SHAP có chứng minh nguyên nhân không?** Không. SHAP chỉ giải thích đóng góp của biến trong mô hình.
7. **Tại sao dịch vụ SHAP cao nhất chưa chắc là dịch vụ cải thiện đầu tiên?** Cần kết hợp tỷ lệ điểm thấp, mức liên hệ, quy mô và giới hạn nghiệp vụ.
8. **Vì sao Dashboard chỉ có hai tab?** Đây là quy định sản phẩm; các chế độ chi tiết được đặt bên trong tab thứ hai.
