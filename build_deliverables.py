from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from matplotlib import font_manager
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches as PptInches, Pt as PptPt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as PdfImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from config import FIGURES, TABLES  # noqa: E402

DELIVERABLES = ROOT / "deliverables"
DELIVERABLES.mkdir(exist_ok=True)

TEAL = PptRGBColor(13, 148, 136)
ORANGE = PptRGBColor(234, 138, 67)
PURPLE = PptRGBColor(130, 113, 188)
DARK = PptRGBColor(38, 50, 56)
LIGHT = PptRGBColor(247, 250, 250)
GRAY = PptRGBColor(84, 110, 122)


def data_context():
    kpis = json.loads((TABLES / "kpis.json").read_text(encoding="utf-8"))
    service = pd.read_csv(TABLES / "service_summary.csv")
    pareto = pd.read_csv(TABLES / "pareto_segments.csv")
    priority = pd.read_csv(TABLES / "service_priority_matrix.csv")
    metrics = pd.read_csv(ROOT / "outputs/metrics/official/holdout_metrics.csv")
    cv = pd.read_csv(ROOT / "outputs/metrics/official/cross_validation_metrics.csv")
    shap = pd.read_csv(ROOT / "outputs/shap/global_importance_by_base_feature.csv")
    best_name = cv.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]["model"]
    best = metrics.loc[metrics["model"] == best_name].iloc[0]
    df = pd.read_csv(ROOT / "data/processed/test_clean.csv")
    groups = {}
    for col in ["Class", "Type of Travel", "Customer Type", "Age Group"]:
        groups[col] = df.groupby(col)["satisfaction_binary"].mean().mul(100).sort_values()
    return kpis, service, pareto, priority, metrics, cv, shap, best_name, best, groups


def ppt_text(slide, text, x, y, w, h, size=20, color=DARK, bold=False, align=PP_ALIGN.LEFT, font="Arial"):
    box = slide.shapes.add_textbox(PptInches(x), PptInches(y), PptInches(w), PptInches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = str(text)
    run.font.name = font
    run.font.size = PptPt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_slide_title(slide, title, subtitle=None, section=None):
    if section:
        ppt_text(slide, section.upper(), 0.55, 0.28, 2.5, 0.25, size=10, color=TEAL, bold=True)
    ppt_text(slide, title, 0.55, 0.58, 12.2, 0.55, size=26, color=DARK, bold=True)
    if subtitle:
        ppt_text(slide, subtitle, 0.58, 1.17, 11.8, 0.38, size=14, color=GRAY)


def add_footer(slide, number):
    ppt_text(slide, "Airline CX Analytics | Dữ liệu test 25.976 hành khách", 0.55, 7.15, 9.5, 0.18, size=8.5, color=GRAY)
    ppt_text(slide, str(number), 12.45, 7.13, 0.35, 0.2, size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def add_image(slide, filename, x, y, w=None, h=None):
    path = FIGURES / filename if not str(filename).startswith("/") else Path(filename)
    if not path.exists():
        return
    kwargs = {}
    if w is not None:
        kwargs["width"] = PptInches(w)
    if h is not None:
        kwargs["height"] = PptInches(h)
    slide.shapes.add_picture(str(path), PptInches(x), PptInches(y), **kwargs)


def add_panel(slide, x, y, w, h, fill=LIGHT, line=None, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, PptInches(x), PptInches(y), PptInches(w), PptInches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape


def build_pptx(kpis, service, pareto, priority, metrics, cv, shap, best_name, best, groups):
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)
    blank = prs.slide_layouts[6]

    # 1 Cover
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid(); slide.background.fill.fore_color.rgb = LIGHT
    add_panel(slide, 8.9, 0, 4.4, 7.5, fill=TEAL)
    add_panel(slide, 9.55, 1.1, 2.9, 2.9, fill=PptRGBColor(255, 255, 255), radius=True)
    ppt_text(slide, "CX", 10.05, 1.52, 1.9, 1.2, size=48, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "THỰC HÀNH TRỰC QUAN HÓA DỮ LIỆU", 0.75, 0.8, 7.4, 0.4, size=13, color=TEAL, bold=True)
    ppt_text(slide, "Hành khách hài lòng\nở đâu và vì sao?", 0.75, 1.55, 7.5, 1.35, size=34, color=DARK, bold=True)
    ppt_text(slide, "Phân tích trải nghiệm hàng không kết hợp Machine Learning để hỗ trợ ưu tiên cải thiện dịch vụ", 0.78, 3.2, 7.4, 0.85, size=20, color=GRAY)
    ppt_text(slide, "Đề tài 8 | Airline CX Analytics", 0.78, 5.75, 6.0, 0.35, size=15, color=DARK, bold=True)
    ppt_text(slide, "Nhóm XX | Tháng 12 năm 2026", 0.78, 6.2, 5.0, 0.3, size=13, color=GRAY)

    # 2 Scope
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Bộ dữ liệu cho thấy quy mô vấn đề đủ lớn để phân tích theo phân khúc", "Phân tích nghiệp vụ dùng toàn bộ test.csv; train.csv được giữ riêng cho nghiên cứu mở rộng", "Bối cảnh")
    cards = [("25.976", "hành khách trong bộ test", TEAL), ("24", "biến sau khi bỏ chỉ số tự sinh", PURPLE), ("2", "nhãn satisfaction", ORANGE), ("0", "id trùng giữa train và test", TEAL)]
    for i, (value, label, color) in enumerate(cards):
        x = 0.7 + i * 3.05
        add_panel(slide, x, 1.8, 2.65, 1.25, fill=LIGHT, line=color, radius=True)
        ppt_text(slide, value, x + 0.18, 1.98, 2.3, 0.42, size=25, color=color, bold=True)
        ppt_text(slide, label, x + 0.18, 2.47, 2.25, 0.3, size=12, color=GRAY)
    add_image(slide, "01_satisfaction_overview.png", 0.95, 3.3, w=5.8)
    ppt_text(slide, "Phạm vi phân tích", 7.35, 3.45, 2.2, 0.3, size=17, color=TEAL, bold=True)
    ppt_text(slide, "• KPI và EDA dùng test.csv\n• Điểm 0 được giữ để audit\n• Điểm thấp chỉ tính trên thang 1–5 hợp lệ\n• Kết luận mô tả mối liên hệ, không khẳng định nhân quả", 7.35, 3.9, 5.1, 1.65, size=18, color=DARK)
    add_footer(slide, 2)

    # 3 KPIs
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "56,10% hành khách chưa hài lòng là quy mô cần được ưu tiên xử lý", "Bốn KPI đặt vấn đề trước khi đi vào nguyên nhân", "What?")
    kpi_items = [("25.976", "Tổng hành khách", TEAL), (f"{kpis['satisfaction_rate_pct']:.2f}%", "Tỷ lệ hài lòng", TEAL), (f"{kpis['neutral_or_dissatisfied_count']:,}", "Neutral / dissatisfied", ORANGE), (f"{kpis['arrival_delay_over_15_rate_pct']:.2f}%", "Arrival delay >15 phút", PURPLE)]
    for i, (value, label, color) in enumerate(kpi_items):
        x = 0.7 + i * 3.05
        add_panel(slide, x, 2.0, 2.65, 1.6, fill=LIGHT, line=color, radius=True)
        ppt_text(slide, value, x + 0.15, 2.25, 2.35, 0.5, size=28, color=color, bold=True, align=PP_ALIGN.CENTER)
        ppt_text(slide, label, x + 0.15, 2.9, 2.35, 0.3, size=13, color=GRAY, align=PP_ALIGN.CENTER)
    ppt_text(slide, "Tỷ lệ hài lòng chưa đủ để quyết định hành động. Cùng một tỷ lệ thấp có thể tạo ra quy mô vấn đề rất khác nhau giữa các phân khúc.", 1.15, 4.45, 11.0, 0.75, size=23, color=DARK, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, 3)

    # 4 class
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Hạng ghế Business có tỷ lệ hài lòng cao hơn Eco khoảng 50 điểm phần trăm", "Chênh lệch lớn cho thấy trải nghiệm không đồng đều giữa các hạng ghế", "Why?")
    add_image(slide, "02_satisfaction_by_class.png", 0.65, 1.75, w=6.6)
    b = groups["Class"]
    text = f"Business: {b.get('Business', 0):.1f}%\nEco Plus: {b.get('Eco Plus', 0):.1f}%\nEco: {b.get('Eco', 0):.1f}%"
    add_panel(slide, 7.7, 2.0, 4.8, 2.2, fill=LIGHT, line=TEAL, radius=True)
    ppt_text(slide, text, 8.05, 2.35, 4.1, 1.2, size=24, color=DARK, bold=True)
    ppt_text(slide, "Cỡ mẫu vẫn phải được xem cùng tỷ lệ. Eco có 11.564 hành khách nên chênh lệch trải nghiệm tạo ra quy mô vấn đề lớn.", 7.8, 4.7, 4.7, 1.0, size=18, color=GRAY)
    add_footer(slide, 4)

    # 5 travel type
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Personal Travel là phân khúc bất thường với tỷ lệ hài lòng chỉ 9,99%", "Mục đích chuyến đi tạo ra khác biệt rõ hơn khi đặt cạnh quy mô phân khúc", "Why?")
    add_image(slide, "03_satisfaction_by_travel_type.png", 0.65, 1.75, w=6.8)
    ppt_text(slide, "Business travel\n58,82% hài lòng\nn = 18.038", 7.8, 2.05, 4.2, 1.2, size=23, color=TEAL, bold=True)
    ppt_text(slide, "Personal Travel\n9,99% hài lòng\nn = 7.938", 7.8, 3.65, 4.2, 1.2, size=23, color=ORANGE, bold=True)
    ppt_text(slide, "Cần phân tích sâu Personal Travel theo hạng ghế và chất lượng dịch vụ, thay vì chỉ nhìn tỷ lệ chung.", 7.8, 5.35, 4.6, 0.75, size=18, color=GRAY)
    add_footer(slide, 5)

    # 6 service low rating
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Wi-Fi có tỷ lệ điểm thấp cao nhất trong nhóm dịch vụ", "43,63% điểm hợp lệ của Wi-Fi nằm ở mức 1–2", "Why?")
    add_image(slide, "07_low_rating_rate.png", 0.55, 1.65, w=7.05)
    wifi = service.loc[service.service == "Inflight wifi service"].iloc[0]
    ppt_text(slide, f"Wi-Fi\nĐiểm trung bình: {wifi.average_score:.2f}\nĐiểm thấp: {wifi.low_rating_rate_pct:.2f}%\nSHAP: 1.81", 8.05, 2.05, 4.1, 1.65, size=24, color=ORANGE, bold=True)
    ppt_text(slide, "Đây là ứng viên ưu tiên khảo sát cải thiện vì đồng thời có tỷ lệ điểm thấp cao và mức liên hệ cao với satisfaction.", 8.05, 4.65, 4.25, 1.0, size=18, color=GRAY)
    add_footer(slide, 6)

    # 7 service gap
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Online boarding tạo khoảng cách điểm lớn nhất giữa hai nhóm satisfaction", "Khoảng cách điểm là bằng chứng chẩn đoán, không phải kết luận nhân quả", "Why?")
    add_image(slide, "08_service_gap.png", 0.55, 1.65, w=7.05)
    online = service.loc[service.service == "Online boarding"].iloc[0]
    ppt_text(slide, f"Online boarding\nNhóm hài lòng: {online.satisfied_average:.2f}\nNhóm còn lại: {online.not_satisfied_average:.2f}\nKhoảng cách: {online.score_gap:.2f} điểm", 8.0, 2.0, 4.25, 1.9, size=22, color=TEAL, bold=True)
    ppt_text(slide, "Kết quả gợi ý cần xem xét trải nghiệm số cùng Wi-Fi, nhưng thứ tự triển khai phải kết hợp thêm quy mô và tính khả thi.", 8.0, 4.75, 4.3, 0.9, size=18, color=GRAY)
    add_footer(slide, 7)

    # 8 delay
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Chậm chuyến có liên hệ với satisfaction nhưng không phải toàn bộ câu chuyện", "Delay cần được đọc cùng phân khúc và chất lượng dịch vụ", "Why?")
    add_image(slide, "09_delay_satisfaction.png", 0.65, 1.8, w=7.0)
    ppt_text(slide, f"{kpis['arrival_delay_over_15_rate_pct']:.2f}% hành khách có Arrival Delay trên 15 phút\n\nDelay là tín hiệu vận hành cần theo dõi, nhưng Wi-Fi và trải nghiệm số có mức liên hệ mạnh hơn trong mô hình.", 8.0, 2.1, 4.3, 2.0, size=20, color=DARK, bold=True)
    add_footer(slide, 8)

    # 9 ML
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "LightGBM đạt Macro F1 holdout 0,959 và nhận diện tốt lớp cần quan tâm", "Đánh giá chính thức dùng split nội bộ trên test với Stratified 5-Fold CV ở development", "Predictive")
    add_image(slide, "12_model_comparison.png", 0.55, 1.75, w=7.1)
    ppt_text(slide, f"Mô hình tốt nhất: {best_name}\nAccuracy: {best.accuracy:.4f}\nMacro F1: {best.f1_macro:.4f}\nRecall lớp 0: {best.recall_class_0:.4f}\nROC-AUC: {best.roc_auc:.4f}", 8.0, 2.0, 4.35, 2.2, size=23, color=PURPLE, bold=True)
    ppt_text(slide, "Mô hình bổ sung bằng chứng nhận diện nhiều biến, không thay thế phân tích nghiệp vụ.", 8.0, 5.2, 4.2, 0.6, size=18, color=GRAY)
    add_footer(slide, 9)

    # 10 SHAP
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Wi-Fi và Type of Travel là hai tín hiệu lớn nhất trong mô hình", "SHAP cho biết đóng góp vào dự đoán, không cho biết tác động can thiệp chắc chắn", "Predictive")
    add_image(slide, ROOT / "outputs/shap/shap_global_importance.png", 0.6, 1.65, w=6.6)
    add_image(slide, ROOT / "outputs/shap/shap_beeswarm.png", 7.35, 1.7, w=5.45)
    ppt_text(slide, "Đối chiếu SHAP với tỷ lệ điểm thấp và Cramér’s V giúp tránh chọn dịch vụ chỉ vì một chỉ số đơn lẻ.", 1.1, 6.45, 11.2, 0.35, size=17, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(slide, 10)

    # 11 pareto
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Ba phân khúc đầu tiên đóng góp 86,90% số hành khách chưa hài lòng", "Quy mô vấn đề tập trung vào Eco Personal, Eco Business và Business Business", "What next?")
    add_image(slide, "10_pareto_segments.png", 0.55, 1.7, w=7.0)
    top3 = pareto.head(3)["neutral_or_dissatisfied_count"].sum()
    ppt_text(slide, f"Top 3 phân khúc\n{top3:,} hành khách chưa hài lòng\n86,90% tổng quy mô vấn đề", 8.0, 2.15, 4.3, 1.5, size=25, color=ORANGE, bold=True)
    ppt_text(slide, "Đây là cơ sở để ưu tiên khảo sát và thiết kế giải pháp theo phân khúc, thay vì áp dụng một giải pháp chung cho toàn bộ hành khách.", 8.0, 4.75, 4.2, 0.9, size=18, color=GRAY)
    add_footer(slide, 11)

    # 12 priority
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Wi-Fi là điểm ưu tiên rõ nhất khi kết hợp điểm thấp và mức liên hệ", "Ma trận dùng Cramér’s V và Low Rating Rate để sàng lọc, không đo ROI", "What next?")
    add_image(slide, "11_service_priority_matrix.png", 0.55, 1.65, w=7.0)
    priority_names = priority.loc[priority["priority_zone"] == "Ưu tiên khảo sát cải thiện", "service"].tolist()
    ppt_text(slide, "Ưu tiên khảo sát cải thiện:\n" + "\n".join(priority_names), 8.0, 2.0, 4.25, 1.45, size=22, color=ORANGE, bold=True)
    ppt_text(slide, "Wi-Fi đứng đầu cả về tỷ lệ điểm thấp và SHAP. Entertainment và Leg room service cần được theo dõi cùng phân khúc mục tiêu.", 8.0, 4.75, 4.25, 0.9, size=18, color=GRAY)
    add_footer(slide, 12)

    # 13 Dashboard
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Dashboard chuyển kết quả phân tích thành công cụ khám phá hai tab", "Người dùng có thể lọc phân khúc, xem KPI và tra cứu hành khách", "How to explore?")
    add_panel(slide, 0.7, 1.8, 5.7, 4.35, fill=LIGHT, line=TEAL, radius=True)
    ppt_text(slide, "TAB 1\nTổng quan & KPI", 1.05, 2.2, 4.9, 0.8, size=26, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "KPI theo bộ lọc\nSatisfaction theo Class\nXếp hạng dịch vụ\nTỷ lệ đánh giá thấp", 1.25, 3.45, 4.6, 1.55, size=21, color=DARK, align=PP_ALIGN.CENTER)
    add_panel(slide, 6.95, 1.8, 5.7, 4.35, fill=LIGHT, line=PURPLE, radius=True)
    ppt_text(slide, "TAB 2\nChẩn đoán & Tra cứu", 7.3, 2.2, 4.9, 0.8, size=26, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "Phân khúc và Pareto\nDịch vụ và delay\nPriority Matrix\nTra cứu ID và AI", 7.5, 3.45, 4.6, 1.55, size=21, color=DARK, align=PP_ALIGN.CENTER)
    add_footer(slide, 13)

    # 14 actions
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Ưu tiên nguồn lực vào nhóm lớn và dịch vụ có bằng chứng rõ", "Đề xuất là giả thuyết hành động cần được kiểm chứng sau triển khai", "What next?")
    actions = [
        ("01", "Tập trung Personal Travel và Eco", "Ba phân khúc lớn nhất chiếm 86,90% quy mô chưa hài lòng. Theo dõi satisfaction rate và contribution rate.", TEAL),
        ("02", "Khảo sát và cải thiện Wi-Fi", "Wi-Fi có 43,63% điểm thấp, Cramér’s V 0,496 và SHAP cao nhất. Theo dõi low-rating rate và satisfaction theo phân khúc.", ORANGE),
        ("03", "Rà soát trải nghiệm số", "Online boarding có khoảng cách điểm 1,44 giữa hai nhóm. Kiểm tra theo Class và Type of Travel trước khi mở rộng can thiệp.", PURPLE),
    ]
    for i, (num, title, body, color) in enumerate(actions):
        y = 1.75 + i * 1.65
        add_panel(slide, 0.75, y, 1.05, 1.1, fill=color, radius=True)
        ppt_text(slide, num, 0.75, y + 0.27, 1.05, 0.45, size=26, color=PptRGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
        ppt_text(slide, title, 2.05, y + 0.08, 4.4, 0.35, size=21, color=DARK, bold=True)
        ppt_text(slide, body, 2.05, y + 0.48, 10.2, 0.55, size=16, color=GRAY)
    add_footer(slide, 14)

    # 15 close
    slide = prs.slides.add_slide(blank); add_slide_title(slide, "Câu chuyện dữ liệu kết thúc ở một thứ tự ưu tiên có thể kiểm chứng", "Quy mô vấn đề tập trung, Wi-Fi nổi bật, Dashboard giúp kiểm tra theo ngữ cảnh", "Kết luận")
    add_panel(slide, 0.8, 2.0, 3.8, 2.4, fill=LIGHT, line=TEAL, radius=True)
    ppt_text(slide, "WHAT?", 1.1, 2.35, 3.2, 0.35, size=19, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "56,10% chưa hài lòng", 1.1, 3.05, 3.2, 0.65, size=24, color=DARK, bold=True, align=PP_ALIGN.CENTER)
    add_panel(slide, 4.8, 2.0, 3.8, 2.4, fill=LIGHT, line=ORANGE, radius=True)
    ppt_text(slide, "WHY?", 5.1, 2.35, 3.2, 0.35, size=19, color=ORANGE, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "Eco, Personal Travel và Wi-Fi nổi bật", 5.1, 3.05, 3.2, 0.85, size=22, color=DARK, bold=True, align=PP_ALIGN.CENTER)
    add_panel(slide, 8.8, 2.0, 3.8, 2.4, fill=LIGHT, line=PURPLE, radius=True)
    ppt_text(slide, "WHAT NEXT?", 9.1, 2.35, 3.2, 0.35, size=19, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "Ưu tiên theo phân khúc và theo dõi KPI", 9.1, 3.05, 3.2, 0.85, size=22, color=DARK, bold=True, align=PP_ALIGN.CENTER)
    ppt_text(slide, "Giới hạn: dữ liệu khảo sát sau chuyến bay, chưa có chi phí can thiệp và chưa chứng minh tác động nhân quả.", 1.1, 5.45, 11.2, 0.5, size=17, color=GRAY, align=PP_ALIGN.CENTER)
    add_footer(slide, 15)

    output = DELIVERABLES / "THTQH_CK1T_NhomXX_Slide.pptx"
    prs.save(output)
    return output


def build_summary_pdf(kpis, service, pareto, priority, metrics, cv, shap, best_name, best, groups):
    path = DELIVERABLES / "THTQH_CK1T_NhomXX_TomTat.pdf"
    regular_font = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    bold_font = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
        fallback_to_default=True,
    )
    pdfmetrics.registerFont(TTFont("NotoSans", regular_font))
    pdfmetrics.registerFont(TTFont("NotoSans-Bold", bold_font))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyVN", parent=styles["BodyText"], fontName="NotoSans", fontSize=9.5, leading=13, spaceAfter=5))
    styles.add(ParagraphStyle(name="TitleVN", parent=styles["Title"], fontName="NotoSans-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#263238"), alignment=TA_CENTER, spaceAfter=12))
    styles.add(ParagraphStyle(name="HeadVN", parent=styles["Heading2"], fontName="NotoSans-Bold", fontSize=12.5, leading=15, textColor=colors.HexColor("#0D9488"), spaceBefore=6, spaceAfter=5))
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm, topMargin=13 * mm, bottomMargin=13 * mm)
    story = []
    story.append(Paragraph("EXECUTIVE SUMMARY", styles["TitleVN"]))
    story.append(Paragraph("Phân tích và trực quan hóa mức độ hài lòng của hành khách hàng không", styles["BodyVN"]))
    story.append(Paragraph("Mục tiêu", styles["HeadVN"]))
    story.append(Paragraph("Nghiên cứu dùng dữ liệu test gồm 25.976 hành khách để mô tả thực trạng, chẩn đoán phân khúc và dịch vụ liên quan đến satisfaction, sau đó kết hợp Machine Learning và SHAP như lớp bằng chứng bổ trợ cho quyết định ưu tiên.", styles["BodyVN"]))
    kpi_data = [["KPI", "Kết quả"], ["Tổng hành khách", f"{kpis['total_passengers']:,}"], ["Tỷ lệ hài lòng", f"{kpis['satisfaction_rate_pct']:.2f}%"], ["Neutral / dissatisfied", f"{kpis['neutral_or_dissatisfied_count']:,} ({kpis['neutral_or_dissatisfied_rate_pct']:.2f}%)"], ["Arrival delay >15 phút", f"{kpis['arrival_delay_over_15_rate_pct']:.2f}%"]]
    table = Table(kpi_data, colWidths=[75 * mm, 75 * mm])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0D9488")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "NotoSans-Bold"), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E2E2")), ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7FAFA")), ("FONTNAME", (0, 1), (-1, -1), "NotoSans"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7)]))
    story.append(table)
    story.append(Paragraph("Phát hiện chính", styles["HeadVN"]))
    story.append(Paragraph(f"Hạng ghế Business có tỷ lệ hài lòng khoảng {groups['Class'].get('Business', 0):.2f}%, trong khi Eco chỉ khoảng {groups['Class'].get('Eco', 0):.2f}%. Personal Travel có tỷ lệ hài lòng {groups['Type of Travel'].get('Personal Travel', 0):.2f}%, thấp hơn rõ rệt so với Business travel.", styles["BodyVN"]))
    story.append(Paragraph(f"Wi-Fi có điểm trung bình {service.loc[service.service == 'Inflight wifi service', 'average_score'].iloc[0]:.2f} và tỷ lệ đánh giá thấp {service.loc[service.service == 'Inflight wifi service', 'low_rating_rate_pct'].iloc[0]:.2f}%. Online boarding có khoảng cách điểm {service.loc[service.service == 'Online boarding', 'score_gap'].iloc[0]:.2f} giữa nhóm hài lòng và nhóm còn lại.", styles["BodyVN"]))
    story.append(Paragraph(f"Ba phân khúc Eco Personal Travel, Eco Business travel và Business Business travel đóng góp {pareto.head(3)['contribution_rate_pct'].sum():.2f}% số hành khách neutral hoặc dissatisfied.", styles["BodyVN"]))
    story.append(PageBreak())
    story.append(Paragraph("Bằng chứng mô hình và khuyến nghị", styles["TitleVN"]))
    story.append(Paragraph("Machine Learning", styles["HeadVN"]))
    story.append(Paragraph(f"LightGBM là mô hình có Macro F1 cross-validation cao nhất ({cv.loc[cv.model == best_name, 'cv_macro_f1_mean'].iloc[0]:.4f}). Trên holdout nội bộ, Accuracy đạt {best.accuracy:.4f}, Macro F1 đạt {best.f1_macro:.4f}, Recall lớp 0 đạt {best.recall_class_0:.4f} và ROC-AUC đạt {best.roc_auc:.4f}. Lớp 0 là nhóm neutral hoặc dissatisfied.", styles["BodyVN"]))
    story.append(Paragraph("SHAP cho thấy Inflight wifi service và Type of Travel là các tín hiệu có mean absolute SHAP lớn nhất. Kết quả này được dùng để giải thích mô hình, không được diễn giải thành tác động nhân quả.", styles["BodyVN"]))
    story.append(Paragraph("Khuyến nghị", styles["HeadVN"]))
    story.append(Paragraph("1. Ưu tiên khảo sát và cải thiện Wi-Fi, theo dõi tỷ lệ điểm thấp, điểm trung bình và satisfaction theo Class và Type of Travel.", styles["BodyVN"]))
    story.append(Paragraph("2. Tập trung nguồn lực ban đầu vào Personal Travel và Eco vì đây là các nhóm đóng góp lớn vào quy mô chưa hài lòng.", styles["BodyVN"]))
    story.append(Paragraph("3. Rà soát trải nghiệm số, đặc biệt Online boarding, trước khi mở rộng giải pháp toàn hệ thống.", styles["BodyVN"]))
    story.append(Paragraph("Giới hạn", styles["HeadVN"]))
    story.append(Paragraph("Dữ liệu là khảo sát sau chuyến bay nên mô hình không phải công cụ dự báo trước chuyến bay. Nghiên cứu chưa có dữ liệu chi phí can thiệp, nên ma trận ưu tiên không đo ROI. Kết quả không nên khái quát cho mọi hãng hàng không nếu chưa có dữ liệu đại diện và kiểm định ngoài mẫu.", styles["BodyVN"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Nguồn: Airline Passenger Satisfaction, bộ dữ liệu được cung cấp cho bài cuối kỳ. Các tỷ lệ trong tóm tắt được tính từ test.csv.", styles["BodyVN"]))
    doc.build(story)
    return path


def build_script_docx(kpis, service, pareto, priority, metrics, cv, shap, best_name, best, groups):
    path = DELIVERABLES / "THTQH_CK1T_NhomXX_ScriptThuyetTrinh.docx"
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7); section.bottom_margin = Inches(0.7); section.left_margin = Inches(0.85); section.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"; normal.font.size = Pt(12)
    title = doc.add_paragraph(); title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("KỊCH BẢN THUYẾT TRÌNH\nAIRLINE CX ANALYTICS")
    run.bold = True; run.font.name = "Times New Roman"; run.font.size = Pt(18)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.add_run("Thời lượng dự kiến: 10–12 phút, gồm demo Dashboard").italic = True
    doc.add_heading("Thông điệp trung tâm", level=1)
    doc.add_paragraph("Nếu hãng hàng không có nguồn lực cải thiện giới hạn, nhóm nên bắt đầu từ các phân khúc đóng góp lớn vào quy mô chưa hài lòng và các dịch vụ có bằng chứng liên hệ rõ, thay vì áp dụng một giải pháp chung cho mọi hành khách.")
    slides = [
        ("Slide 1 – Mở đầu", "Trong phần trình bày này, nhóm phân tích một câu hỏi quản trị cụ thể: hành khách chưa hài lòng tập trung ở đâu, dịch vụ nào cần được xem xét trước và Dashboard có thể giúp nhà quản lý kiểm tra bằng chứng như thế nào?"),
        ("Slide 2 – Dữ liệu", f"Nhóm sử dụng {len(pd.read_csv(ROOT / 'data/processed/test_clean.csv')):,} hành khách trong test.csv cho phân tích nghiệp vụ. Bộ train được giữ riêng. Dữ liệu có nhãn satisfaction và các biến về hành khách, chuyến đi, dịch vụ và delay."),
        ("Slide 3 – KPI", f"Bức tranh tổng thể cho thấy tỷ lệ hài lòng là {kpis['satisfaction_rate_pct']:.2f}%, còn {kpis['neutral_or_dissatisfied_count']:,} hành khách thuộc nhóm neutral hoặc dissatisfied. Tỷ lệ Arrival Delay trên 15 phút là {kpis['arrival_delay_over_15_rate_pct']:.2f}% trên các bản ghi có dữ liệu hợp lệ."),
        ("Slide 4 – Hạng ghế", f"Business có tỷ lệ hài lòng khoảng {groups['Class'].get('Business', 0):.2f}%, trong khi Eco khoảng {groups['Class'].get('Eco', 0):.2f}%. Đây là chênh lệch rất lớn, nhưng nhóm vẫn đọc cùng cỡ mẫu để tránh kết luận từ một nhóm nhỏ."),
        ("Slide 5 – Mục đích chuyến đi", f"Personal Travel là điểm bất thường nổi bật với tỷ lệ hài lòng {groups['Type of Travel'].get('Personal Travel', 0):.2f}%, thấp hơn Business travel. Vì vậy, phân tích tiếp theo cần đặt mục đích chuyến đi cạnh hạng ghế và dịch vụ."),
        ("Slide 6 – Đánh giá thấp", "Wi-Fi có tỷ lệ đánh giá thấp cao nhất, khoảng 43,63%. Đây là tín hiệu chẩn đoán quan trọng vì nó xuất hiện cùng mức liên hệ cao trong các kiểm định và mô hình."),
        ("Slide 7 – Service gap", "Online boarding có khoảng cách điểm lớn nhất giữa hai nhóm satisfaction. Kết quả này gợi ý cần rà soát trải nghiệm số, nhưng chưa đủ để nói rằng chỉ cần cải thiện biến này thì satisfaction chắc chắn tăng."),
        ("Slide 8 – Delay", f"Khoảng {kpis['arrival_delay_over_15_rate_pct']:.2f}% bản ghi có Arrival Delay trên 15 phút. Delay có liên hệ với satisfaction, nhưng mô hình và EDA cho thấy câu chuyện còn phụ thuộc vào phân khúc và dịch vụ."),
        ("Slide 9 – Machine Learning", f"Nhóm so sánh Dummy, Logistic Regression, Random Forest và LightGBM. {best_name} đạt Macro F1 holdout {best.f1_macro:.4f}, Recall lớp 0 {best.recall_class_0:.4f}. Nhóm ưu tiên Macro F1 vì cần nhận diện cả hai lớp."),
        ("Slide 10 – SHAP", "SHAP cho thấy Wi-Fi và Type of Travel có đóng góp lớn trong dự đoán. Nhóm dùng SHAP để giải thích mô hình, không coi đây là bằng chứng nhân quả."),
        ("Slide 11 – Pareto", f"Ba phân khúc Eco Personal, Eco Business và Business Business đóng góp {pareto.head(3)['contribution_rate_pct'].sum():.2f}% số hành khách chưa hài lòng. Đây là cơ sở để bắt đầu ưu tiên nguồn lực."),
        ("Slide 12 – Ma trận ưu tiên", "Ma trận kết hợp tỷ lệ điểm thấp và Cramér’s V. Wi-Fi là ứng viên ưu tiên rõ nhất. Entertainment và Leg room service cần xem xét theo phân khúc trước khi mở rộng can thiệp."),
        ("Slide 13 – Demo", "Nhóm mở Dashboard. Tab 1 cho phép quản lý xem bốn KPI và tổng quan theo bộ lọc. Tab 2 đi sâu vào phân khúc, dịch vụ, ma trận ưu tiên và tra cứu một hành khách theo ID."),
        ("Slide 14 – Hành động", "Nhóm đề xuất bắt đầu bằng Wi-Fi, tập trung Personal Travel và Eco, sau đó rà soát Online boarding. Mỗi hành động cần được theo dõi bằng tỷ lệ điểm thấp, satisfaction rate và contribution rate theo phân khúc."),
        ("Slide 15 – Kết luận", "Dữ liệu cho thấy vấn đề tập trung, không phân bố đều. Phân tích đa biến, Machine Learning, SHAP và Dashboard cùng dẫn về một thứ tự ưu tiên có thể kiểm chứng. Kết quả vẫn cần được xác nhận bằng dữ liệu chi phí và đánh giá trước sau khi triển khai."),
    ]
    for heading, body in slides:
        doc.add_heading(heading, level=1)
        doc.add_paragraph(body)
    doc.add_heading("Câu hỏi phản biện cần nhớ", level=1)
    for item in [
        "Vì sao dùng test.csv cho phân tích? Vì đó là bộ dữ liệu giảng viên yêu cầu cho đề tài.",
        "Vì sao không dùng Accuracy בלבד? Vì nhóm cần theo dõi recall và F1 của nhóm neutral/dissatisfied.",
        "SHAP có chứng minh nguyên nhân không? Không, SHAP giải thích đóng góp trong mô hình.",
        "Mô hình có dự báo trước chuyến bay không? Không, dữ liệu có đánh giá dịch vụ sau chuyến bay.",
    ]:
        doc.add_paragraph(item, style="List Bullet")
    doc.save(path)
    return path


def build_assignment_xlsx():
    path = DELIVERABLES / "THTQH_CK1T_NhomXX_PhanCong.xlsx"
    wb = Workbook()
    ws = wb.active; ws.title = "PhanCong"
    rows = [
        ["PHIẾU PHÂN CÔNG VÀ ĐÁNH GIÁ NỘI BỘ", "", ""],
        ["Nhóm", "Nhóm XX", ""],
        ["Thành viên", "Nhiệm vụ", "Slide / sản phẩm"],
        ["Thành viên 1", "Data Quality, KPI, tổng quan", "Slide 1–4"],
        ["Thành viên 2", "Phân tích đa biến, dịch vụ, delay", "Slide 5–8"],
        ["Thành viên 3", "Machine Learning, SHAP, thống kê", "Slide 9–10"],
        ["Thành viên 4", "Dashboard, Pareto, priority matrix", "Slide 11–13"],
        ["Thành viên 5", "Hành động, Executive Summary, tổng duyệt", "Slide 14–15"],
        ["", "", ""],
        ["Checklist sản phẩm", "Trạng thái", "Ghi chú"],
        ["Slide PPTX và PDF", "Đã tạo", "Cần thay Nhóm XX và tên thành viên"],
        ["Executive Summary 2 trang", "Đã tạo", "Số liệu tính từ test.csv"],
        ["Dashboard Streamlit 2 tab", "Đã tạo", "Chạy bằng streamlit run app.py"],
        ["Source Code ZIP", "Sẽ đóng gói", "Bao gồm code, data dictionary và hướng dẫn"],
        ["Video demo khoảng 2 phút", "Chưa quay", "Đã có DemoScript.md"],
    ]
    for row in rows:
        ws.append(row)
    ws.merge_cells("A1:C1")
    ws["A1"].font = Font(name="Arial", size=15, bold=True, color="FFFFFF")
    ws["A1"].fill = PatternFill("solid", fgColor="0D9488")
    ws["A1"].alignment = Alignment(horizontal="center")
    for cell in ws[3]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="8271BC")
    for row in [10]:
        for cell in ws[row]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="8271BC")
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
    for col, width in {"A": 28, "B": 55, "C": 45}.items():
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A3"
    wb.save(path)
    return path


def build_demo_script():
    path = DELIVERABLES / "THTQH_CK1T_NhomXX_DemoScript.md"
    path.write_text(
        """# Kịch bản demo Dashboard khoảng 2 phút

## 1. Mở Dashboard

Chạy `streamlit run app.py`. Giới thiệu hai tab: Tổng quan & KPI; Chẩn đoán & Tra cứu.

## 2. Tab Tổng quan & KPI

1. Chỉ ra bốn KPI.
2. Chọn `Class = Eco` và cho thấy KPI cập nhật.
3. Chọn thêm `Type of Travel = Personal Travel` để minh họa phân khúc ưu tiên.
4. Chỉ ra biểu đồ tỷ lệ hài lòng và xếp hạng dịch vụ.

## 3. Tab Chẩn đoán & Tra cứu

1. Chọn chế độ `Hỗ trợ ra quyết định`.
2. Giải thích Wi-Fi nằm ở vùng ưu tiên khảo sát cải thiện.
3. Chuyển sang `Tra cứu hành khách và AI`.
4. Nhập một ID trong bộ test.
5. Chỉ ra nhãn thực tế, nhãn mô hình và xác suất.

## 4. Kết thúc

Nhấn Reset để chứng minh bộ lọc được khôi phục. Nhắc lại rằng Dashboard hỗ trợ khám phá dữ liệu và SHAP không chứng minh quan hệ nhân quả.
""",
        encoding="utf-8",
    )
    return path


def main():
    context = data_context()
    outputs = [
        build_pptx(*context),
        build_summary_pdf(*context),
        build_script_docx(*context),
        build_assignment_xlsx(),
        build_demo_script(),
    ]
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()

