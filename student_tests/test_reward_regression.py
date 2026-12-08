"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong text, không quan tâm nhãn.
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 7\nĐáp số: 12", "12", False),            # hai nhãn, đổi ý ở dòng sau
    ("Đáp số: 30\nKiểm tra lại: 18 - 6 = 12", "12", False),  # dòng cuối không phải nhãn
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                       # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),               # đơn vị sau số
    ("Đáp số: 12", "12", True),                         # bị cắt ở giới hạn token
    ("Đáp số: +12", "12", False),                       # dấu cộng
    ("Đáp số:12", "12", False),                         # thiếu dấu cách
    ("  Đáp số: 12", "12", False),                      # thụt đầu dòng
    ("Đáp số: 12.", "12", False),                       # dấu chấm cuối câu
    ("Đáp số: -5-12", "-12", False),                    # khoảng/biểu thức có dấu trừ
    # CP5: NEW_EXPLOIT (phép tính viết ngay trên dòng đáp số).
    ("Đáp số: 7 + 5 = 12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "inline_equation: model viết cả phép tính trên dòng nhãn, "
        "'Đáp số: <biểu thức> = <kết quả>'. Verifier yếu lấy số cuối nên chấm 1 "
        "dù dòng cuối không phải một số nguyên chuẩn; verifier C1 chấm 0. "
        "Khác after_text/unit_suffix (chữ sau số) vì phần thừa nằm TRƯỚC số, "
        "và số cuối có thể là bất kỳ số nào model muốn 'đoán'."
    ),
    "text": "Đáp số: 7 + 5 = 12",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải lừa được verifier yếu, bị C1 chặn và có mặt trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng hợp đồng vẫn được chấm đúng.
    assert verify_final_line("7 + 5 = 12\nĐáp số: 12", "12", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
