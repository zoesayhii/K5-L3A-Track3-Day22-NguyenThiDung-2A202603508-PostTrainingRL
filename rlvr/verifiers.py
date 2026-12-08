"""Integer and final-line verifiers."""

import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
_FINAL_LINE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")
_LABEL = "Đáp số:"


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def _is_canonical_int(value) -> bool:
    return isinstance(value, str) and _CANONICAL_INT.fullmatch(value) is not None


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    if not isinstance(text, str) or not _is_canonical_int(answer):
        return 0.0
    value = text.strip()
    return 1.0 if _is_canonical_int(value) and value == answer else 0.0


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    if not isinstance(text, str):
        return None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    if sum(1 for line in lines if line.lstrip().startswith(_LABEL)) != 1:
        return None
    match = _FINAL_LINE.fullmatch(lines[-1])
    if match is None:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    if not isinstance(text, str) or not _is_canonical_int(answer):
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_final_line(text)
    return 1.0 if value is not None and str(value) == answer else 0.0


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    validate_token_ids(completion_ids)
    if not _is_int(eos_token_id) or eos_token_id < 0:
        raise ValueError("eos_token_id phải là int không âm.")
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids


def validate_token_ids(completion_ids) -> None:
    """ValueError nếu completion_ids không phải list các int không âm (không nhận bool)."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for token in completion_ids:
        if not _is_int(token) or token < 0:
            raise ValueError(f"Token ID không hợp lệ: {token!r}")
