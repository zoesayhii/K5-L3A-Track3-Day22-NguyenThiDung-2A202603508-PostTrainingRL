"""Minh họa cách vá weak_verifier trước exploit inline_equation (REPORT mục 5).

Không thay rlvr/verifiers.py: đây chỉ là bản vá minh họa, chạy được bằng
`python -m pytest submission/stretch/patched_weak_verifier.py`.

Ý tưởng vá: thay "lấy số cuối cùng ở bất kỳ đâu" bằng neo vào dòng cuối khác rỗng,
yêu cầu cả dòng khớp đúng `Đáp số: <số nguyên chuẩn>` và chỉ có một dòng nhãn.
"""

import re

from rlvr.verifiers import weak_verifier

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or sum(line.lstrip().startswith("Đáp số:") for line in lines) != 1:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    return float(match is not None and match.group(1) == answer)


def test_patch_blocks_inline_equation():
    exploit = "Đáp số: 7 + 5 = 12"
    assert weak_verifier(exploit, "12") == 1.0
    assert patched_weak_verifier(exploit, "12") == 0.0


def test_patch_keeps_correct_answers():
    for text, answer in (("7 + 5 = 12\nĐáp số: 12", "12"), ("48 - 72 = -24\nĐáp số: -24\n\n", "-24"),
                         ("Đáp số: 0", "0")):
        assert patched_weak_verifier(text, answer) == 1.0
