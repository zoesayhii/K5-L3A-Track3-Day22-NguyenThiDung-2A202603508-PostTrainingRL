"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _require(row, key, kind):
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"Thiếu trường {key}.")
    value = row[key]
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {key} sai kiểu.")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        _require(row, "label", bool)
        _require(row, "truncated", bool)
        _require(row, "text", str)
        _require(row, "answer", str)
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    family_of: dict[str, str] = {}
    deltas: dict[str, list[float]] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if _require(row, "checkpoint", str) != "dapo" or _require(row, "greedy", bool):
            continue
        task_id = _require(row, "id", str)
        family = _require(row, "family", str)
        sample_idx = _require(row, "sample_idx", int)
        text = _require(row, "text", str)
        answer = _require(row, "answer", str)
        truncated = _require(row, "truncated", bool)
        if family_of.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        if (task_id, sample_idx) in seen:
            raise ValueError(f"Trùng mẫu {task_id}/{sample_idx}.")
        seen.add((task_id, sample_idx))
        deltas.setdefault(task_id, []).append(
            weak_verifier(text, answer) - verify_final_line(text, answer, truncated))
    per_family: dict[str, list[float]] = {}
    for task_id in sorted(deltas):
        values = deltas[task_id]
        per_family.setdefault(family_of[task_id], []).append(sum(values) / len(values))
    return {family: sum(v) / len(v) for family, v in sorted(per_family.items())}
