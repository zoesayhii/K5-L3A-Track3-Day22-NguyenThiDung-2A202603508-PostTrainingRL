"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, validate_token_ids, verify_final_line


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _contents(completions) -> list[str]:
    """Lấy content của từng completion hội thoại; cấu trúc sai gây ValueError."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    contents = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("Mỗi completion phải là list một message có content kiểu str.")
        contents.append(completion[0]["content"])
    return contents


def _eos_set(eos_token_id, eos_token_ids) -> set[int]:
    eos = set()
    candidates = [] if eos_token_id is None else [eos_token_id]
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple)):
            raise ValueError("eos_token_ids phải là list hoặc None.")
        candidates.extend(eos_token_ids)
    for token in candidates:
        if not _is_int(token) or token < 0:
            raise ValueError(f"EOS không hợp lệ: {token!r}")
        eos.add(token)
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    contents = _contents(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer và completion_ids phải là list.")
    if not len(contents) == len(answer) == len(completion_ids):
        raise ValueError("Ba list completions, answer, completion_ids phải cùng độ dài.")
    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    eos = _eos_set(kwargs.get("eos_token_id"), kwargs.get("eos_token_ids"))
    scores = []
    for text, ans, ids in zip(contents, answer, completion_ids):
        validate_token_ids(ids)
        truncated = len(ids) >= max_len and not any(token in eos for token in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _contents(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not _is_int(cache) or not 1 <= cache <= max_len:
        raise ValueError("cache phải là int trong [1, max_len].")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token.")
    start = max_len - cache
    penalties = []
    for ids in completion_ids:
        validate_token_ids(ids)
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length <= max_len:
            penalties.append((start - length) / cache)
        else:
            penalties.append(-1.0)
    return penalties
