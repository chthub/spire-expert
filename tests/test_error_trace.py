"""诊断栈不携带可能有密钥的异常正文或源码。"""
from eval.error_trace import error_trace


def test_trace_contains_only_safe_locations():
    secret = "private-api-key-not-for-logs"
    try:
        raise ValueError(secret)
    except ValueError as exc:
        rows = error_trace(exc)
    assert rows and rows[-1]["function"] == "test_trace_contains_only_safe_locations"
    assert all(set(row) == {"file", "line", "function"} for row in rows)
    assert secret not in repr(rows)
