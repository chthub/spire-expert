"""纯 mock HTTP 回归；不读取真实密钥，不访问本地或外部服务。"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import pytest

httpx = pytest.importorskip("httpx")  # 本地撰写者实验的可选依赖

from datagen.knowledge import writer_local as module

SECRET = "test-only-secret-never-log"


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    # 临时receipt留在本地盘，避免NFS目录项延迟导致清理时ENOTEMPTY。
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def endpoint(workspace):
    key = workspace / "fake-key"
    key.write_text(SECRET)
    return module.Endpoint(
        "http://mock.invalid/v1", "test-model", key, "http://mock.invalid/health"
    )


def claim(text: str = "伤害为 x + 1。", identity: str = "old") -> dict[str, Any]:
    return {
        "id": identity,
        "text": text,
        "evidence_ids": ["e1"],
        "check_ids": [],
        "check_specs": [{"template": "damage", "expected": -1}],
        "qa": {"question": "伤害如何计算？", "answer": "x + 1。"},
        "exam": {
            "question": "结果是什么？",
            "options": {"A": "x+1", "B": "x-1", "C": "0", "D": "1"},
            "answer": "A",
        },
    }


def draft(
    claims=None, identity="ENTITY", summary="保留材料中的概括。"
) -> dict[str, Any]:
    return {
        "documents": [
            {
                "entity_id": identity,
                "summary": summary,
                "claims": [claim()] if claims is None else claims,
            }
        ]
    }


def requests() -> list[dict[str, Any]]:
    return [
        {
            "id": "batch/零",
            "messages": [
                {"role": "system", "content": "同一精简prompt"},
                {"role": "user", "content": "五实体材料"},
            ],
        }
    ]


def completion(content=None, *, finish="stop", usage=True) -> dict[str, Any]:
    value: dict[str, Any] = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(draft(), ensure_ascii=False)
                    if content is None
                    else content,
                    "reasoning": "不要保存此推理文本",
                },
                "finish_reason": finish,
            }
        ],
    }
    if usage:
        value["usage"] = {
            "prompt_tokens": 100,
            "completion_tokens": 321,
            "total_tokens": 421,
            "completion_tokens_details": {"reasoning_tokens": 210},
        }
    return value


def mock_async(monkeypatch, handler):
    """真实 httpx 客户端＋MockTransport；验证无代理、900秒、无重试。"""
    real_client = httpx.AsyncClient
    options = []

    def transport(**kwargs):
        assert kwargs == {"retries": 0, "trust_env": False}
        return httpx.MockTransport(handler)

    def client(**kwargs):
        options.append(kwargs)
        assert kwargs["timeout"] == 900
        assert kwargs["trust_env"] is False
        return real_client(**kwargs)

    monkeypatch.setattr(module.httpx, "AsyncHTTPTransport", transport)
    monkeypatch.setattr(module.httpx, "AsyncClient", client)
    return options


def test_load_existing_endpoint_without_key_read():
    value = module.load_endpoint(module.ROOT / "runtime/qwen27b/ENDPOINT.md")
    assert value.base_url.startswith("http")
    assert value.health_url.endswith("/health")
    assert value.model
    assert value.api_key_file.name == "api-key"
    assert SECRET not in repr(value)


@pytest.mark.parametrize("table", [False, True])
def test_load_explicit_values_no_address_defaults(workspace, table):
    rows = [
        ("OpenAI base URL", "http://another.invalid:8000/custom/v1"),
        ("模型名", "alternate"),
        ("API key 文件", "fake-key"),
        ("健康检查", "http://another.invalid:8000/ready"),
    ]
    path = workspace / "ENDPOINT.md"
    path.write_text(
        "\n".join(f"| {k} | `{v}` |" if table else f"- **{k}**: `{v}`" for k, v in rows)
    )
    value = module.load_endpoint(path)
    assert value.base_url == rows[0][1]
    assert value.model == "alternate"
    assert value.api_key_file == workspace / "fake-key"
    assert value.health_url == rows[3][1]


@pytest.mark.parametrize(
    "body",
    [
        "模型名: test",
        "base_url: http://a/v1\nbase_url: http://b/v1",
        "base_url: http://user:secret@a/v1\nmodel: m\napi_key_file: key\nhealth_url: http://a/health",
    ],
)
def test_endpoint_missing_conflicting_or_credentials_rejected(workspace, body):
    path = workspace / "invalid.md"
    path.write_text(body)
    with pytest.raises(ValueError):
        module.load_endpoint(path)


@pytest.mark.parametrize(
    "health_status,models_status,model,ok",
    [
        (200, 200, "test-model", True),
        (503, 200, "test-model", False),
        (200, 401, "test-model", False),
        (200, 200, "other", False),
    ],
)
def test_health_authenticated_models(
    monkeypatch, endpoint, health_status, models_status, model, ok, caplog
):
    seen = []
    real = httpx.Client

    def handler(request):
        seen.append(request)
        if request.url.path == "/health":
            assert "authorization" not in request.headers
            return httpx.Response(health_status)
        assert request.headers["Authorization"] == f"Bearer {SECRET}"
        return httpx.Response(models_status, json={"data": [{"id": model}]})

    def client(**kwargs):
        assert kwargs == {"timeout": 900, "trust_env": False}
        return real(**kwargs, transport=httpx.MockTransport(handler))

    monkeypatch.setattr(module.httpx, "Client", client)
    result = module.health_check(endpoint)
    assert result["ok"] is ok
    assert len(seen) == 2
    assert result["models_authenticated"] is (models_status == 200)
    assert SECRET not in json.dumps(result) + caplog.text


def test_health_network_and_json_errors_are_sanitized(monkeypatch, endpoint):
    real = httpx.Client

    def handler(request):
        if request.url.path == "/health":
            raise httpx.ConnectError(f"Authorization: Bearer {SECRET}", request=request)
        return httpx.Response(200, text=SECRET)

    monkeypatch.setattr(
        module.httpx,
        "Client",
        lambda **kw: real(**kw, transport=httpx.MockTransport(handler)),
    )
    result = module.health_check(endpoint)
    assert result["health"]["kind"] == "ConnectionError"
    assert result["models"]["kind"] == "ClientError"
    assert not result["ok"]
    assert SECRET not in json.dumps(result)


def test_three_samples_concurrency_parameters_raw_usage_no_tools(
    monkeypatch, workspace, endpoint, caplog, capsys
):
    caplog.set_level("DEBUG")
    active, peak = 0, 0
    bodies = []

    async def handler(request):
        nonlocal active, peak
        assert request.headers["Authorization"] == f"Bearer {SECRET}"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        bodies.append(body)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005)
        active -= 1
        return httpx.Response(200, json=completion())

    options = mock_async(monkeypatch, handler)
    inputs = requests() + [{**requests()[0], "id": "batch-two"}]
    original = copy.deepcopy(inputs)
    output = workspace / "run"
    results = asyncio.run(module.run_writers(inputs, output, endpoint, concurrency=2))
    assert len(results) == len(bodies) == 6
    assert peak == 2
    assert len(options) == 1
    assert inputs == original
    assert [r["sample"] for r in results] == [0, 1, 2, 0, 1, 2]
    for body in bodies:
        assert "tools" not in body and "tool_choice" not in body
        assert body["temperature"] == 1.0
        assert body["top_p"] == 0.95
        assert body["top_k"] == 20
        assert body["presence_penalty"] == 0
        assert body["max_tokens"] == 16384
        assert body["chat_template_kwargs"] == {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        }
        assert body["messages"] == inputs[0]["messages"]
        assert SECRET not in json.dumps(body)
    for result in results:
        assert result["status"] == "success"
        assert result["usage"]["completion_tokens"] == 321  # 包含思考，不能减去210。
        assert result["usage"]["completion_tokens_details"]["reasoning_tokens"] == 210
        assert result["raw_content"] == completion()["choices"][0]["message"]["content"]
        assert 0 <= result["latency_seconds"] <= result["wall_seconds"]
        assert result["ended_at"] >= result["started_at"]
    saved = json.loads((output / "results.json").read_text())
    assert saved["results"] == results
    assert len(list((output / "receipts").glob("*.json"))) == 6
    artifacts = "".join(p.read_text() for p in output.rglob("*.json"))
    assert SECRET not in artifacts + caplog.text + capsys.readouterr().out
    assert "不要保存此推理文本" not in artifacts
    assert "Authorization" not in artifacts
    with pytest.raises(ValueError, match="已有执行记录"):
        asyncio.run(module.run_writers(inputs, output, endpoint))
    assert len(bodies) == 6


@pytest.mark.parametrize(
    "fields,present,chars",
    [
        ({"reasoning": "思考正文"}, True, 4),
        ({"reasoning_content": "另一正文"}, True, 4),
        ({"reasoning": "", "reasoning_content": "后备"}, True, 2),
        ({"reasoning": None}, False, 0),
        ({}, False, 0),
    ],
)
def test_reasoning_presence_chars_without_text_or_token_estimate(
    monkeypatch, workspace, endpoint, fields, present, chars
):
    value = completion(usage=False)
    message = value["choices"][0]["message"]
    message.pop("reasoning")
    message.update(fields)
    mock_async(monkeypatch, lambda request: httpx.Response(200, json=value))
    results = asyncio.run(
        module.run_writers(requests(), workspace / "reasoning", endpoint, samples=1)
    )
    assert results[0]["reasoning_present"] is present
    assert results[0]["reasoning_chars"] == chars
    assert results[0]["usage"] is None
    assert "reasoning_tokens" not in results[0]
    assert "思考正文" not in json.dumps(results, ensure_ascii=False)
    assert "另一正文" not in json.dumps(results, ensure_ascii=False)


def test_bad_json_truncation_missing_usage_kept(monkeypatch, workspace, endpoint):
    values = [
        completion("{broken"),
        completion("{unfinished", finish="length"),
        completion(usage=False),
    ]

    async def handler(request):
        return httpx.Response(200, json=values[json.loads(request.content)["seed"]])

    mock_async(monkeypatch, handler)
    results = asyncio.run(module.run_writers(requests(), workspace / "bad", endpoint))
    assert [r["status"] for r in results] == ["bad_json", "truncated", "success"]
    assert results[0]["raw_content"] == "{broken"
    assert results[1]["raw_content"] == "{unfinished"
    assert results[1]["finish_reason"] == "length"
    assert results[0]["usage"]["completion_tokens"] == 321
    assert results[2]["usage"] is None


@pytest.mark.parametrize(
    "value,status",
    [
        (completion("[]"), "invalid_schema"),
        (completion("", usage=False), "empty_content"),
        ({"choices": [], "usage": None}, "empty_choices"),
        ({"missing": "choices"}, "invalid_response"),
        (completion("{}", finish="content_filter"), "incomplete"),
    ],
)
def test_other_api_success_failures_preserved(
    monkeypatch, workspace, endpoint, value, status
):
    mock_async(monkeypatch, lambda request: httpx.Response(200, json=value))
    results = asyncio.run(
        module.run_writers(requests(), workspace / "other", endpoint, samples=1)
    )
    assert results[0]["status"] == status
    assert results[0]["usage"] == value.get("usage")
    if value.get("choices"):
        assert results[0]["raw_content"] == value["choices"][0]["message"]["content"]


@pytest.mark.parametrize("kind", ["status", "timeout", "connection"])
def test_api_errors_no_retry_no_header_or_token_persistence(
    monkeypatch, workspace, endpoint, kind, caplog, capsys
):
    caplog.set_level("DEBUG")
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if kind == "status":
            return httpx.Response(
                401, json={"error": SECRET}, headers={"x-secret": SECRET}
            )
        error = httpx.ReadTimeout if kind == "timeout" else httpx.ConnectError
        raise error(f"header Authorization: Bearer {SECRET}", request=request)

    mock_async(monkeypatch, handler)
    output = workspace / "error"
    results = asyncio.run(module.run_writers(requests(), output, endpoint))
    assert calls == 3
    for result in results:
        assert result["status"] == ("http_error" if kind == "status" else "api_error")
        assert result["usage"] is None and result["raw_content"] is None
        assert result["reasoning_present"] is None
        assert result["reasoning_chars"] is None
        assert result["error"]["http_status"] == (401 if kind == "status" else None)
    artifacts = "".join(p.read_text() for p in output.rglob("*.json"))
    assert SECRET not in artifacts + caplog.text + capsys.readouterr().out
    assert "Authorization" not in artifacts
    merged = module.merge_samples(results, ["ENTITY"])
    assert merged["metadata"]["status"] == "failed"
    assert merged["metadata"]["successful_samples"] == 0
    assert merged["metadata"]["missing_entity_ids"] == ["ENTITY"]
    assert merged["documents"] == []
    with pytest.raises(ValueError):
        asyncio.run(module.run_writers(requests(), output, endpoint))
    assert calls == 3


def test_non_thinking_recommended_sampling(monkeypatch, workspace, endpoint):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=completion())

    mock_async(monkeypatch, handler)
    asyncio.run(
        module.run_writers(
            requests(), workspace / "off", endpoint, samples=1, thinking=False
        )
    )
    body = bodies[0]
    assert body["temperature"] == 0.7 and body["top_p"] == 0.8
    assert body["presence_penalty"] == 1.5 and body["top_k"] == 20
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_preexisting_receipt_even_without_marker_blocks(workspace, endpoint):
    output = workspace / "orphan"
    (output / "receipts").mkdir(parents=True)
    (output / "receipts" / "started.json").write_text('{"status":"started"}')
    with pytest.raises(ValueError, match="已有receipt"):
        asyncio.run(module.run_writers(requests(), output, endpoint))


@pytest.mark.parametrize(
    "kwargs", [{"samples": 0}, {"concurrency": 0}, {"max_tokens": 0}]
)
def test_invalid_options_no_receipts(workspace, endpoint, kwargs):
    output = workspace / "invalid"
    with pytest.raises(ValueError):
        asyncio.run(module.run_writers(requests(), output, endpoint, **kwargs))
    assert not output.exists()


def test_invalid_requests_and_output_no_network(workspace, endpoint):
    with pytest.raises(ValueError, match="输出必须"):
        asyncio.run(
            module.run_writers(requests(), module.ROOT / "data/not-allowed", endpoint)
        )
    for inputs in (
        [],
        requests() * 2,
        [
            {
                "id": "a",
                "messages": [{"role": "user", "content": "x", "api_key": SECRET}],
            }
        ],
    ):
        with pytest.raises(ValueError):
            asyncio.run(module.run_writers(inputs, workspace / "invalid", endpoint))


def sample(value, number=0):
    return {
        "status": "success",
        "parsed": value,
        "request_id": "batch",
        "sample": number,
    }


def test_merge_nfkc_whitespace_only_preserves_all_fields_and_provenance():
    first = claim("伤害为 ｘ ＋ １。", "original")
    second = claim("伤害为\n x   +  1。", "different")
    second["evidence_ids"] = ["e2"]
    second["check_specs"] = [{"template": "other", "expected": 7}]
    second["qa"]["answer"] = "完整保留另一个答案。"
    second["exam"]["answer"] = "B"
    inputs = [
        sample(draft([first]), 0),
        sample(draft([second], summary="不能拼接这个概括。"), 1),
    ]
    before = copy.deepcopy(inputs)
    merged = module.merge_samples(inputs, ["ENTITY"])
    assert inputs == before
    doc = merged["documents"][0]
    assert doc["summary"] == "保留材料中的概括。"
    assert doc["claims"] == [{**first, "id": "c001"}]
    meta = merged["metadata"]
    assert meta["status"] == "success"
    assert meta["duplicates"][0]["claim"] == second
    assert meta["duplicates"][0]["merged_id"] == "c001"
    assert meta["provenance"][0]["original_id"] == "original"


def test_merge_math_negation_numbers_and_semantic_variants_are_distinct():
    texts = [
        "x + 1",
        "x - 1",
        "x − 1",
        "x < 1",
        "x > 1",
        "x ≤ 1",
        "x ≥ 1",
        "x + 2",
        "会造成伤害。",
        "不会造成伤害。",
        "造成伤害。",
        "造成生命损失。",
    ]
    claims = [claim(t, str(i)) for i, t in enumerate(texts)]
    merged = module.merge_samples([sample(draft(claims))], ["ENTITY"])
    saved = merged["documents"][0]["claims"]
    assert [c["text"] for c in saved] == texts
    assert [c["id"] for c in saved] == [f"c{i:03d}" for i in range(1, len(texts) + 1)]
    assert merged["metadata"]["duplicates"] == []


def test_merge_per_entity_ids_expected_order_partial_and_invalid_samples():
    a, b = draft(identity="A"), draft(identity="B")
    result = module.merge_samples(
        [
            sample(a),
            {"status": "truncated", "parsed": b},
            sample(b),
            {"status": "success", "parsed": []},
        ],
        ["B", "A", "MISSING"],
    )
    assert [d["entity_id"] for d in result["documents"]] == ["B", "A"]
    assert all(d["claims"][0]["id"] == "c001" for d in result["documents"])
    assert result["metadata"]["status"] == "incomplete"
    assert result["metadata"]["missing_entity_ids"] == ["MISSING"]
    assert len(result["metadata"]["rejected"]) == 2


@pytest.mark.parametrize(
    "wrapper", [" \n```json\n{body}\n```\n ", "```\n{body}\n```", " \t{body}\n"]
)
def test_normalize_complete_json_fence_recovers_without_mutating_receipt(wrapper):
    value = draft([claim("数学符号 x − 1 与 x + 1 保持原样。")])
    raw = wrapper.format(body=json.dumps(value, ensure_ascii=False))
    receipt = {
        "status": "bad_json",
        "parsed": None,
        "raw_content": raw,
        "finish_reason": "stop",
        "request_id": "batch",
        "sample": 1,
        "usage": {"completion_tokens": 321},
    }
    original = copy.deepcopy(receipt)
    normalized = module.normalize_results([receipt])
    assert receipt == original
    assert normalized[0]["status"] == "bad_json"
    assert normalized[0]["parsed"] is None
    assert normalized[0]["raw_content"] == raw
    assert normalized[0]["normalized_status"] == "success"
    assert normalized[0]["normalized_parsed"] == value
    assert module.normalize_results(normalized) == normalized
    merged = module.merge_samples(normalized, ["ENTITY"])
    assert merged["metadata"]["successful_samples"] == 1
    assert merged["metadata"]["status"] == "success"
    assert (
        merged["documents"][0]["claims"][0]["text"]
        == value["documents"][0]["claims"][0]["text"]
    )
    truncated = {**receipt, "status": "truncated", "finish_reason": "length"}
    assert module.normalize_results([truncated])[0]["normalized_status"] == "truncated"


@pytest.mark.parametrize("extra_bracket", ["}", "]"])
def test_normalize_real_broken_json_stays_failed_without_bracket_repair(extra_bracket):
    raw = (
        "```json\n" + json.dumps(draft(), ensure_ascii=False) + extra_bracket + "\n```"
    )
    receipt = {
        "status": "bad_json",
        "parsed": None,
        "raw_content": raw,
        "finish_reason": "stop",
    }
    original = copy.deepcopy(receipt)
    with pytest.raises(ValueError):
        module.parse_json_content(raw)
    normalized = module.normalize_results([receipt])
    assert receipt == original
    assert normalized[0]["raw_content"] == raw
    assert normalized[0]["status"] == normalized[0]["normalized_status"] == "bad_json"
    assert normalized[0]["normalized_parsed"] is None
    merged = module.merge_samples(normalized, ["ENTITY"])
    assert merged["documents"] == []
    assert merged["metadata"]["status"] == "failed"
    assert merged["metadata"]["successful_samples"] == 0


def test_merge_empty_is_not_candidate_success_and_first_nonempty_summary():
    values = [sample(draft([], summary="")), sample(draft([], summary="概括"), 1)]
    result = module.merge_samples(values, ["ENTITY"])
    assert result["metadata"]["status"] == "incomplete"
    assert result["metadata"]["empty_entity_ids"] == ["ENTITY"]
    assert result["documents"][0]["summary"] == "概括"
    with pytest.raises(ValueError, match="重复"):
        module.merge_samples(values, ["ENTITY", "ENTITY"])


def test_cli_help_has_execute_opt_in_without_network(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("help不得读取密钥或访问服务")

    monkeypatch.setattr(module, "health_check", forbidden)
    monkeypatch.setattr(module, "run_writers", forbidden)
    monkeypatch.setattr(module, "_key", forbidden)
    with pytest.raises(SystemExit) as exc:
        module.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--execute" in help_text and "dry-run" in help_text
    assert "--requests" in help_text and "--plan" in help_text


@pytest.mark.parametrize("plan", [{"entities": ["ENTITY"]}, ["ENTITY"]])
def test_cli_default_dry_run_no_health_key_or_api(monkeypatch, workspace, capsys, plan):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run不得读取密钥或访问服务")

    monkeypatch.setattr(module, "health_check", forbidden)
    monkeypatch.setattr(module, "run_writers", forbidden)
    monkeypatch.setattr(module, "_key", forbidden)
    request_file = workspace / "writer_requests.json"
    request_file.write_text(json.dumps(requests(), ensure_ascii=False))
    plan_file = workspace / "plan.json"
    plan_file.write_text(json.dumps(plan))
    endpoint_file = workspace / "ENDPOINT.md"
    endpoint_file.write_text(
        "base_url: http://mock.invalid/v1\nmodel: test-model\n"
        "api_key_file: absent-key\nhealth_url: http://mock.invalid/health\n"
    )
    output = workspace / "cli-new"
    module.main(
        [
            "--requests",
            str(request_file),
            "--plan",
            str(plan_file),
            "--endpoint",
            str(endpoint_file),
            "--output",
            str(output),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["dry_run"] is True
    assert summary["calls"] == 3 and summary["entities"] == 1
    assert summary["concurrency"] == 32 and summary["thinking"] == "on"
    assert summary["max_tokens"] == 16384 and summary["retries"] == 0
    assert SECRET not in json.dumps(summary)
    assert not output.exists()


def test_cli_execute_existing_receipt_refused_before_health(monkeypatch, workspace):
    def forbidden(*args, **kwargs):
        pytest.fail("已有receipt不得先检查健康或请求服务")

    monkeypatch.setattr(module, "health_check", forbidden)
    monkeypatch.setattr(module, "run_writers", forbidden)
    output = workspace / "old-cli"
    (output / "receipts").mkdir(parents=True)
    (output / "receipts" / "started.json").write_text('{"status":"started"}')
    with pytest.raises(SystemExit) as exc:
        module.main(
            [
                "--requests",
                str(workspace / "absent-requests"),
                "--plan",
                str(workspace / "absent-plan"),
                "--output",
                str(output),
                "--execute",
            ]
        )
    assert exc.value.code == 2
