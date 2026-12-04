"""真实冻结输入的离线复制与MockTransport；不访问服务或真实密钥。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil

import pytest

httpx = pytest.importorskip("httpx")  # 本地撰写者实验的可选依赖

from datagen.knowledge import writer_modes as m


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source = tmp_path / "old"
    source.mkdir()
    names = ["plan.json", "materials.json", "writer_requests.json", "gpt_ledger.json"]
    for index in range(4):
        ident = f"batch_{index:03d}"
        names.extend(
            [
                f"shared/{ident}.json",
                f"gpt/drafts/{ident}.json",
                f"gpt/drafts/{ident}.raw.txt",
            ]
        )
    for name in names:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(m.SOURCE / name, target)
    monkeypatch.setattr(m, "SOURCE", source)
    monkeypatch.setattr(m, "OUTPUT", source / "modes_v1")
    monkeypatch.setattr(m.local, "OUTPUT_ROOT", source)
    return source / "modes_v1"


def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("离线准备不得读取密钥、访问HTTP或请求GPT")

    monkeypatch.setattr(m.local, "_key", forbidden)
    monkeypatch.setattr(m.local, "health_check", forbidden)
    monkeypatch.setattr(m.local, "run_writers", forbidden)
    monkeypatch.setattr(httpx, "Client", forbidden)
    monkeypatch.setattr(httpx, "AsyncClient", forbidden)


def files_sha(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and "modes_v1" not in p.parts
    }


def test_prepare_byte_exact_bindings_and_dry_run_no_network(workspace, monkeypatch):
    no_network(monkeypatch)
    old = files_sha(m.SOURCE)
    manifest = m.prepare(workspace)
    assert files_sha(m.SOURCE) == old
    assert manifest["gpt_new_calls"] == 0
    assert len(manifest["gpt_reference"]) == 4
    for name, sha in manifest["files"].items():
        assert sha == old[name]
        assert (workspace / "frozen" / name).read_bytes() == (
            m.SOURCE / name
        ).read_bytes()
    summary = m.dry_run(workspace)
    assert summary["dry_run"] and summary["same_messages"] and summary["same_materials"]
    assert [g["http_calls"] for g in summary["groups"]] == [12, 12]
    assert {g["messages_sha256"] for g in summary["groups"]} == {
        manifest["messages_sha256"]
    }
    assert all(
        g["timeout_seconds"] == 900 and g["retries"] == 0 and g["concurrency"] == 32
        for g in summary["groups"]
    )
    assert [len(b["entity_ids"]) for b in summary["batches"]] == [5] * 4
    assert not (workspace / "off").exists() and not (workspace / "medium").exists()
    assert len(summary["file_sha256"]["materials.json"]) == 64


def test_cli_prepare_and_default_run_are_offline(workspace, monkeypatch, capsys):
    no_network(monkeypatch)
    m.main(["prepare", "--directory", str(workspace)])
    assert json.loads(capsys.readouterr().out)["dry_run"]
    m.main(["run", "--directory", str(workspace)])
    summary = json.loads(capsys.readouterr().out)
    assert [g["mode"] for g in summary["groups"]] == ["off", "medium"]
    assert not (workspace / "off").exists()


def test_existing_directory_and_old_paths_cannot_be_overwritten(workspace, monkeypatch):
    no_network(monkeypatch)
    with pytest.raises(ValueError, match="仅允许"):
        m.prepare(m.SOURCE / "gpt")
    workspace.mkdir()
    with pytest.raises(ValueError, match="已存在"):
        m.prepare(workspace)
    workspace.rmdir()
    m.prepare(workspace)
    before = (workspace / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="已存在"):
        m.prepare(workspace)
    assert (workspace / "manifest.json").read_bytes() == before
    (workspace / "off").mkdir()
    with pytest.raises(ValueError, match="已存在"):
        m.run_local("off", workspace)
    with pytest.raises(ValueError, match="未结束"):
        m.run_local("medium", workspace)


@pytest.mark.parametrize(
    "name",
    [
        "writer_requests.json",
        "materials.json",
        "gpt_ledger.json",
        "gpt/drafts/batch_000.raw.txt",
    ],
)
@pytest.mark.parametrize("location", ["source", "copy"])
def test_tampering_refused_before_http(workspace, monkeypatch, name, location):
    m.prepare(workspace)
    no_network(monkeypatch)
    root = m.SOURCE if location == "source" else workspace / "frozen"
    path = root / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA"):
        m.run_local("off", workspace)
    assert not (workspace / "off").exists()


def test_material_request_mismatch_before_freeze(workspace):
    path = m.SOURCE / "materials.json"
    value = json.loads(path.read_bytes())
    value[0]["description"] = "不可重新生成材料"
    path.write_text(json.dumps(value, ensure_ascii=False))
    with pytest.raises(ValueError, match="不一致"):
        m.prepare(workspace)
    assert not workspace.exists()


def install_mock(monkeypatch, workspace, handler):
    key = workspace.parent / "test-key"
    key.write_text("test-not-a-real-key")
    endpoint = workspace.parent / "ENDPOINT.md"
    endpoint.write_text(
        f"base_url: http://mock.invalid/v1\nmodel: qwen-test\napi_key_file: {key}\nhealth_url: http://mock.invalid/health\n"
    )
    real = httpx.AsyncClient

    def client(**kwargs):
        assert kwargs["timeout"] == 900 and kwargs["trust_env"] is False
        return real(**kwargs)

    def transport(**kwargs):
        assert kwargs == {"retries": 0, "trust_env": False}
        return httpx.MockTransport(handler)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", transport)
    return endpoint


def test_two_modes_use_original_messages_parameters_and_sequential_calls(
    workspace, monkeypatch
):
    manifest = m.prepare(workspace)
    requests = json.loads((m.SOURCE / "writer_requests.json").read_bytes())
    seen = []
    active = peak = 0

    async def handler(request):
        nonlocal active, peak
        body = json.loads(request.content)
        seen.append(body)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        batch = next(r for r in requests if r["messages"] == body["messages"])
        ids = next(
            b["entity_ids"] for b in manifest["batches"] if b["id"] == batch["id"]
        )
        draft = {
            "documents": [
                {"entity_id": ident, "summary": "仅结构测试", "claims": []}
                for ident in ids
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "```json\n" + json.dumps(draft) + "\n```",
                            "reasoning_content": "思考"
                            if body["chat_template_kwargs"]["enable_thinking"]
                            else "",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )

    endpoint = install_mock(monkeypatch, workspace, handler)
    for mode in ("off", "medium"):
        result = m.run_local(mode, workspace, endpoint)
        assert result["recorded_calls"] == 12
        assert result["raw_status_counts"] == {"bad_json": 12}
        assert result["normalized_status_counts"] == {"success": 12}
        assert len(result["entities"]) == 20
        assert result["usage"]["reasoning_tokens"] == {
            "observed_sum": None,
            "known_calls": 0,
            "missing_calls": 12,
        }
        assert all(c["reasoning_tokens"] is None for c in result["calls"])
        assert all(
            c["reasoning_present"] is (mode == "medium") for c in result["calls"]
        )
        assert all(
            c["reasoning_chars"] == (2 if mode == "medium" else 0)
            for c in result["calls"]
        )
        assert (workspace / mode / "rpc/results.json").exists()
        assert (workspace / mode / "merged.json").exists()
        assert len(list((workspace / mode / "rpc/receipts").glob("*.json"))) == 12
        with pytest.raises(ValueError, match="已存在"):
            m.run_local(mode, workspace, endpoint)
    assert len(seen) == 24 and peak <= 32
    for index, body in enumerate(seen):
        mode = "off" if index < 12 else "medium"
        assert {k: body[k] for k in m.MODES[mode]} == m.MODES[mode]
        assert body["seed"] in (0, 1, 2)
        assert body["messages"] in [r["messages"] for r in requests]
        assert set(body) == set(m.MODES[mode]) | {"messages", "model", "seed"}
    text = "".join(p.read_text() for p in workspace.rglob("*.json"))
    assert "test-not-a-real-key" not in text and "Authorization" not in text


def test_failures_count_time_without_retries_and_keep_usage_missing(
    workspace, monkeypatch
):
    m.prepare(workspace)
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        raise httpx.ReadTimeout("secret must not persist", request=request)

    endpoint = install_mock(monkeypatch, workspace, handler)
    result = m.run_local("off", workspace, endpoint)
    assert count == 12
    assert result["wall_seconds"] > 0
    assert result["raw_status_counts"] == {"api_error": 12}
    assert all(c["latency_seconds"] > 0 for c in result["calls"])
    assert all(
        row["batch_three_calls_latency_sum_per_entity_amortized_seconds"] > 0
        for row in result["entities"]
    )
    assert result["usage"]["completion_tokens"]["observed_sum"] is None
    assert (
        json.loads((workspace / "off/merged.json").read_bytes())["metadata"]["status"]
        == "failed"
    )
    assert (
        "secret must not persist" not in (workspace / "off/statistics.json").read_text()
    )


def test_fatal_client_error_still_writes_wall_and_no_retry(workspace, monkeypatch):
    m.prepare(workspace)

    async def broken(*args, **kwargs):
        raise ValueError("Authorization: secret")

    monkeypatch.setattr(m.local, "run_writers", broken)
    result = m.run_local("off", workspace)
    assert result["execution_error"] == {"kind": "ValueError"}
    assert result["wall_seconds"] > 0 and result["recorded_calls"] == 0
    assert all(
        row["batch_three_calls_latency_sum_per_entity_amortized_seconds"] is None
        for row in result["entities"]
    )
    assert "Authorization" not in (workspace / "off/statistics.json").read_text()
    assert (workspace / "off/run_finished.json").exists()
    with pytest.raises(ValueError, match="已存在"):
        m.run_local("off", workspace)


def test_statistics_denominators_include_failed_latency_and_known_usage(workspace):
    manifest = m.prepare(workspace)
    raw = [
        {
            "request_id": b["id"],
            "sample": i,
            "status": "http_error" if i == 2 else "bad_json",
            "latency_seconds": latency,
            "usage": {
                "completion_tokens": 100,
                "completion_tokens_details": {"reasoning_tokens": 40},
            }
            if i != 2
            else None,
        }
        for b in manifest["batches"]
        for i, latency in enumerate((5, 10, 15))
    ]
    result = m.statistics("medium", manifest, raw, m.local.normalize_results(raw), 200)
    assert result["group_wall_per_entity_amortized_seconds"] == 10
    assert result["usage"]["completion_tokens"] == {
        "observed_sum": 800,
        "known_calls": 8,
        "missing_calls": 4,
    }
    assert result["usage"]["reasoning_tokens"]["observed_sum"] == 320
    assert len(result["entities"]) == 20
    for row in result["entities"]:
        assert row["batch_three_calls_latency_sum_per_entity_amortized_seconds"] == 6
        assert row["batch_single_sample_mean_latency_per_entity_amortized_seconds"] == 2
        assert row["group_wall_per_entity_amortized_seconds"] == 10
    assert "非单实体独立延迟" in result["note"]


def test_cli_execute_both_preflight_prevents_partial_resend(workspace, monkeypatch):
    m.prepare(workspace)
    (workspace / "medium").mkdir()
    no_network(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        m.main(["run", "--directory", str(workspace), "--execute"])
    assert exc.value.code == 2 and not (workspace / "off").exists()
