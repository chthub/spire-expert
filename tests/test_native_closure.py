"""原生整局入口的无 Rust 导入与工具消息回归。"""

import json
import os
import subprocess
import sys
from pathlib import Path

from eval.strategic_tool_conversation import ToolRoomConversation


def test_tool_messages_and_system_prompt():
    conversation = ToolRoomConversation(lambda _: 1, 100, 10, system_prompt="合成系统")
    conversation.tool_call("查看", '{"对象":"牌组"}', "call_1")
    conversation.tool_result("合成结果", "call_1")
    assert conversation.system_prompt == "合成系统"
    assert [m["role"] for m in conversation.messages] == ["assistant", "tool"]
    assert conversation.messages[1]["tool_call_id"] == "call_1"


def test_native_import_without_rust():
    root = Path(__file__).resolve().parents[1]
    code = "import sys; from sim.native_strategic import NativeStrategicAdapter; from eval.strategic_tool_harness import StrategicToolHarness; assert 'sts2_rs' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], cwd=root, env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_public_rest_localization_is_nested(monkeypatch):
    from sim.strategic import _localization

    monkeypatch.delenv("STS2_CONTENT_LOCALIZATION", raising=False)
    _localization.cache_clear()
    table = _localization("zhs", "rest_site_ui")
    assert table["OPTION_HEAL"]["name"]
    assert "description" in table["OPTION_HEAL"]
    assert "PROMPT" not in table
    _localization.cache_clear()


def test_encyclopedia_uses_base_tables_without_private_notes(monkeypatch):
    from sim import combat_encyclopedia as encyclopedia

    monkeypatch.setattr(encyclopedia, "DB", Path(__file__).resolve().parents[1] / "gamedb/public/v0.111.0")
    encyclopedia.entries.cache_clear()
    encyclopedia.enemy_data.cache_clear()
    rows = encyclopedia.entries()
    assert any(row.category == "卡牌" and row.name == "打击" for row in rows)
    assert encyclopedia.make_index(rows).rows == rows
    encyclopedia.entries.cache_clear()
    encyclopedia.enemy_data.cache_clear()


def test_capture_parent_is_writable_bind(tmp_path, monkeypatch):
    import pytest
    from runtime.native import strategic_json_host as channel

    class NoSpawn(Exception):
        pass

    captured = {}

    def fake_popen(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        raise NoSpawn

    monkeypatch.setattr(channel.subprocess, "Popen", fake_popen)
    output = tmp_path / "capture/battles.jsonl"
    with pytest.raises(NoSpawn):
        channel.JsonHost("synthetic", root=tmp_path / "hosts", capture=output)
    assert captured["env"]["AD_CAPTURE_PATH"] == str(output.resolve())
    command = captured["command"]
    assert any(command[i:i + 3] == ["--bind", str(output.parent), str(output.parent)] for i in range(len(command)))


def test_python_backend_preparation_uses_fixed_blobs(tmp_path, monkeypatch):
    from release_tools import native_python

    commit = json.loads((Path(__file__).resolve().parents[1] / "configs/native-upstream.json").read_text())["commit"]
    alpha = tmp_path / "alpha"
    alpha.mkdir()
    digest = "a" * 40

    def fake_output(command):
        if command[-2:] == ["rev-parse", "HEAD"]:
            return commit.encode()
        if "ls-tree" in command:
            return f"100644 blob {digest}\tpython/sts2rl/model.py\0".encode()
        if command[-2:] == ["show", digest]:
            return "# 合成依赖接口\n".encode()
        raise AssertionError(command)

    monkeypatch.setattr(native_python.subprocess, "check_output", fake_output)
    output = tmp_path / "backend"
    native_python.prepare(alpha, output)
    assert (output / "engine/game_version.txt").read_text().strip() == "v0.111.0"
    assert (output / "python/sts2rl/model.py").is_file()
    assert json.loads((output / "python-source-manifest.json").read_text())["commit"] == commit


def test_tokenizer_download_is_pinned_and_cached(tmp_path, monkeypatch):
    import hashlib
    from io import BytesIO
    import pytest
    from release_tools import tokenizer

    data = b"synthetic-tokenizer"
    expected = hashlib.sha256(data).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"repository": "synthetic/tokenizer", "revision": "a" * 40, "files": {"tokenizer.json": expected}}))
    urls = []

    def fake_open(url, **kwargs):
        import ssl
        assert kwargs["context"].verify_mode == ssl.CERT_REQUIRED
        assert kwargs["context"].check_hostname
        urls.append(url)
        return BytesIO(data)

    monkeypatch.setattr(tokenizer, "urlopen", fake_open)
    output = tmp_path / "tokenizer"
    tokenizer.prepare(output, manifest)
    tokenizer.prepare(output, manifest)
    assert len(urls) == 1 and "/resolve/" + "a" * 40 + "/" in urls[0]
    assert (output / "tokenizer.json").read_bytes() == data
    monkeypatch.setattr(tokenizer, "urlopen", lambda *args, **kwargs: BytesIO(b"bad"))
    with pytest.raises(ValueError, match="校验失败"):
        tokenizer.prepare(tmp_path / "bad", manifest)
    assert not (tmp_path / "bad/tokenizer.json").exists()
