"""临时服务安全边界、模板、CPU合并；不启动任何服务或GPU。"""

import ast
import json
import subprocess

import pytest

from train.sft.knowledge import full_round1_serve as serve


def test_only_new_owned_profiles_and_reserved_ports(tmp_path):
    for gpu in (0, 1, 2):
        assert serve.profile_name(gpu) == f"sts2-knowledge-r1-local-g{gpu}"
    for gpu in (-1, 3, 4, 5, 6, 7, True):
        with pytest.raises(ValueError):
            serve.profile_name(gpu)
    for port in (18101, 18110, 18114, 18120, 18130):
        with pytest.raises(ValueError):
            serve.validate_port(port, tmp_path)
    (tmp_path / "old.env").write_text("HOST_PORT=18121\n")
    with pytest.raises(ValueError, match="已登记"):
        serve.validate_port(18121, tmp_path)
    (tmp_path / "quoted.env").write_text('export HOST_PORT="18122" # occupied\n')
    with pytest.raises(ValueError, match="已登记"):
        serve.validate_port(18122, tmp_path)


def test_templates_do_not_depend_on_runtime_or_contain_key(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "SERVICE", tmp_path)
    serve.templates()
    entry = (tmp_path / "templates/entry.py.template").read_text()
    tree = ast.parse(entry)
    imports = [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    assert not any(name.startswith("runtime") for name in imports)
    assert "API key文件无效；不记录内容" in entry
    assert "VLLM_API_KEY" in entry
    assert "REVISION" not in entry
    args = json.loads((tmp_path / "templates/vllm-args.json").read_text())
    assert args[args.index("--max-model-len") + 1] == "16384"
    assert args[args.index("--max-num-seqs") + 1] == "128"
    assert args[args.index("--dtype") + 1] == "bfloat16"
    assert "--api-key" not in args and "--lora-modules" not in args
    assert "GPUS=N" in (tmp_path / "templates/profile.env.template").read_text()


def test_closed_verification_uses_frozen_first16_without_gold(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "SERVICE", tmp_path / "service")
    exam = tmp_path / "mid_exam.jsonl"
    exam.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"item/{i}",
                    "question": f"题目{i}，5减3？",
                    "question_type": "application",
                    "answer": 999999,
                },
                ensure_ascii=False,
            )
            + "\n"
            for i in range(20)
        )
    )
    serve.templates(exam)
    protocol = json.loads(
        (serve.SERVICE / "templates/verification-protocol.json").read_text()
    )
    messages = json.loads(
        (serve.SERVICE / "templates/verification-requests.json").read_text()
    )
    assert protocol["ids"] == [f"item/{i}" for i in range(16)]
    assert protocol["max_new_tokens"] == 1024 and protocol["batch_size"] == 4
    assert "999999" not in json.dumps(messages)
    assert len(messages) == 16
    assert (serve.SERVICE / "templates/health-requests.json").exists()


def test_game_defaults_are_separate_from_greedy_verification(tmp_path):
    path = tmp_path / "generation_config.json"
    path.write_text(json.dumps({**serve.GAME_SAMPLING, "do_sample": True}))
    assert serve.game_sampling(tmp_path)["values"] == {
        "temperature": 0.7,
        "top_k": 20,
        "top_p": 0.8,
    }
    assert "--generation-config" not in serve.VLLM_ARGS
    assert "--temperature" not in serve.VLLM_ARGS
    path.write_text(json.dumps({"temperature": 0, "top_k": -1, "top_p": 1}))
    with pytest.raises(ValueError, match="基线"):
        serve.game_sampling(tmp_path)


def test_cli_templates_use_separate_stability_directory_and_explicit_exam(
    tmp_path, monkeypatch
):
    original = tmp_path / "old-service"
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "SERVICE", original)
    service = tmp_path / "stability/service"
    exam = tmp_path / "frozen/mid_exam.jsonl"
    exam.parent.mkdir()
    exam.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"frozen/{i}",
                    "question": f"题目{i}",
                    "question_type": "application",
                }
            )
            + "\n"
            for i in range(16)
        )
    )
    monkeypatch.setattr(
        serve.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("模板不允许启动进程"),
    )
    serve.main(["templates", "--service-dir", str(service), "--mid-exam", str(exam)])
    protocol = json.loads(
        (service / "templates/verification-protocol.json").read_text()
    )
    assert protocol["source"] == str(exam) and protocol[
        "source_sha256"
    ] == serve.sha256(exam)
    assert protocol["ids"] == [f"frozen/{i}" for i in range(16)]
    assert not original.exists()


@pytest.mark.parametrize("rank", [16, 64])
@pytest.mark.parametrize("already_merged", [True, False])
def test_prepare_stability_explicit_final_or_merged_without_selections(
    tmp_path, monkeypatch, rank, already_merged
):
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "SERVICE", tmp_path / "stability/service")
    monkeypatch.setattr(serve, "validate_port", lambda port: None)
    source = tmp_path / f"stability/r{rank}/final"
    source.mkdir(parents=True)
    (source / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": rank * 2})
    )
    (source / "adapter_model.safetensors").write_bytes(b"mock adapter; no model load")
    merged = tmp_path / f"stability/merged/r{rank}"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3ForCausalLM"]})
    )
    (merged / "generation_config.json").write_text(json.dumps(serve.GAME_SAMPLING))
    (merged / "model.safetensors").write_bytes(b"mock full weights; no model load")
    calls = []

    def fake_merge(checkpoint, base):
        calls.append(checkpoint)
        return merged

    monkeypatch.setattr(serve, "merge_cpu", fake_merge)
    checkpoint = merged if already_merged else source
    serve.main(
        [
            "prepare",
            "--service-dir",
            str(serve.SERVICE),
            "--checkpoint",
            str(checkpoint),
            "--source-checkpoint",
            str(source),
            "--gpu",
            "0",
            "--port",
            "18121",
        ]
    )
    plan = serve.load_plan(0)
    assert plan["model_dir"] == str(merged) and plan["source_checkpoint"] == str(source)
    assert calls == ([] if already_merged else [source])
    directory = serve.SERVICE / "g0"
    manifest = json.loads((directory / "app/model-manifest.json").read_text())
    assert manifest["adapter_config"] == {"r": rank, "lora_alpha": rank * 2}
    assert manifest["source_files"] == serve.file_hashes(source)
    serve.write_json(
        directory / "checks/launch.json",
        {
            "manifest_sha256": plan["manifest_sha256"],
            "argv": serve.VLLM_ARGS,
            "game_sampling": manifest["game_sampling"],
            "generation_config_mode": "auto",
        },
    )
    evidence_path = serve.deployment_evidence(0, {"mock": True})
    evidence = json.loads(evidence_path.read_text())
    assert evidence_path == directory / "deployment-evidence.json"
    assert evidence["model_dir"] == str(merged) and evidence[
        "source_checkpoint"
    ] == str(source)
    assert evidence["weight_files"] == serve.file_hashes(merged)
    assert evidence["source_files"] == manifest["source_files"]
    assert evidence["adapter_config"]["r"] == rank
    assert evidence["verified_effective_sampling"] == serve.GAME_SAMPLING


def test_health_retries_forwarder_disconnect_during_backend_warmup(
    tmp_path, monkeypatch
):
    from http.client import RemoteDisconnected

    (tmp_path / "checks").mkdir()
    plan = {
        "profile": serve.profile_name(1),
        "directory": str(tmp_path),
        "model_dir": str(tmp_path / "weights"),
        "manifest_sha256": "mock",
    }
    monkeypatch.setattr(serve, "load_plan", lambda gpu: plan)
    monkeypatch.setattr(serve, "inspect_binding", lambda plan: {})
    monkeypatch.setattr(
        serve,
        "deployment_evidence",
        lambda gpu, binding: tmp_path / "deployment-evidence.json",
    )
    monkeypatch.setattr(serve.time, "sleep", lambda seconds: None)
    calls = []

    def request(plan, path, payload=None):
        calls.append(path)
        if len(calls) == 1:
            raise RemoteDisconnected("后端仍在warmup")
        if path == "/health":
            return 200, None
        return 200, {"data": [{"id": serve.SERVED_MODEL}]}

    monkeypatch.setattr(serve, "api_request", request)
    assert serve.health(1, 10)["health"] == 200
    assert calls == ["/health", "/health", "/v1/models"]


def staged_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "SERVICE", tmp_path / "service")
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    monkeypatch.setattr(serve, "PROFILE_DIR", profiles)
    directory = serve.SERVICE / "g0"
    (directory / "app").mkdir(parents=True)
    for name, value in [
        ("profile.env", serve.profile_text(0, 18121, tmp_path / "weights", directory)),
        ("app/model-manifest.json", "{}"),
        ("app/entry.py", serve.ENTRY_TEXT),
        ("app/vllm-args.json", "[]"),
        ("runtime.env", serve.ENV_TEXT),
    ]:
        (directory / name).write_text(value)
    plan = {
        "profile": serve.profile_name(0),
        "gpu": 0,
        "directory": str(directory),
        "profile_sha256": serve.sha256(directory / "profile.env"),
        "manifest_sha256": serve.sha256(directory / "app/model-manifest.json"),
        "service_files_sha256": {
            name: serve.sha256(directory / name)
            for name in ("app/entry.py", "app/vllm-args.json", "runtime.env")
        },
    }
    serve.write_json(directory / "plan.json", plan)
    return directory, profiles


def test_register_is_exclusive_and_never_modifies_existing_profile(
    tmp_path, monkeypatch
):
    directory, profiles = staged_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(serve.getpass, "getuser", lambda: "local")
    serve.register(0)
    target = profiles / f"{serve.profile_name(0)}.env"
    assert target.read_bytes() == (directory / "profile.env").read_bytes()
    before = target.read_bytes()
    with pytest.raises(FileExistsError):
        serve.register(0)
    assert target.read_bytes() == before


def test_action_allowlist_and_tamper_guard(tmp_path, monkeypatch):
    directory, profiles = staged_plan(tmp_path, monkeypatch)
    target = profiles / f"{serve.profile_name(0)}.env"
    target.write_bytes((directory / "profile.env").read_bytes())
    calls = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: calls.append(command)
    )
    serve.action(0, "stop")
    assert calls == [[str(serve.LLMCTL), "stop", "sts2-knowledge-r1-local-g0"]]
    for operation in ("recreate", "rm", "force", "start --force"):
        with pytest.raises(ValueError):
            serve.action(0, operation)
    (directory / "app/entry.py").write_text("tampered")
    with pytest.raises(ValueError, match="发生改变"):
        serve.action(0, "start")
    assert len(calls) == 1


def test_logs_redacts_key_before_any_output(tmp_path, monkeypatch, capsys):
    directory, profiles = staged_plan(tmp_path, monkeypatch)
    (profiles / f"{serve.profile_name(0)}.env").write_bytes(
        (directory / "profile.env").read_bytes()
    )
    key = "k" * 64
    secret = tmp_path / "key"
    secret.write_text(key)
    monkeypatch.setattr(serve, "KEY_FILE", secret)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout=f"token={key}\\n", stderr=""
        ),
    )
    serve.action(0, "logs")
    captured = capsys.readouterr()
    assert key not in captured.out and "<redacted>" in captured.out


def test_weight_hash_manifest_supports_single_file_checkpoint(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"tiny fixture")
    hashes = serve.file_hashes(tmp_path)
    assert len(hashes) == 1
    assert hashes[0]["file"] == "model.safetensors"
    assert hashes[0]["sha256"] == serve.sha256(tmp_path / "model.safetensors")


def test_cpu_lora_merge_is_bf16_and_keeps_source(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    monkeypatch.setattr(serve, "SERVICE", tmp_path / "service")
    serve.SERVICE.mkdir()
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
        )
    )
    model.save_pretrained(base)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"[UNK]": 0, "[EOS]": 1}, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        eos_token="[EOS]",
    )
    tokenizer.save_pretrained(base)
    peft = get_peft_model(
        model,
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"], task_type="CAUSAL_LM"),
    )
    for name, parameter in peft.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                parameter.fill_(0.01)
    peft.save_pretrained(adapter)
    before = serve.file_hashes(adapter)
    merged = serve.merge_cpu(adapter, base)
    assert serve.file_hashes(adapter) == before
    assert not (merged / "adapter_config.json").exists()
    restored = Qwen3ForCausalLM.from_pretrained(
        merged, local_files_only=True, dtype=torch.bfloat16
    )
    assert all(parameter.dtype == torch.bfloat16 for parameter in restored.parameters())
    assert not any("lora_" in name for name, _ in restored.named_parameters())
    record = merged.with_name(merged.name + ".merge.json")
    assert json.loads(record.read_text())["device"] == "cpu"
    first_record = record.read_bytes()
    other = serve.merge_cpu(adapter, base, tmp_path / "another-run/merged")
    assert other == (tmp_path / "another-run/merged").resolve()
    other_record = other.with_name(other.name + ".merge.json")
    assert other_record.exists() and other_record != record
    assert record.read_bytes() == first_record
    assert not (serve.SERVICE / "merge.json").exists()
    with pytest.raises(ValueError, match="已存在"):
        serve.merge_cpu(adapter, base)
