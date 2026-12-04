"""全量入口调度与冻结准入清单；不实际启动生成器。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from datagen.knowledge.combo import __main__ as entrypoint
from datagen.knowledge.combo import full_cli, full_common, full_report


def test_failed_quality_gates_produce_nonzero_exit(monkeypatch):
    monkeypatch.setattr("sys.argv", ["combo", "--full", "--stage", "report"])
    monkeypatch.setattr(entrypoint.os, "nice", lambda _: 0)
    monkeypatch.setattr(
        full_cli,
        "run",
        lambda *args, **kwargs: [
            {"stage": "report", "result": {"quality_failures": ["未达标"]}}
        ],
    )
    with pytest.raises(SystemExit) as error:
        entrypoint.main()
    assert error.value.code == 1


def test_default_workers_respects_affinity_load_and_reserve(monkeypatch):
    monkeypatch.setattr(full_cli.os, "sched_getaffinity", lambda _: set(range(128)))
    monkeypatch.setattr(full_cli.os, "getloadavg", lambda: (18.2, 0, 0))
    assert full_cli.default_workers() == 96
    monkeypatch.setattr(full_cli.os, "getloadavg", lambda: (125, 0, 0))
    assert full_cli.default_workers() == 1


def test_reference_keeps_all_categories_and_is_never_shrunk_on_resume(
    tmp_path, monkeypatch
):
    preview = tmp_path / "preview"
    preview.mkdir()
    audit = {
        "usable_card_ids": ["BASH", "WOUND"],
        "roles": {"BASH": "playable", "WOUND": "inert"},
        "unavailable_reasons": {},
    }
    (preview / "summary.json").write_text(
        json.dumps(
            {
                "game_version": "v0.111.0",
                "pairs": {"availability": audit},
                "turns": {"availability": audit},
                "real": {"availability": audit},
            }
        )
    )
    monkeypatch.setattr(full_common, "PREVIEW_OUTPUT", preview)
    output = tmp_path / "full"
    output.mkdir()
    full_common.ensure_reference(output)
    path = output / "availability_reference.json"
    first = path.read_text()
    value = json.loads(first)
    assert value["layers"]["2"]["usable_card_ids"] == ["BASH", "WOUND"]
    assert value["layers"]["4"] == value["layers"]["1"]
    (preview / "summary.json").write_text("{}")
    full_common.ensure_reference(output)
    assert path.read_text() == first


def test_all_dispatches_sequentially_and_passes_counts_only_to_turns_real(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "previous")
    (tmp_path / "availability_reference.json").write_text("{}")

    def import_module(name):
        def generate(output, **kwargs):
            calls.append((name.rsplit(".", 1)[-1], kwargs))
            return {"ok": True}

        return SimpleNamespace(generate=generate)

    def finalize(output, report, **kwargs):
        calls.append(("report", kwargs))
        return {"ok": True}

    monkeypatch.setattr(full_cli.importlib, "import_module", import_module)
    monkeypatch.setattr(full_report, "finalize", finalize)
    result = full_cli.run(
        "all", tmp_path, tmp_path / "preview.md", workers=3, audit_workers=8
    )
    assert [name for name, _ in calls] == [
        "full_pairs",
        "full_turns",
        "full_real",
        "report",
    ]
    assert calls[0][1] == {"workers": 3}
    assert calls[1][1] == {"workers": 3, "train_count": 6000, "exam_count": 300}
    assert calls[-1][1] == {"audit_workers": 3}
    assert len(result) == 4
    assert full_cli.os.environ["CUDA_VISIBLE_DEVICES"] == ""
