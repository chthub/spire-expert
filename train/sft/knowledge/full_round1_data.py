"""全量第一轮：只读源数据冻结、SHA验证及固定2000题分层中途集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = ROOT / "outputs/sft/knowledge-full-r1-20261116"
EXPECTED_COUNTS = {
    "qa.jsonl": 25971,
    "entity_documents.jsonl": 1073,
    "engine_documents.jsonl": 102,
    "exam.jsonl": 23668,
}
COPY_FILES = (
    *EXPECTED_COUNTS,
    "config_manifests.json",
    "DATA_CARD.md",
    "HANDOFF.md",
    "validation.json",
    "LICENSE-engine.txt",
    "inventory.json",
    "audit.json",
    "source_inventory.json",
    "report.json",
    "facts.jsonl",
)
CONTENT_TYPES = {
    "介绍": {"attribute", "effect", "identity", "keywords", "upgrade_effect"},
    "单点数值": {"number", "hp_min", "hp_max", "hp_values"},
    "反查": {"reverse"},
    "计算应用": {"upgrade", "hp_change"},
    "判断/规则": {"rule", "unplayable", "hp_boundary"},
}
SCOPE_NOTE = "本批不含卡牌战斗应用与敌人行为树/逐行动讲解；计算应用仅含升级数值差与初始生命差等当前基础知识计算。选择是作答方式，和内容类型可重叠。"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def questions(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def content_type(item: dict[str, Any]) -> str:
    native = item["question_type"]
    return next(
        (name for name, types in CONTENT_TYPES.items() if native in types), "其他"
    )


def verify(input_dir: Path) -> dict[str, Any]:
    manifest = read_json(input_dir / "freeze_manifest.json")
    for name, metadata in manifest["files"].items():
        if sha256(input_dir / name) != metadata["sha256"]:
            raise ValueError(f"冻结文件SHA不符：{name}")
    return manifest


def freeze(source: Path, root: Path) -> dict[str, Any]:
    target = root / "input"
    if (target / "freeze_manifest.json").is_file():
        return verify(target)
    if target.exists() and any(target.iterdir()):
        raise ValueError("input已非空但无冻结清单，禁止覆盖")
    validation = read_json(source / "validation.json")
    configs = read_json(source / "config_manifests.json")
    if (
        (source / "BUILDING").exists()
        or validation["status"] != "passed"
        or not all(c["trainer_ready"] for c in configs.values())
    ):
        raise ValueError("源数据尚未发布ready")
    hashes = {name: sha256(source / name) for name in COPY_FILES}
    for name, expected in validation["file_sha256"].items():
        if name in hashes and hashes[name] != expected:
            raise ValueError(f"源文件与发布validation SHA不一致：{name}")
    target.mkdir(parents=True, exist_ok=True)
    for name in COPY_FILES:
        shutil.copyfile(source / name, target / name)
    for name, expected in hashes.items():
        if sha256(target / name) != expected or sha256(source / name) != expected:
            raise ValueError(f"冻结期间源数据变动：{name}")
    counts = {name: len(questions(target / name)) for name in EXPECTED_COUNTS}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"全量条数不符：{counts}")
    scoring = target / "scoring/knowledge_exam.py"
    scoring.parent.mkdir(exist_ok=True)
    public = ROOT / "eval/knowledge_exam.py"
    grader_hash = sha256(public)
    shutil.copyfile(public, scoring)
    if sha256(scoring) != grader_hash or sha256(public) != grader_hash:
        raise ValueError("复制期间公共grader变化")
    files = {
        name: {"sha256": value, "rows": counts.get(name)}
        for name, value in hashes.items()
    }
    files["scoring/knowledge_exam.py"] = {
        "sha256": grader_hash,
        "module_name": "_sts2_full_r1_frozen_knowledge_exam",
    }
    manifest = {
        "schema_version": 1,
        "status": "frozen",
        "source": str(source.resolve()),
        "files": files,
        "scope_note": SCOPE_NOTE,
    }
    (target / "freeze_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return verify(target)


def allocate(
    populations: dict[tuple[str, str], int], size: int
) -> dict[tuple[str, str], int]:
    if not populations or size < len(populations) or size > sum(populations.values()):
        raise ValueError("抽样量需覆盖每个非空层且不超过总体")
    total = sum(populations.values())
    ideal = {key: count * size / total for key, count in populations.items()}
    counts = {
        key: min(populations[key], max(1, math.floor(value)))
        for key, value in ideal.items()
    }
    while sum(counts.values()) < size:
        key = max(
            (k for k in sorted(counts) if counts[k] < populations[k]),
            key=lambda k: ideal[k] - counts[k],
        )
        counts[key] += 1
    while sum(counts.values()) > size:
        key = max(
            (k for k in sorted(counts) if counts[k] > 1),
            key=lambda k: counts[k] - ideal[k],
        )
        counts[key] -= 1
    return counts


def sample_mid(
    input_dir: Path, size: int = 2000, seed: int = 20261116
) -> dict[str, Any]:
    verify(input_dir)
    source = input_dir / "exam.jsonl"
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    items = {}
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        item = json.loads(line)
        strata[(item["category"], item["question_type"])].append(line_number)
        items[line_number] = item
    allocation = allocate({key: len(value) for key, value in strata.items()}, size)
    rng = random.Random(seed)
    chosen = sorted(
        number
        for key in sorted(strata)
        for number in rng.sample(strata[key], allocation[key])
    )
    destination = input_dir / "mid_exam.jsonl"
    payload = "".join(lines[number - 1].rstrip("\r\n") + "\n" for number in chosen)
    if destination.exists() and destination.read_text(encoding="utf-8") != payload:
        raise ValueError("已有mid_exam与固定seed抽样不一致，禁止覆盖")
    destination.write_text(payload, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "size": size,
        "population": len(items),
        "stratification": "category × 原始question_type；比例配额取整，非空层至少1，最大余量调整到恰好2000",
        "source_sha256": sha256(source),
        "mid_sha256": sha256(destination),
        "source_line_numbers_1_based": chosen,
        "selected_ids": [items[number]["id"] for number in chosen],
        "strata": [
            {
                "category": key[0],
                "question_type": key[1],
                "population": len(strata[key]),
                "selected": allocation[key],
            }
            for key in sorted(strata)
        ],
        "by_content_type": dict(
            Counter(content_type(items[number]) for number in chosen)
        ),
        "choice_count": sum(bool(items[number].get("choices")) for number in chosen),
        "training_eligible": False,
        "scope_note": SCOPE_NOTE,
    }
    (input_dir / "mid_exam_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify", "sample"))
    parser.add_argument("--source", type=Path, default=ROOT / "data/knowledge/v0/full")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            result = freeze(args.source, args.root)
            mid = sample_mid(args.root / "input")
            print(
                json.dumps(
                    {
                        "status": result["status"],
                        "mid": mid["size"],
                        "sha256": mid["mid_sha256"],
                    }
                )
            )
        elif args.command == "sample":
            result = sample_mid(args.root / "input")
            print(json.dumps({"size": result["size"], "sha256": result["mid_sha256"]}))
        else:
            result = verify(args.root / "input")
            print(
                json.dumps({"status": result["status"], "files": len(result["files"])})
            )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
