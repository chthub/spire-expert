"""小范围应用题诊断：原任务、保留任务的 JSON、开放计算与新条件；不训练。"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from eval import knowledge_exam as exam
from train.sft.knowledge.predict import DEFAULT_MODEL, TransformersGenerator

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "outputs/sft/knowledge-diverse-validation/input"
DEFAULT_OUTPUT = ROOT / "outputs/sft/knowledge-diverse-validation/probes"
TRANSFER_PREFIX = "请独立计算并按规定格式给出结果："
SET_NAMES = (
    "original",
    "task_preserving_json",
    "open_numeric_json",
    "transfer_numeric_json",
)
SET_LABELS = {
    "original": "训练原prompt原格式",
    "task_preserving_json": "相同逻辑任务→闭卷协议（含JSON输入包装）",
    "output_only_json": "仅输出JSON控制（保留自然输入与原任务）",
    "open_numeric_json": "训练条件开放数值JSON",
    "transfer_numeric_json": "新条件开放数值JSON（去前缀）",
}


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        exam.strict_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def expected_response(row: dict[str, Any]) -> Any:
    metadata = row["metadata"]
    fmt = metadata["format"]
    if fmt == "natural":
        return metadata["answer_value"]
    value = metadata["format_answer_value"]
    if fmt == "number" and isinstance(value, str):
        value = exam.strict_json(value)
    if fmt == "number" and type(value) not in (int, float):
        raise ValueError("number 的目标须为数值")
    return value


def build_probes(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    qa = [
        row
        for row in read_rows(data_dir / "qa.jsonl")
        if row["metadata"]["question_type"] == "application"
    ]
    cases = json.loads(
        (data_dir / "application_cases.json").read_text(encoding="utf-8")
    )
    indexed = {case["id"]: case for case in cases if case["split"] == "train"}
    transfer = read_rows(data_dir / "transfer_exam.jsonl")
    if len(qa) != 30 or len(indexed) != 30 or len(transfer) != 10:
        raise ValueError("本诊断固定30条训练应用题及10条条件留出题，不扩展到全部QA")
    requests: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    for name in SET_NAMES[:3]:
        for row in qa:
            metadata = row["metadata"]
            case = indexed[metadata["case_id"]]
            if not exam.answers_equal(case["answer"], metadata["answer_value"]):
                raise ValueError(f"训练数值金标与冻结case不符: {row['id']}")
            if name == "original":
                messages = row["prompt"]
                question = row["prompt"][-1]["content"]
                expected = expected_response(row)
            elif name == "task_preserving_json":
                # 只移除原输出约束；保留候选项、被判断的数值及其它原题条件。
                question = row["prompt"][-1]["content"]
                instruction = metadata.get("format_instruction")
                if instruction:
                    question = question.replace(instruction, "")
                question = question.replace(
                    "请用自然中文完整回答，说明相关效果、数值或计算依据。", ""
                ).strip()
                messages = exam.build_messages(
                    {"question": question, "question_type": "application"}
                )
                expected = expected_response(row)
            else:
                question = case["question"]
                messages = exam.build_messages(
                    {"question": question, "question_type": "application"}
                )
                expected = case["answer"]
            requests.append(
                {
                    "set_name": name,
                    "id": case["id"],
                    "source_qa_id": row["id"],
                    "messages": messages,
                    "max_new_tokens": 1024,
                    "source": {
                        "file": "qa.jsonl"
                        if name != "open_numeric_json"
                        else "application_cases.json",
                        "id": row["id"] if name != "open_numeric_json" else case["id"],
                    },
                }
            )
            targets.append(
                {
                    "set_name": name,
                    "id": case["id"],
                    "source_qa_id": row["id"],
                    "entity_id": metadata["entity_id"],
                    "original_format": metadata["format"],
                    "question": question,
                    "case_question": case["question"],
                    "expected": expected,
                    "expected_type": type(expected).__name__,
                    "numeric_gold": case["answer"],
                    "reference": row["completion"][0]["content"]
                    if name == "original"
                    else None,
                    "parameters": case["parameters"],
                    "choices": metadata.get("choices")
                    if name in {"original", "task_preserving_json"}
                    else None,
                }
            )
    for item in transfer:
        if not item["question"].startswith(TRANSFER_PREFIX):
            raise ValueError(f"留出题缺少预定前缀: {item['id']}")
        question = item["question"][len(TRANSFER_PREFIX) :]
        name = "transfer_numeric_json"
        requests.append(
            {
                "set_name": name,
                "id": item["id"],
                "messages": exam.build_messages({**item, "question": question}),
                "max_new_tokens": 1024,
                "source": {
                    "file": "transfer_exam.jsonl",
                    "id": item["id"],
                    "removed_prefix": TRANSFER_PREFIX,
                },
            }
        )
        targets.append(
            {
                "set_name": name,
                "id": item["id"],
                "entity_id": item["entity_id"],
                "original_format": "json",
                "question": question,
                "case_question": question,
                "expected": item["answer"],
                "expected_type": type(item["answer"]).__name__,
                "numeric_gold": item["answer"],
                "reference": None,
                "parameters": item["metadata"]["parameters"],
                "choices": None,
            }
        )
    if len({(row["set_name"], row["id"]) for row in requests}) != 100:
        raise ValueError("探针集合／ID不唯一")
    return requests, targets


def build_output_only_probes(
    data_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    requests, targets = build_probes(data_dir)
    original = {row["id"]: row for row in read_rows(data_dir / "qa.jsonl")}
    indexed = {(row["set_name"], row["id"]): row for row in targets}
    result, gold = [], []
    instruction = "只输出合法JSON对象，唯一键为“答案”；不加代码围栏。"
    for request in requests:
        if request["set_name"] != "original":
            continue
        row = original[request["source_qa_id"]]
        old = row["metadata"].get("format_instruction", "")
        messages = []
        for message in row["prompt"]:
            content = message["content"]
            if old:
                content = content.replace(old, "")
            content = content.replace(
                "请用自然中文完整回答，说明相关效果、数值或计算依据。", ""
            ).strip()
            if message["role"] == "system":
                content += instruction
            messages.append({"role": message["role"], "content": content})
        result.append({**request, "set_name": "output_only_json", "messages": messages})
        target = indexed[("original", request["id"])]
        gold.append(
            {
                **target,
                "set_name": "output_only_json",
                "question": messages[-1]["content"],
                "reference": None,
            }
        )
    return result, gold


def extract_boolean(content: str) -> dict[str, Any]:
    """从独立判断断言提取对错；不使用 gold 挑候选。"""
    text = content.strip()
    try:
        parsed = exam.strict_json(text)
        value = parsed.get("答案") if isinstance(parsed, dict) else None
        if value in ("对", "错"):
            return {"parsed_answer": value, "extraction_status": "json"}
    except (ValueError, TypeError):
        pass
    values = []
    for match in re.finditer(
        r"(?:^|[。；;\n])\s*(?:(?:这个|该|此|上述)?(?:回答|作答|判断|答案|说法)?\s*(?:是|为|：|:)?\s*)(不正确|不对|错误|正确|对|错)(?=$|[。；;，,！!\s])",
        text,
    ):
        values.append("错" if match[1] in {"不正确", "不对", "错误", "错"} else "对")
    unique = set(values)
    return {
        "parsed_answer": next(iter(unique)) if len(unique) == 1 else None,
        "extraction_status": "extracted"
        if len(unique) == 1
        else ("ambiguous" if unique else "no_answer"),
    }


def grade_record(raw: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    content = raw["content"]
    expected = target["expected"]
    normal = raw["finish_reason"] == "stop"
    exact = (
        target["reference"] is not None
        and content.strip() == target["reference"].strip()
        and normal
    )
    strict = exam.grade_answer(content, expected)
    choices = target.get("choices")
    if choices:
        choices = {key: str(value) for key, value in choices.items()}
    if expected in ("对", "错"):
        loose = extract_boolean(content)
        loose["correct"] = loose["parsed_answer"] == expected
    else:
        loose = exam.grade_answer_loose(
            content, expected, choices, question=target["question"]
        )
    arithmetic = exam.check_answer_arithmetic(
        content,
        target["case_question"],
        claimed_result=loose.get("parsed_answer")
        if type(loose.get("parsed_answer")) in (int, float)
        else None,
    )
    uncertain = bool(
        re.search(r"可能|也许|或许|不确定|无法确定|不能确定|大概", content)
    )
    auto_correct = (
        bool(exact or strict["correct"] or loose["correct"])
        and normal
        and not arithmetic["contradictory"]
        and not uncertain
    )
    return {
        **raw,
        "target": target,
        "exact": exact,
        "strict": bool(strict["correct"]) and normal,
        "strict_details": strict,
        "loose": bool(loose["correct"]) and normal,
        "loose_details": loose,
        "arithmetic": arithmetic,
        "uncertain_wording": uncertain,
        "automatic_content_correct": auto_correct,
        "full_semantic_review_required": not (exact or strict["correct"]),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def counts(group: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(group),
            **{
                key: sum(bool(row[key]) for row in group)
                for key in (
                    "exact",
                    "strict",
                    "loose",
                    "automatic_content_correct",
                    "full_semantic_review_required",
                )
            },
            "truncated": sum(row["finish_reason"] == "length" for row in group),
        }

    groups = {
        name: [row for row in rows if row["set_name"] == name]
        for name in dict.fromkeys(row["set_name"] for row in rows)
    }
    return {
        "sets": {
            name: {"label": SET_LABELS[name], **counts(group)}
            for name, group in groups.items()
        },
        "by_entity": {
            name: {
                entity: counts(
                    [row for row in group if row["target"]["entity_id"] == entity]
                )
                for entity in sorted({row["target"]["entity_id"] for row in group})
            }
            for name, group in groups.items()
        },
        "by_original_format": {
            name: {
                fmt: counts(
                    [row for row in group if row["target"]["original_format"] == fmt]
                )
                for fmt in sorted({row["target"]["original_format"] for row in group})
            }
            for name, group in groups.items()
        },
        "grading_note": "exact比对原completion；strict/loose复用原闭卷函数。automatic_content_correct额外拒绝算式矛盾；非exact且非strict回复需阅读全文复核，不作自动完整语义证明。",
    }


def run_generator(
    generator: Any,
    requests: list[dict[str, Any]],
    output: Path,
    *,
    model_label: str,
    checkpoint: Path,
    epoch: float,
    global_step: int,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    raw_rows = []
    started = time.perf_counter()
    with (output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for name in dict.fromkeys(row["set_name"] for row in requests):
            group = [row for row in requests if row["set_name"] == name]
            for start in range(0, len(group), batch_size):
                chunk = group[start : start + batch_size]
                before = time.perf_counter()
                completions = generator.generate(
                    [row["messages"] for row in chunk], 1024
                )
                for request, completion in zip(chunk, completions, strict=True):
                    raw = {
                        **request,
                        "model": model_label,
                        "checkpoint": str(checkpoint),
                        "epoch": epoch,
                        "global_step": global_step,
                        "content": completion.content,
                        "usage": completion.usage,
                        "finish_reason": completion.finish_reason,
                        "generation_batch_size": len(chunk),
                        "batch_seconds": time.perf_counter() - before,
                    }
                    stream.write(
                        json.dumps(raw, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    raw_rows.append(raw)
                stream.flush()
        if len(raw_rows) != len(requests):
            raise ValueError("必须完整生成所选探针，禁止静默丢题")
    write_json(
        output / "generation-report.json",
        {
            "rows": len(raw_rows),
            "seconds": time.perf_counter() - started,
            "batch_size": batch_size,
            "max_new_tokens": 1024,
            "do_sample": False,
            "use_model_defaults": False,
            **generator.resources(),
        },
    )
    return raw_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--best",
        type=Path,
        default=ROOT / "outputs/sft/knowledge-diverse-validation/lora_qa/best",
    )
    parser.add_argument(
        "--final",
        type=Path,
        default=ROOT / "outputs/sft/knowledge-diverse-validation/lora_qa/final",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-only-best", action="store_true")
    args = parser.parse_args(argv)
    if args.output_only_best:
        requests, targets = build_output_only_probes(args.data_dir)
        args.output.mkdir(parents=True, exist_ok=True)
        write_rows(args.output / "output-only-requests.jsonl", requests)
        write_rows(args.output / "output-only-targets.jsonl", targets)
        if args.prepare_only:
            print(json.dumps({"requests": len(requests)}, ensure_ascii=False))
            return
        import torch

        output = args.output / "best_epoch2_output_only_json"
        output.mkdir(exist_ok=False)
        best = json.loads((args.best.parent / "best-checkpoint.json").read_text())
        generator = TransformersGenerator(args.model, args.best, "cuda")
        try:
            raw = run_generator(
                generator,
                requests,
                output,
                model_label="best_epoch2",
                checkpoint=args.best,
                epoch=best["epoch"],
                global_step=best["global_step"],
            )
        finally:
            del generator
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        indexed = {(row["set_name"], row["id"]): row for row in targets}
        graded = [
            grade_record(row, indexed[(row["set_name"], row["id"])]) for row in raw
        ]
        write_rows(output / "graded.jsonl", graded)
        write_json(output / "summary.json", summarize(graded))
        print(json.dumps(summarize(graded)["sets"], ensure_ascii=False))
        return
    requests, targets = build_probes(args.data_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("requests.jsonl", requests), ("targets.jsonl", targets)):
        path = args.output / name
        if path.exists() and read_rows(path) != rows:
            raise ValueError(f"已有探针内容不同，拒绝覆盖: {path}")
        write_rows(path, rows)
    write_json(
        args.output / "manifest.json",
        {
            "sets": dict(Counter(row["set_name"] for row in requests)),
            "sources": {
                name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                for name in (
                    "qa.jsonl",
                    "application_cases.json",
                    "transfer_exam.jsonl",
                )
            },
            "model_inputs": "only requests.messages; typed gold in separate targets.jsonl, never passed to generate",
            "main_closed_book_results_replaced": False,
        },
    )
    if args.prepare_only:
        print(
            json.dumps(
                {"requests": len(requests), "output": str(args.output)},
                ensure_ascii=False,
            )
        )
        return
    import torch

    target_index = {(row["set_name"], row["id"]): row for row in targets}
    best = json.loads((args.best.parent / "best-checkpoint.json").read_text())
    final = json.loads((args.final.parent / "training-report.json").read_text())
    summaries = {}
    for label, checkpoint, epoch, step in (
        ("best_epoch2", args.best, best["epoch"], best["global_step"]),
        (
            "final_epoch10",
            args.final,
            final["epochs_completed"],
            final["optimizer_steps"],
        ),
    ):
        output = args.output / label
        output.mkdir(exist_ok=False)
        generator = TransformersGenerator(args.model, checkpoint, "cuda")
        try:
            rows = run_generator(
                generator,
                requests,
                output,
                model_label=label,
                checkpoint=checkpoint,
                epoch=epoch,
                global_step=step,
            )
        finally:
            del generator
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        graded = [
            grade_record(row, target_index[(row["set_name"], row["id"])])
            for row in rows
        ]
        write_rows(output / "graded.jsonl", graded)
        summaries[label] = summarize(graded)
        write_json(output / "summary.json", summaries[label])
        print(
            json.dumps(
                {"checkpoint": label, "sets": summaries[label]["sets"]},
                ensure_ascii=False,
            ),
            flush=True,
        )
    write_json(args.output / "summary.json", summaries)


if __name__ == "__main__":
    main()
