"""本地机制撰写对照：只提供客户端与精确合并，不自动执行请求。

output 是 writer_comparison 下的新目录；每次执行独占一个目录，失败也不重发。
请求直接复用 lean_pipeline.prompt 的 messages，不添加工具、提示或历史。
所有 API 成功的最终正文原样保存在 receipt.raw_content；不保存推理正文。
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "data/knowledge/v0/preview/lean/writer_comparison"
TIMEOUT = 900


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key_file: Path
    health_url: str


def _url(value: str) -> str:
    parts = urlsplit(value)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise ValueError("端点URL必须明确，且不能含凭据、查询或片段")
    return value.rstrip("/")


def load_endpoint(path: Path) -> Endpoint:
    """只读标注行中的明确值；支持 Markdown 表格或 label: value 文字。"""
    aliases = {
        "base_url": {"openai base url", "base url", "base_url"},
        "model": {"模型名", "model"},
        "api_key_file": {"api key 文件", "api_key_file", "api key file"},
        "health_url": {"健康检查", "health_url", "health url"},
    }
    found: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("|"):
            cells = line.strip("|").split("|")
            if len(cells) != 2:
                continue
            label, value = cells
        else:
            pair = re.split(r"\s*[:：=]\s*", line, maxsplit=1)
            if len(pair) != 2:
                continue
            label, value = pair
        label = label.strip().strip("*` ").casefold()
        field = next((k for k, names in aliases.items() if label in names), None)
        if field is None:
            continue
        quoted = re.match(r"`([^`]+)`", value.strip())
        value = quoted[1] if quoted else value.strip().strip("\"'")
        if not value or (field in found and found[field] != value):
            raise ValueError("端点字段为空或有冲突")
        found[field] = value
    if set(found) != set(aliases):
        raise ValueError("端点说明缺少必需字段")
    key_file = Path(found["api_key_file"]).expanduser()
    if not key_file.is_absolute():
        key_file = path.resolve().parent / key_file
    return Endpoint(
        base_url=_url(found["base_url"]),
        model=found["model"],
        api_key_file=key_file,
        health_url=_url(found["health_url"]),
    )


def _key(endpoint: Endpoint) -> str:
    try:
        value = endpoint.api_key_file.read_text().strip()
    except (OSError, UnicodeError):
        raise ValueError("无法读取API密钥文件") from None
    if not value or "\n" in value or "\r" in value:
        raise ValueError("API密钥文件为空或含多行")
    return value


def _error(exc: Exception) -> dict[str, Any]:
    """不读取异常消息、response body、request 或 headers。"""
    if isinstance(exc, httpx.HTTPStatusError):
        return {"kind": "HTTPStatusError", "http_status": exc.response.status_code}
    if isinstance(exc, httpx.TimeoutException):
        return {"kind": "TimeoutError", "http_status": None}
    if isinstance(exc, httpx.RequestError):
        return {"kind": "ConnectionError", "http_status": None}
    return {"kind": "ClientError", "http_status": None}


def health_check(endpoint: Endpoint) -> dict[str, Any]:
    """显式调用才访问网络：health 与带密钥 /models，返回值不含凭据。"""
    result: dict[str, Any] = {
        "health": None,
        "models": None,
        "models_authenticated": False,
        "model_exists": False,
        "ok": False,
    }
    with httpx.Client(timeout=TIMEOUT, trust_env=False) as client:
        try:
            reply = client.get(endpoint.health_url)
            result["health"] = {
                "http_status": reply.status_code,
                "ok": reply.is_success,
            }
        except httpx.HTTPError as exc:
            result["health"] = {"ok": False, **_error(exc)}
        try:
            key = _key(endpoint)
        except ValueError:
            result["models"] = {"kind": "KeyFileError", "http_status": None}
            return result
        try:
            reply = client.get(
                f"{endpoint.base_url.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {key}"},
            )
            result["models"] = {"http_status": reply.status_code}
            if reply.is_success:
                result["models_authenticated"] = True
                payload = reply.json()
                result["model_exists"] = any(
                    isinstance(item, dict) and item.get("id") == endpoint.model
                    for item in payload["data"]
                )
        except (
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            result["models"] = _error(exc)
    result["ok"] = bool(
        result["health"]["ok"]
        and result["models_authenticated"]
        and result["model_exists"]
    )
    return result


def _valid_draft(value: Any) -> bool:
    """只检验 WRITER_SCHEMA 结构；事实与引擎检查留给独立复核。"""
    if not isinstance(value, dict) or not isinstance(value.get("documents"), list):
        return False
    seen = set()
    for doc in value["documents"]:
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("entity_id"), str)
            or not doc["entity_id"]
            or doc["entity_id"] in seen
            or not isinstance(doc.get("summary"), str)
            or not isinstance(doc.get("claims"), list)
        ):
            return False
        seen.add(doc["entity_id"])
        claim_ids = set()
        for claim in doc["claims"]:
            if not isinstance(claim, dict):
                return False
            if (
                any(
                    not isinstance(claim.get(k), str) or not claim[k].strip()
                    for k in ("id", "text")
                )
                or claim["id"] in claim_ids
            ):
                return False
            claim_ids.add(claim["id"])
            for key in ("evidence_ids", "check_ids"):
                if not isinstance(claim.get(key), list) or not all(
                    isinstance(item, str) for item in claim[key]
                ):
                    return False
            if "check_specs" in claim and not isinstance(claim["check_specs"], list):
                return False
            qa, exam = claim.get("qa"), claim.get("exam")
            if not isinstance(qa, dict) or not all(
                isinstance(qa.get(key), str) for key in ("question", "answer")
            ):
                return False
            if (
                not isinstance(exam, dict)
                or not isinstance(exam.get("question"), str)
                or not isinstance(exam.get("options"), dict)
                or set(exam["options"]) != set("ABCD")
                or not all(isinstance(v, str) for v in exam["options"].values())
                or exam.get("answer") not in tuple("ABCD")
            ):
                return False
    return True


def _dump(path: Path, value: Any, *, exclusive: bool = False) -> None:
    # marker/初始receipt 使用 x；即使进程中断，也禁止再次发送该目录。
    with path.open("x" if exclusive else "w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _output(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("输出必须位于data/knowledge/v0/preview/lean/writer_comparison")
    if (path / "execution_started.json").exists() or (path / "results.json").exists():
        raise ValueError("已有执行记录，禁止重发；请读取receipt或使用新目录")
    if (path / "receipts").exists() and any((path / "receipts").iterdir()):
        raise ValueError("已有receipt，禁止重发")
    return path


async def run_writers(
    requests: list[dict[str, Any]],
    output: Path,
    endpoint: Endpoint,
    samples: int = 3,
    concurrency: int = 32,
    thinking: bool = True,
    temperature: float = 1.0,
    max_tokens: int = 16384,
) -> list[dict[str, Any]]:
    """每批 messages 原样采样；返回与磁盘 receipt 相同的记录（含 parsed）。

    status=success 才可合并。usage 缺失为 None，completion_tokens 含思考，
    不推算/补零。wall_seconds 含信号量等待，latency_seconds 只计 API 调用。
    关闭思考时，默认 temperature=1.0 自动采用端点推荐的 0.7。
    """
    output = _output(output)
    if samples < 1 or concurrency < 1 or max_tokens < 1 or not requests:
        raise ValueError("请求不能为空，samples/concurrency/max_tokens必须为正")
    clean: list[dict[str, Any]] = []
    ids = set()
    for request in requests:
        identity, messages = request.get("id"), request.get("messages")
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("请求id为空或重复")
        if (
            not isinstance(messages, list)
            or not messages
            or any(
                not isinstance(m, dict)
                or set(m) != {"role", "content"}
                or m["role"] not in {"system", "user", "assistant"}
                or not isinstance(m["content"], str)
                for m in messages
            )
        ):
            raise ValueError("messages必须仅含role与文本content")
        ids.add(identity)
        clean.append({"id": identity, "messages": copy.deepcopy(messages)})
    key = _key(endpoint)
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "model": endpoint.model,
        "max_tokens": max_tokens,
        "temperature": 0.7 if not thinking and temperature == 1.0 else temperature,
        "top_p": 0.95 if thinking else 0.8,
        "presence_penalty": 0 if thinking else 1.5,
        "top_k": 20,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            **({"reasoning_effort": "medium"} if thinking else {}),
        },
    }
    _dump(
        output / "execution_started.json",
        {
            "requests": len(clean),
            "samples": samples,
            "retries": 0,
            "settings": settings,
        },
        exclusive=True,
    )
    (output / "receipts").mkdir(exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)
    batch_started = time.monotonic()

    async def call(
        client: httpx.AsyncClient, request: dict[str, Any], sample: int
    ) -> dict[str, Any]:
        queued = time.monotonic()
        receipt: dict[str, Any] = {
            "request_id": request["id"],
            "sample": sample,
            "seed": sample,
            "messages": request["messages"],
            "settings": settings,
            "status": "started",
            "raw_content": None,
            "reasoning_present": None,
            "reasoning_chars": None,
            "parsed": None,
            "usage": None,
            "finish_reason": None,
            "latency_seconds": None,
            "wall_seconds": None,
            "error": None,
        }
        name = hashlib.sha256(f"{request['id']}\0{sample}".encode()).hexdigest()
        path = output / "receipts" / f"{name}.json"
        _dump(path, receipt, exclusive=True)
        async with semaphore:
            receipt["started_at"] = time.time()
            started = time.monotonic()
            try:
                response = await client.post(
                    f"{endpoint.base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={**settings, "seed": sample, "messages": request["messages"]},
                )
                receipt["latency_seconds"] = time.monotonic() - started
                response.raise_for_status()
            except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
                receipt["error"] = _error(exc)
                receipt["status"] = (
                    "http_error" if receipt["error"]["http_status"] else "api_error"
                )
            else:
                try:
                    payload = response.json()
                    receipt["usage"] = payload.get("usage")
                    choices = payload["choices"]
                    if not choices:
                        receipt["status"] = "empty_choices"
                    else:
                        choice = choices[0]
                        message = choice["message"]
                        reasoning = message.get("reasoning")
                        if not isinstance(reasoning, str) or not reasoning:
                            reasoning = message.get("reasoning_content")
                        receipt["reasoning_present"] = bool(reasoning)
                        receipt["reasoning_chars"] = (
                            len(reasoning) if isinstance(reasoning, str) else 0
                        )
                        content = message.get("content")
                        receipt["raw_content"] = content
                        finish = choice.get("finish_reason")
                        receipt["finish_reason"] = finish
                        if finish != "stop":
                            receipt["status"] = (
                                "truncated" if finish == "length" else "incomplete"
                            )
                        elif not content:
                            receipt["status"] = "empty_content"
                        else:
                            try:
                                draft = json.loads(content)
                            except ValueError:
                                receipt["status"] = "bad_json"
                            else:
                                receipt["parsed"] = draft
                                receipt["status"] = (
                                    "success"
                                    if _valid_draft(draft)
                                    else "invalid_schema"
                                )
                except (ValueError, TypeError, KeyError, AttributeError, IndexError):
                    receipt["status"] = "invalid_response"
            finally:
                if receipt["latency_seconds"] is None:
                    receipt["latency_seconds"] = time.monotonic() - started
                receipt["ended_at"] = time.time()
                receipt["wall_seconds"] = time.monotonic() - queued
                _dump(path, receipt)
        return receipt

    # HTTPTransport 的 retries=0 对应 SDK max_retries=0；不依赖 SDK。
    async with httpx.AsyncClient(
        timeout=TIMEOUT,
        trust_env=False,
        transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
    ) as client:
        results = await asyncio.gather(
            *(
                call(client, request, sample)
                for request in clean
                for sample in range(samples)
            )
        )
    _dump(
        output / "results.json",
        {"wall_seconds": time.monotonic() - batch_started, "results": results},
    )
    return results


def parse_json_content(text: str) -> Any:
    """只移除外空白或完整包裹的 ```json/``` 围栏，再严格解析 JSON。

    不截取 JSON 子串、不补括号、不修改内部正文；解析失败原样抛 ValueError。
    """
    content = text.strip()
    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(?P<body>[\s\S]*?)\r?\n```",
        content,
        flags=re.IGNORECASE,
    )
    if fenced is not None:
        content = fenced["body"]
    return json.loads(content)


def normalize_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """纯派生转换：不修改输入、原始 status/parsed/raw_content 或磁盘文件。

    只允许正常 stop 的 bad_json 尝试剥离完整围栏；截断、HTTP 等失败不提升。
    新增 normalized_status/normalized_parsed，供 merge_samples 使用。
    """
    normalized = copy.deepcopy(results)
    for result in normalized:
        status = result.get("status", "invalid_result")
        result["normalized_status"] = status
        result["normalized_parsed"] = (
            result.get("parsed") if status == "success" else None
        )
        if (
            status != "bad_json"
            or result.get("finish_reason") != "stop"
            or not isinstance(result.get("raw_content"), str)
        ):
            continue
        try:
            parsed = parse_json_content(result["raw_content"])
        except ValueError:
            continue
        result["normalized_parsed"] = parsed
        result["normalized_status"] = (
            "success" if _valid_draft(parsed) else "invalid_schema"
        )
    return normalized


def merge_samples(
    results: list[dict[str, Any]], expected_ids: list[str]
) -> dict[str, Any]:
    """按实体、NFKC＋连续空白规整后的 text 精确去重；不做语义判断。

    保留第一条完整 claim（仅重编号）；其余同文 claim 的全部字段保存在
    metadata.duplicates。缺失实体/全失败明确标记 incomplete/failed。
    若有 normalize_results 派生字段，采用 normalized_status/normalized_parsed。
    """
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("expected_ids重复")
    documents: dict[str, dict[str, Any]] = {}
    index: dict[str, dict[str, str]] = {identity: {} for identity in expected_ids}
    provenance: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    successful_samples = 0
    for result_index, result in enumerate(results):
        source = {
            "result_index": result_index,
            "request_id": result.get("request_id"),
            "sample": result.get("sample"),
        }
        status = result.get("normalized_status", result.get("status", "invalid_result"))
        draft: Any = (
            result.get("normalized_parsed")
            if "normalized_status" in result
            else result.get("parsed")
        )
        if status != "success" or not _valid_draft(draft):
            rejected.append(
                {
                    **source,
                    "status": "invalid_schema" if status == "success" else status,
                }
            )
            continue
        successful_samples += 1
        for doc in draft["documents"]:
            identity = doc["entity_id"]
            if identity not in index:
                rejected.append(
                    {**source, "entity_id": identity, "status": "unexpected_entity"}
                )
                continue
            if identity not in documents:
                documents[identity] = {
                    **copy.deepcopy(doc),
                    "claims": [],
                }
            target = documents[identity]
            # 第一个非空概括原样采用；不拼接推测新结论。
            if not target["summary"].strip() and doc["summary"].strip():
                target["summary"] = doc["summary"]
            for claim in doc["claims"]:
                normalized = " ".join(
                    unicodedata.normalize("NFKC", claim["text"]).split()
                )
                origin = {**source, "entity_id": identity, "original_id": claim["id"]}
                if normalized in index[identity]:
                    duplicates.append(
                        {
                            **origin,
                            "merged_id": index[identity][normalized],
                            "claim": copy.deepcopy(claim),
                        }
                    )
                    continue
                merged_id = f"c{len(target['claims']) + 1:03d}"
                index[identity][normalized] = merged_id
                target["claims"].append({**copy.deepcopy(claim), "id": merged_id})
                provenance.append({**origin, "merged_id": merged_id})
    missing = [identity for identity in expected_ids if identity not in documents]
    empty = [identity for identity, doc in documents.items() if not doc["claims"]]
    return {
        "documents": [
            documents[identity] for identity in expected_ids if identity in documents
        ],
        "metadata": {
            "status": "failed"
            if not successful_samples
            else "incomplete"
            if missing or empty
            else "success",
            "successful_samples": successful_samples,
            "missing_entity_ids": missing,
            "empty_entity_ids": empty,
            "duplicates": duplicates,
            "provenance": provenance,
            "rejected": rejected,
        },
    }


def main(argv: list[str] | None = None) -> None:
    """默认只读计划；只有显式 --execute 才检查健康并调用本地撰写服务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=Path, required=True, help="冻结的{id,messages}列表JSON"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="writer_comparison下新的输出目录"
    )
    parser.add_argument(
        "--endpoint", type=Path, default=ROOT / "runtime/qwen27b/ENDPOINT.md"
    )
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="含entities字符串列表的计划JSON，或实体ID列表JSON",
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--thinking", choices=("on", "off"), default="on")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="显式允许健康检查与真实撰写请求；默认dry-run",
    )
    args = parser.parse_args(argv)
    try:
        output = _output(args.output)
        if output.exists() and any(output.iterdir()):
            parser.error("输出目录必须是新的或空的，禁止覆盖现有对照数据")
        endpoint = load_endpoint(args.endpoint)
        requests = json.loads(args.requests.read_text())
        plan = json.loads(args.plan.read_text())
        expected_ids = plan.get("entities") if isinstance(plan, dict) else plan
    except (OSError, UnicodeError, ValueError, TypeError):
        parser.error("输入文件或输出目录无效；已有执行记录/receipt禁止重发")
    if (
        not isinstance(requests, list)
        or not requests
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("messages"), list)
            for item in requests
        )
    ):
        parser.error("requests必须是非空的{id,messages}列表")
    if (
        not isinstance(expected_ids, list)
        or not expected_ids
        or not all(isinstance(identity, str) and identity for identity in expected_ids)
        or len(set(expected_ids)) != len(expected_ids)
    ):
        parser.error("plan需要非空且不重复的实体ID字符串列表（entities）")
    if min(args.samples, args.concurrency, args.max_tokens) < 1:
        parser.error("samples/concurrency/max-tokens必须为正")
    summary = {
        "dry_run": not args.execute,
        "output": str(output),
        "model": endpoint.model,
        "entities": len(expected_ids),
        "requests": len(requests),
        "samples": args.samples,
        "calls": len(requests) * args.samples,
        "concurrency": args.concurrency,
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "retries": 0,
    }
    if not args.execute:
        print(json.dumps(summary, ensure_ascii=False))
        return
    health = health_check(endpoint)
    if not health["ok"]:
        parser.exit(
            1,
            json.dumps(
                {"error": "健康或认证检查失败，未调用撰写API", "health": health},
                ensure_ascii=False,
            )
            + "\n",
        )
    results = asyncio.run(
        run_writers(
            requests,
            output,
            endpoint,
            samples=args.samples,
            concurrency=args.concurrency,
            thinking=args.thinking == "on",
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    )
    normalized = normalize_results(results)
    merged = merge_samples(normalized, expected_ids)
    _dump(output / "normalized_results.json", normalized, exclusive=True)
    _dump(output / "merged.json", merged, exclusive=True)
    print(
        json.dumps(
            {**summary, "merge_status": merged["metadata"]["status"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
