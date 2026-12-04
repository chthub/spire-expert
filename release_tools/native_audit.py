"""C# 宿主方法来源比对；输出位置、长度与相似度，不输出源码或 token。"""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tree_sitter_c_sharp
from rapidfuzz import fuzz, process
from tree_sitter import Language, Parser

KINDS = {"method_declaration", "constructor_declaration", "destructor_declaration", "operator_declaration", "conversion_operator_declaration", "accessor_declaration", "local_function_statement", "property_declaration", "indexer_declaration"}


def files(root):
    for directory, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {"obj", "bin", ".git", ".venv", "__pycache__"}]
        for name in sorted(names):
            if name.endswith(".cs"):
                yield Path(directory) / name


def parse_file(item):
    label, root, path = item
    raw = path.read_bytes()
    tree = Parser(Language(tree_sitter_c_sharp.language())).parse(raw)
    methods = []

    def walk(node, parents):
        name = node.child_by_field_name("name")
        own_name = raw[name.start_byte:name.end_byte].decode() if name else node.type
        if node.type in {"class_declaration", "struct_declaration", "record_declaration", "namespace_declaration", "file_scoped_namespace_declaration"}:
            parents = parents + [own_name]
        if node.type in KINDS:
            body = node.child_by_field_name("body")
            if body is None:
                body = next((c for c in node.children if c.type in {"block", "arrow_expression_clause"}), None)
            if body is not None:
                if node.type in {"property_declaration", "indexer_declaration"}:
                    own_name += ".get"
                identifiers, normalized = [], []

                def tokens(n, ids, lex):
                    if n.type == "comment":
                        return
                    if n.type in {"string_literal", "verbatim_string_literal", "raw_string_literal", "string_content", "string_fragment", "character_literal"}:
                        lex.append("STRING")
                        return
                    if not n.children:
                        value = raw[n.start_byte:n.end_byte].decode(errors="replace")
                        if n.type == "identifier":
                            ids.append(value)
                            lex.append("ID")
                        elif value.strip():
                            lex.append(value)
                    else:
                        for child in n.children:
                            tokens(child, ids, lex)
                tokens(body, identifiers, normalized)
                statement_units = []

                def collect_statements(n):
                    if n.type.endswith("_statement") or n.type == "arrow_expression_clause":
                        # 每个归一化 AST 语句是一个序列元素，嵌套语句按前序排列。
                        unit_tokens = []
                        tokens(n, [], unit_tokens)
                        canonical = n.type + " " + " ".join(unit_tokens)
                        statement_units.append(hashlib.sha256(canonical.encode()).hexdigest())
                    for child in n.children:
                        collect_statements(child)

                collect_statements(body)
                methods.append({"file": label + "/" + str(path.relative_to(root)), "method": ".".join(parents + [own_name]), "line": node.start_point.row + 1, "end_line": node.end_point.row + 1, "lines": node.end_point.row - node.start_point.row + 1, "body_hash": hashlib.sha256(raw[body.start_byte:body.end_byte]).hexdigest(), "identifiers": identifiers, "statements": normalized, "normalized_statements": statement_units})
            parents = parents + [own_name]
        for child in node.children:
            walk(child, parents)
    walk(tree.root_node, [])
    return {"file": label + "/" + str(path.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest(), "lines": raw.count(b"\n") + 1, "parse_error": tree.root_node.has_error, "methods": methods}


def compare(queries, references):
    result = [{} for _ in queries]
    if not references:
        return result
    for key in ("identifiers", "statements", "normalized_statements"):
        # 全量比较每个方法；没有候选预筛选，返回全库最高 LCS 相似度。
        matrix = process.cdist([q[key] for q in queries], [r[key] for r in references], scorer=fuzz.ratio, workers=4, dtype=np.float32)
        for i, query in enumerate(queries):
            best = int(matrix[i].argmax())
            ref = references[best]
            result[i][key] = {"score": round(float(matrix[i, best]), 4) if query[key] else 0.0, "file": ref["file"], "method": ref["method"], "line": ref["line"], "end_line": ref["end_line"], "exact_body": query["body_hash"] == ref["body_hash"], "query_tokens": len(query[key]), "reference_tokens": len(ref[key])}
        del matrix
    return result


def group(value):
    label, directory = value.split("=", 1)
    return label, Path(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", action="append", type=group, required=True)
    parser.add_argument("--game-source", type=Path, required=True)
    parser.add_argument("--upstream", action="append", type=group, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = [("ours", args.ours), ("game", [("game", args.game_source)]), ("upstream", args.upstream)]
    data = {}
    for kind, roots in groups:
        jobs = [(label, root, p) for label, root in roots for p in files(root)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            data[kind] = list(pool.map(parse_file, jobs))
        print(kind, "files", len(data[kind]), "methods", sum(len(f["methods"]) for f in data[kind]), flush=True)
    ours = [m for f in data["ours"] for m in f["methods"]]
    # 同内容变体只计算一次，输出仍逐个文件、逐个方法列出。
    unique = {}
    for method in ours:
        unique.setdefault(method["body_hash"], method)
    queries = list(unique.values())
    comparisons = {}
    for kind in ("game", "upstream"):
        refs = [m for f in data[kind] for m in f["methods"]]
        comparisons[kind] = dict(zip(unique, compare(queries, refs), strict=True))
    output = {"metric": "2*LCS/(查询序列长度+参考序列长度)，百分数；identifiers 保留代码标识符；normalized_statements 为 AST 前序语句规范形式哈希序列；statements 为辅助词法 token 序列。归一化将标识符改为 ID、字符串内容改为 STRING，保留插值代码、数值和运算符", "files": [{k: v for k, v in f.items() if k != "methods"} for f in data["ours"]], "game_files": len(data["game"]), "game_parse_error_files": [f["file"] for f in data["game"] if f["parse_error"]], "upstream_parse_error_files": [f["file"] for f in data["upstream"] if f["parse_error"]], "game_methods": sum(len(f["methods"]) for f in data["game"]), "upstream_files": len(data["upstream"]), "methods": []}
    for method in ours:
        row = {k: v for k, v in method.items() if k not in {"identifiers", "statements", "normalized_statements"}}
        row["identifier_tokens"] = len(method["identifiers"])
        row["statement_tokens"] = len(method["statements"])
        row["normalized_statement_count"] = len(method["normalized_statements"])
        row.update({kind: comparisons[kind][method["body_hash"]] for kind in comparisons})
        output["methods"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print("audited methods", len(ours), "unique bodies", len(queries), flush=True)


if __name__ == "__main__":
    main()
