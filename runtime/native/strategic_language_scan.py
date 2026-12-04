"""逐页检查ASCII字词，逐条记录官方名称和固定格式例外。"""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

W = Path(__file__).resolve().parents[1]
FORMATS = re.compile(
    r"v\d+\.\d+\.\d+|(?<=费用)X|(?<=费用：)X|(?<![A-Za-z])X(?![A-Za-z])|(?<=: )(?:true|false)(?=\n|$)|\d+(?:\.\d+)?[eE][+-]?\d+"
)
WORDS = re.compile(r"[A-Za-z]+")
RAW_FORMATS = re.compile(r"v\d+\.\d+\.\d+|(?<=费用)X|(?<=费用：)X")


def scan(text):
    return sorted(set(WORDS.findall(FORMATS.sub("", text))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=W / "out/strategic-pages")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool-jsonl",type=Path,help="全量只读工具页gzip目录")
    args = parser.parse_args()
    terms_file = W.parent / "native-strategy/gamedb/v0.111.0/terms.json"
    terms = json.loads(terms_file.read_text())["terms"]
    official = {
        term["zhs"]: {"id": term["id"], "category": term["category"]}
        for term in terms
        if WORDS.search(term["zhs"]) and re.search(r"[\u4e00-\u9fff]", term["zhs"])
    }
    names = re.compile(
        "|".join(map(re.escape, sorted(official, key=len, reverse=True)))
    )
    pages = 0
    found = []
    words = Counter()
    unknown = Counter()
    files=args.tool_jsonl.glob('*.jsonl.gz') if args.tool_jsonl else (args.base / 'rendered').glob('*/pages.jsonl.gz')
    for file in sorted(files):
        with gzip.open(file, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if args.tool_jsonl:
                    row={**row,'rendered':True,'key':file.name.removesuffix('.jsonl.gz'),'step':row['source_step']}
                if not row["rendered"]:
                    continue
                pages += 1
                hits = sorted(set(WORDS.findall(RAW_FORMATS.sub("", row["text"]))))
                if not hits:
                    continue
                exceptions = [
                    {
                        "name": match,
                        "reason": "游戏官方中文名称原样保留",
                        **official[match],
                    }
                    for match in sorted(set(names.findall(row["text"])))
                ]
                remaining = scan(names.sub("", row["text"]))
                words.update(hits)
                unknown.update(remaining)
                found.append(
                    {
                        "key": row["key"],
                        "step": row["step"],
                        "words": hits,
                        "official_exceptions": exceptions,
                        "format_exceptions": (
                            [
                                {
                                    "name": "X",
                                    "reason": "牌面数学变量或X费",
                                    "lines": [
                                        line
                                        for line in row["text"].splitlines()
                                        if "X" in names.sub("", line)
                                    ],
                                }
                            ]
                            if "X" in names.sub("", row["text"])
                            else []
                        ) + [{'name':literal,'reason':'结构化布尔值或引擎数值的科学计数法'} for literal in sorted(set(re.findall(r'(?<=: )(?:true|false)(?=\n|$)|\d+(?:\.\d+)?[eE][+-]?\d+',row['text'])))],
                        "unexplained": remaining,
                        "lines": [s for s in row["text"].splitlines() if scan(s)],
                    }
                )
    result = {
        "pages": pages,
        "pages_with_ascii": len(found),
        "pages_with_unexplained_ascii": sum(bool(row["unexplained"]) for row in found),
        "word_counts": dict(words),
        "unexplained_word_counts": dict(unknown),
        "official_terms_source": str(terms_file.relative_to(W.parent)),
        "fixed_formats_excluded": [
            "v<版本号>",
            "费用X",
            "独立数学变量X（含X费、X点、X次及X的表达式）",
            "结构化布尔值true/false",
            "引擎数值科学计数法（含浮点概率的微小残差）",
        ],
        "rows": found,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
