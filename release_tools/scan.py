"""发布树扫描：仅报告文件、行号和类别，绝不输出命中正文。"""

import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PATTERNS = {
    "private_path": re.compile("/" + r"(?:bmbl_data|home|server)/"),
    "identity": re.compile(r"\bcheng" + r"hao\b|\bvp0[0-9]\b|[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "private_host": re.compile(r"(?<![\w.])(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+)"),
    "secret_literal": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,})\b|(?:api_key|api-key|password|access_token)\s*[=:]\s*[\"'][A-Za-z0-9_+/=-]{24,}[\"']", re.IGNORECASE),
    "csharp_body": re.compile(r"namespace\s+[A-Za-z_][\w.]*\s*[;{]|using\s+(?:MegaCrit|Godot|System)\b|public\s+(?:sealed\s+|abstract\s+)?class\s+\w+|public\s+(?:override\s+|static\s+|virtual\s+|async\s+)*(?:Task(?:<[^>]+>)?|int|decimal|void|bool|float|IEnumerable<[^>]+>)\s+\w+\s*\(|\[CompilerGenerated\]|ModelDb\.(?:Card|Relic|Power)<"),
}


def normalized_hash(line):
    line = re.sub(r"\s+", " ", line.strip())
    return hashlib.sha256(line.encode()).hexdigest() if len(line) >= 60 and re.search(r"[;{}()]", line) else None


def scan(root: Path, game_source: Path | None = None, source_index: Path | None = None) -> dict[str, Any]:
    """只扫描 Git 未忽略文件；游戏源码只在内存中构造哈希集合。"""
    names = subprocess.check_output(["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]).decode().split("\0")
    index = set()
    source_files = 0
    if source_index:
        cached = json.loads(source_index.read_text())
        index.update(cached["hashes"])
        source_files = cached["source_files"]
    if game_source:
        sources = list(game_source.rglob("*.cs"))
        source_files = len(sources)

        def hashes(source):
            return {h for line in source.read_text(errors="replace").splitlines() if (h := normalized_hash(line))}

        with ThreadPoolExecutor(max_workers=4) as pool:
            for values in pool.map(hashes, sources):
                index.update(values)
    def scan_file(name):
        findings = []
        p = root / name
        if p.is_symlink():
            return 0, [{"path": name, "line": 0, "category": "symlink"}]
        try:
            content = p.read_text()
        except (UnicodeError, OSError):
            return 1, [{"path": name, "line": 0, "category": "non_text"}]
        for n, line in enumerate(content.splitlines(), 1):
            for category, pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append({"path": name, "line": n, "category": category})
            if normalized_hash(line) in index:
                findings.append({"path": name, "line": n, "category": "exact_game_code_line"})
        return 1, findings

    hits = []
    files = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, findings in pool.map(scan_file, sorted(set(names) - {""})):
            files += count
            hits.extend(findings)
    return {"files": files, "source_files": source_files, "source_line_hashes": len(index), "hits": hits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--game-source", type=Path)
    parser.add_argument("--source-index", type=Path, help="本地只含源码行哈希的缓存")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = scan(args.root, args.game_source, args.source_index)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"files": result["files"], "hits": len(result["hits"])}))
    return int(bool(result["hits"]))


if __name__ == "__main__":
    raise SystemExit(main())
