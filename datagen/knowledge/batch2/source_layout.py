"""第二批源码展示空白清理；保留源码定位与字符串字面量内容。"""

from __future__ import annotations

import re

from datagen.knowledge.source import scan_rust

RUST_BLOCK = re.compile(r"(?m)^```rust\n(.*?)\n```(?=\n|$)", re.DOTALL)


def clean_code(code: str) -> str:
    """删除注释遗留的空格行，去行尾空格，原有空行至多保留一行。"""
    literals = [(t.start, t.end) for t in scan_rust(code) if t.kind == "literal"]

    def literal_content(first: int, last: int) -> bool:
        return any(a < last and b > first for a, b in literals)

    lines: list[str] = []
    offset = 0
    for raw in code.splitlines(keepends=True):
        line = raw.removesuffix("\n").removesuffix("\r")
        end = offset + len(raw)
        if not line.strip():
            if literal_content(offset, end):
                lines.append(line)
            elif not line and lines and lines[-1]:
                lines.append("")
        else:
            trimmed = line.rstrip()
            lines.append(
                line
                if literal_content(offset + len(trimmed), offset + len(line))
                else trimmed
            )
        offset = end
    return "\n".join(lines).strip("\n")


def clean_document(document: str) -> str:
    """仅清理Rust块，中文规则与数值表保持原样。"""
    return RUST_BLOCK.sub(lambda m: "```rust\n" + clean_code(m[1]) + "\n```", document)
