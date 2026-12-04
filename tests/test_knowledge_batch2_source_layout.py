"""源码展示删除注释残余空格，但不改变Rust词法内容或源码定位。"""

import os
from typing import Any

import pytest

from datagen.knowledge import source
from datagen.knowledge.batch2.source_layout import clean_code, clean_document


def test_comment_only_lines_are_removed_without_flattening_indentation():
    raw = "fn run() {  \n    // 注释一\n    // 注释二\n    let n = 2;   \n\n\n    use_it(n);\n}\n"
    masked = source.strip_comments(raw)
    result = clean_code(masked)
    assert result == "fn run() {\n    let n = 2;\n\n    use_it(n);\n}"
    assert [(t.kind, t.text) for t in source._tokens(result)] == [
        (t.kind, t.text) for t in source._tokens(masked)
    ]
    assert source.strip_comments(raw) == masked


@pytest.mark.parametrize(
    "code",
    [
        "",
        " \n\t\n",
        "\n\nlet n = 1;  \n\n",
        "let a = 1;\n \n\t\nlet b = 2;",
        "let a = 1;\n\n\n\nlet b = 2;",
    ],
)
def test_cleanup_is_idempotent_and_caps_empty_lines(code):
    cleaned = clean_code(code)
    assert clean_code(cleaned) == cleaned
    assert not any(line and not line.strip() for line in cleaned.splitlines())
    assert all(line == line.rstrip() for line in cleaned.splitlines())
    assert "\n\n\n" not in cleaned


@pytest.mark.parametrize("prefix,suffix", [('r#"', '"#'), ('"', '"')])
def test_multiline_string_contents_are_not_changed(prefix, suffix):
    text = (
        "let text = "
        + prefix
        + "first  \n   \n\n\nlast  "
        + suffix
        + ";   \n  \nnext();  "
    )
    cleaned = clean_code(text)
    assert [t.text for t in source._tokens(cleaned)] == [
        t.text for t in source._tokens(text)
    ]
    assert cleaned.endswith(";\nnext();")


def test_document_changes_only_rust_blocks():
    text = "# 标题  \n\n规则。\n\nfile.rs\n```rust\nfn run() {  \n     \n\n\n    go();  \n}\n```\n"
    cleaned = clean_document(text)
    assert cleaned.startswith("# 标题  \n\n规则。\n\nfile.rs\n")
    assert "fn run() {\n\n    go();\n}" in cleaned
    assert clean_document(cleaned) == cleaned


@pytest.mark.parametrize("category", ["monsters", "events", "powers"])
def test_all_three_document_renderers_clean_code_without_changing_evidence(category):
    from datagen.knowledge.batch2 import event_full, monster_text, power_catalog

    code = "fn effect() {  \n    \n\n\n    apply();  \n}"
    record: dict[str, Any] = {
        "path": "folder/effect.rs",
        "start_line": 1,
        "end_line": 6,
        "code": code,
        "layout": "production_indentation_and_line_breaks",
    }
    if category == "monsters":
        document = monster_text.source_text([record])
    elif category == "events":
        document = event_full.render_document("事件", "第一幕", "", [], "", [record])
    else:
        document = power_catalog.document("状态", ["规则。"], [record])
    assert "```rust\n" + clean_code(code) + "\n```" in document
    assert record["code"] == code


@pytest.mark.parametrize("kind", ["text", "json", "jsonl"])
def test_unchanged_products_are_not_rewritten(tmp_path, kind):
    from datagen.knowledge.batch2.generate import _dump, _write_text, write_jsonl

    path = tmp_path / "product"

    def emit(value: Any) -> None:
        if kind == "text":
            _write_text(path, str(value))
        elif kind == "json":
            _dump(path, {"value": value})
        else:
            write_jsonl(path, [{"value": value}])

    emit(1)
    os.utime(path, ns=(1000000000, 1000000000))
    before = path.stat().st_mtime_ns
    emit(1)
    assert path.stat().st_mtime_ns == before
    emit(2)
    assert "2" in path.read_text()
    assert path.stat().st_mtime_ns != before
