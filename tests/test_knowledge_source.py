"""机制源码抽取：词法保真、生产项隔离、v0.111 版本与已审阅样例。"""

import re
from pathlib import Path

import pytest

from datagen.knowledge import source


def test_comments_preserve_literals_lifetimes_and_token_boundaries():
    rust = r"""//! doc
fn f<'a>(s: &'a str, t: &'static str) {
    let plain = "https://a/*b*/\\\"//c"; // comment
    let raw = r###"// /* \" #\" }"###;
    let bytes = br##"/* keep */ //"##;
    let c_raw = cr#"// keep"#;
    let c = c"/* keep */";
    let byte = b'/';
    let escaped = '\'';
    let slash = '\\';
    let unicode = '\u{1F980}';
    let hex = '\x2f';
    let chinese = '中';
    'label: loop { break 'label; }
    let a = left/* outer /* nested */ rest */+right;
}
"""
    cleaned = source.strip_comments(rust)
    original_tokens = [
        (t.text, t.kind) for t in source.scan_rust(rust) if t.kind != "comment"
    ]
    clean_tokens = [(t.text, t.kind) for t in source.scan_rust(cleaned)]
    assert original_tokens == clean_tokens
    assert len(cleaned) == len(rust)
    assert cleaned.count("\n") == rust.count("\n")
    assert "left" in cleaned and "+right" in cleaned
    assert "outer" not in cleaned
    assert "'static" in cleaned and "'label" in cleaned
    assert not any(t.kind == "comment" for t in source.scan_rust(cleaned))


@pytest.mark.parametrize("rust", ["/* nested /* */", 'r###"abc"##', '"unclosed'])
def test_unclosed_input_fails_closed(rust):
    with pytest.raises(ValueError):
        source.production_rust(rust)


def test_documentation_attributes_are_scrubbed_without_touching_literals():
    text = '#![doc = "module docs"]\n#[doc = concat!("quoted docs", "more")]\nfn f() { let s = "#[doc = keep]"; }'
    clean = source.production_rust(text)
    assert "module docs" not in clean and "quoted docs" not in clean
    assert "fn f()" in clean and '"#[doc = keep]"' in clean
    assert clean.count("\n") == text.count("\n")


def test_strip_tests_does_not_truncate_later_production():
    rust = """
#[allow(dead_code)]
#[cfg( test )]
mod arbitrary_name { #[test] fn x() { let s = "} /*"; } }
fn before() { }
#[cfg(test)] mod external;
#[test]
#[should_panic]
fn standalone() { panic!("}") }
#[tokio::test]
async fn async_test() {}
#[cfg(all(test, feature = "extra"))]
fn extra_test() {}
#[cfg(not(test))]
fn production() { let text = "#[test] fn string_only() {}"; }
fn after() { }
"""
    clean = source.production_rust(rust)
    assert all(
        x not in clean
        for x in (
            "arbitrary_name",
            "external",
            "standalone",
            "async_test",
            "extra_test",
        )
    )
    assert "fn before" in clean and "fn after" in clean and "fn production" in clean
    assert '"#[test] fn string_only() {}"' in clean
    assert clean.count("\n") == rust.count("\n")


@pytest.mark.parametrize(
    ("condition", "chosen"),
    [
        ("state.game_version >= sts2_core::GameVersion::V0_113_0", "old"),
        ("version >= crate::GameVersion::V0_111_0", "new"),
        ("version < GameVersion::V0_111_0", "old"),
        ("version == GameVersion::V0_111_0", "new"),
        ("!is_v0113(version)", "new"),
    ],
)
def test_safe_version_conditions(condition, chosen):
    code, count = source.specialize_v0111(
        f'fn f() {{ let x = if {condition} {{ "new" }} else {{ "old" }}; }}'
    )
    assert count == 1
    assert f'"{chosen}"' in code
    assert ('"old"' if chosen == "new" else '"new"') not in code
    assert "if" not in code
    source._pairs(source._tokens(code))


def test_unsupported_version_condition_is_not_guessed():
    rust = "fn f() { if state.game_version >= GameVersion::V0_111_0 && uncertain() { changed(); } }"
    code, count = source.specialize_v0111(rust)
    assert code == rust and count == 0
    assert source.version_branch_count(code) == 1


def test_partial_fragment_keeps_version_condition():
    rust = "if version >= GameVersion::V0_111_0 { something();"
    assert source.specialize_v0111(rust) == (rust, 0)


@pytest.mark.parametrize(
    ("category", "ident"),
    [(c, i) for c, ids in source.SUPPORTED_ENTITIES.items() for i in ids],
)
def test_reviewed_entities_have_real_clean_production_sources(category, ident):
    fragments = source.extract_entity(category, ident)
    assert fragments
    for part in fragments:
        assert Path(source.ROOT / part["path"]).is_file()
        assert 1 <= part["start_line"] <= part["end_line"]
        assert part["code"].strip()
        tokens = source.scan_rust(part["code"])
        assert not any(t.kind == "comment" for t in tokens)
        code_tokens = "".join(t.text for t in tokens if t.kind == "code")
        assert "#[cfg(test)]" not in code_tokens
        assert "#[test]" not in code_tokens
        assert "modtests{" not in code_tokens
        assert part["version_status"] in (
            "v0.111.0",
            "contains_other_versions",
            "version_parameter_fixed",
        )
        if part["version_status"] == "version_parameter_fixed":
            assert "传参固定为 GameVersion::V0_111_0" in part["version_note"]
        assert "v0.111.0" in part["version_note"]
        counts = part["version_branches"]
        assert counts["candidate_if_count"] == sum(
            counts[k]
            for k in (
                "directly_evaluated_if_count",
                "remaining_if_count",
                "removed_with_parent_if_count",
            )
        )


def test_memento_mori_no_future_target_selection():
    fragments = source.extract_entity("card", "MEMENTO_MORI")
    code = fragments[0]["code"]
    assert "lowest" not in code and "V0_113_0" not in code
    assert "cards_discarded_this_turn" in code
    assert "Some(11)" in code
    assert fragments[0]["version_branches"]["directly_evaluated_if_count"] == 2


def test_reave_overlay_and_generated_soul_dependencies():
    fragments = source.extract_entity("cards", "REAVE")
    code = "\n".join(x["code"] for x in fragments)
    assert "s.base_damage = 10" in code
    assert "CardId::Reave => damage(13)" in code
    assert "spawn_card_into_draw_pile_random_position" in code
    assert "let draws = if upgraded { 3 } else { 2 }" in code
    assert "10/13" in fragments[0]["version_note"]
    assert fragments[0]["version_status"] == "contains_other_versions"


def test_precise_cut_has_real_calculated_preview():
    code = source.extract_entity("cards", "PRECISE_CUT")[0]["code"]
    assert "preview_precise_cut" in code and "saturating_sub" in code
    with pytest.raises(KeyError):
        source.extract_entity("cards", "CALCULATED_GAMBLE")
    with pytest.raises(KeyError):
        source.extract_entity("monsters", "JAW_WORM")


def test_enemy_specific_helpers_and_version_table_labels():
    beetle = source.extract_entity("monsters", "SHRINKER_BEETLE")
    assert any(
        "fn shrink_seated" in s["code"] and "amount: -1" in s["code"] for s in beetle
    )
    boss = source.extract_entity("monsters", "AEONGLASS")
    assert any(
        "V0111_ATTACK_VALUES" in s["version_note"] and "22, 26" in s["code"]
        for s in boss
    )
    assert any("aeonglass_bump_existing_withers" in s["code"] for s in boss)
    assert not any("V0113_ATTACK_VALUES" in s["version_note"] for s in boss)


def test_relic_sources_include_spec_and_installer():
    for ident in source.SUPPORTED_ENTITIES["relics"]:
        fragments = source.extract_entity("relics", ident)
        assert any(s["path"].startswith(source.CONTENT + "relics/") for s in fragments)
        assert any(f"{ident.lower()}::install();" in s["code"] for s in fragments)
        assert all(
            "fake_anchor" not in s["code"] for s in fragments if ident == "ANCHOR"
        )


def test_retained_version_comparison_has_explicit_target_truth():
    echo = source.extract_entity("cards", "ECHO_FORM")
    gate = next(s for s in echo if "fn multi_play_stops_v0111" in s["code"])
    assert gate["version_status"] == "contains_other_versions"
    assert "V0_111_0 = true" in gate["version_note"]


def test_engine_documents_real_tokenizer_budget_and_inventory():
    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_path = source.ROOT / "models/Qwen3-4B-Instruct-2507/tokenizer.json"
    if not tokenizer_path.is_file():
        pytest.skip("本地 tokenizer 不在此检出目录")
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    docs, inventory = source.engine_documents(count)
    assert 8 <= len(docs) <= 15
    assert sum(d["tokens"] for d in docs) == 52881
    assert {
        "伤害结算",
        "格挡",
        "状态施加",
        "费用",
        "抽牌与洗牌",
        "回合开始",
        "回合结束",
    } <= {d["topic"] for d in docs}
    assert docs[0]["topic"] == "伤害结算" and docs[1]["topic"] == "格挡"
    assert sum(d["tokens"] >= 3000 for d in docs) > len(docs) // 2
    for doc in docs:
        assert doc["tokens"] == count(doc["text"]) <= 6000
        assert "version_note" not in doc["text"]
        assert "去注释" not in doc["text"] and "已求值裁剪" not in doc["text"]
        assert not re.search(r"(?:core|content)/[^\n]+:\d+", doc["text"])
        for part in doc["sources"]:
            assert not any(t.kind == "comment" for t in source.scan_rust(part["code"]))
            source._pairs(source._tokens(part["code"]))
    assert len(inventory["documents"]) == len(docs)
    assert all(
        row["code_tokens"] > 0 and row["code_lines"] > 0
        for row in inventory["documents"]
    )
    coverage = {r["path"]: r for r in inventory["coverage"]}
    stub = coverage["core/powers/colorless.rs"]
    assert stub["production_tokens"] == 0 and stub["inclusion_ratio"] is None
    assert stub["reason"] == "仅含注释，无生产代码"
    assert "core/coop.rs" not in coverage
    assert source.CORE + "coop.rs" not in source._public_paths()
    for path in ("core/hooks.rs", "core/combat_loop.rs"):
        row = coverage[path]
        assert 0 < row["code_tokens_included"] < row["production_tokens"]
        assert row["reason"]
    for path, responsibilities in {
        "core/run_manager.rs": ("阶段推进", "奖励领取", "跨幕"),
        "core/runstate.rs": ("整局资源", "入房", "牌组持久变化"),
        "core/lib.rs": ("动作分发", "选择恢复", "注册接口"),
        "core/relic_effects/channels.rs": ("监听器注册", "拥有者筛选", "分发"),
        "core/hooks.rs": ("伤害修正", "格挡", "费用", "出牌前后"),
        "core/combat_loop.rs": (
            "回合开始",
            "回合结束",
            "出牌",
            "战斗结束",
            "敌方行动执行",
        ),
    }.items():
        assert all(word in coverage[path]["reason"] for word in responsibilities)
    assert any(
        row["included_tokens"] == 0 and row["production_tokens"] > 0
        for row in inventory["files"]
    )
    assert all(row["reason"] for row in inventory["files"])
    assert len(inventory["files"]) < 100
    assert inventory["version_branches"]["candidate_if_count"] > 0


def test_entities_only_include_specific_implementation():
    forbidden = re.compile(
        r"\bfn\s+(?:hp_roll_for|min_initial_hp_for|max_initial_hp_for|scaled_damage|scaled_buff|tough_block|deadly_block|apply_ascension_attack_scaling|apply_v0111_attack_values|spawn_card_into_pile|spawn_card_into_pile_with_origin)\b"
    )
    for category, ids in source.SUPPORTED_ENTITIES.items():
        for ident in ids:
            code = "\n".join(s["code"] for s in source.extract_entity(category, ident))
            assert not forbidden.search(code), (category, ident)
    for ident in ("SHRINKER_BEETLE", "NIBBIT", "FUZZY_WURM_CRAWLER"):
        assert (
            sum(len(s["code"]) for s in source.extract_entity("monsters", ident)) < 5000
        )


def test_long_function_splits_at_whole_top_level_statements():
    code = "fn example() {" + "".join(f"let value{i} = {i};" for i in range(20)) + "}"
    part: source.Source = {
        "path": "synthetic.rs",
        "start_line": 1,
        "end_line": 1,
        "code": code,
        "version_status": "v0.111.0",
        "version_note": "metadata only",
        "version_branches": {
            "candidate_if_count": 0,
            "directly_evaluated_if_count": 0,
            "remaining_if_count": 0,
            "removed_with_parent_if_count": 0,
        },
    }
    pieces = source._split_function(part, len, 80)
    assert len(pieces) > 1
    for piece in pieces:
        assert len(piece["code"]) <= 80
        assert piece.get("parent_signature") == "fn example()"
        source._pairs(source._tokens(piece["code"]))
        rendered = source._render_engine({"description": "负责演示函数分段。"}, [piece])
        assert (
            f"父函数：fn example()；第{piece.get('part')}/{piece.get('parts')}段。"
            in rendered
        )
        assert "metadata only" not in rendered
    assert "父函数：" not in source._render_engine(
        {"description": "负责完整函数。"}, [part]
    )
    actual = [t.text for p in pieces for t in source._tokens(p["code"])]
    expected = [t.text for t in source._tokens(code[code.index("{") + 1 : -1])]
    assert actual == expected
    with pytest.raises(ValueError, match="完整顶层语句"):
        source._split_function(part, len, 5)


def test_engine_documents_refuse_truncation():
    with pytest.raises(ValueError, match="超过"):
        source.engine_documents(lambda _: 6001)


def test_pinned_source_change_requires_reaudit(monkeypatch, tmp_path):
    name = source.CORE + "hooks.rs"
    target = tmp_path / name
    target.parent.mkdir(parents=True)
    target.write_text("fn changed() {}")
    source._file.cache_clear()
    monkeypatch.setattr(source, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="必须重新审阅"):
        source._file(name)
    source._file.cache_clear()
