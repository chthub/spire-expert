"""游戏本体本地化（v0.111.1）与项目现有文本来源的全量比对。

比对三组：
1. codex 本地化原表（gamedb/raw/codex/stable，旧术语表来源）与游戏本地化，逐键逐语言。
2. 模拟器自带英文本地化（third_party/spire-mentor/sts2-pycli/localization_eng_v0.111.0）与游戏英文，逐键。
3. 数据库（gamedb/v0.111.0/*.json）的名称、描述模板、渲染描述与游戏本地化，逐实体。

分类：same（逐字相同，不输出）、format（只差格式：SmartFormat↔ICU 转写、撇号转义、能量图标写法、
层级键写法）、codex（codex 导出有误或过期：占位名、错误代入的数值、缺失的翻译、虚构条目）、
version（v0.111.0 与 v0.111.1 的真实差异）。

输出：log/游戏本体导出校准/本地化差异.tsv 与 本地化比对汇总.json。
用法：uv run python gamedb/compare_game_loc.py [--db-only]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gamedb.game_loc import canon, load, strip_markup, text

CODEX = ROOT / "gamedb" / "raw" / "codex" / "stable"
SIM_EN = (
    ROOT / "third_party" / "spire-mentor" / "sts2-pycli" / "localization_eng_v0.111.0"
)
DB = ROOT / "gamedb" / "v0.111.0"
OUT = ROOT / "log" / "游戏本体导出校准"
LANGS = ("zhs", "eng")
# 人工逐条核对为格式差异（ICU 分支顺序或重复分支不同，渲染结果相同）。
MANUAL_FORMAT = {
    ("cards", "ONE_TWO_PUNCH.description"),
    ("run_history", "MAP_POINT_HISTORY.room_stats"),
}
FIELDS = (
    "对比",
    "类别",
    "实体或键",
    "字段",
    "语言",
    "现有值",
    "游戏值",
    "分类",
    "说明",
)


def _flat(d: dict[str, Any], prefix: str = "") -> Any:
    for k, v in d.items():
        kk = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            yield from _flat(v, kk)
        else:
            yield kk, v


def codex_rows() -> list[dict[str, str]]:
    game = load()
    have: dict[tuple[str, str], dict[str, Any]] = {}
    for lang in LANGS:
        for f in sorted((CODEX / lang).glob("*.json")):
            for k, v in _flat(json.loads(f.read_text(encoding="utf-8"))):
                have.setdefault((f.stem, k), {})[lang] = v
    rows = []
    for key in sorted(set(game) | set(have)):
        g, c = game.get(key), have.get(key)
        if c is None and key in game and (key[0], key[1] + ".!") in have:
            c = have[(key[0], key[1] + ".!")]
        if g is None:
            if key[1].endswith(".!") and (key[0], key[1][:-2]) in game:
                continue
            rows.append(
                _row(
                    "codex↔游戏",
                    key[0],
                    key[1],
                    "键",
                    "",
                    "存在",
                    "缺键",
                    "codex",
                    "codex 有、游戏无",
                )
            )
            continue
        for lang in LANGS:
            a, b = (c or {}).get(lang), g[lang]
            if a == b:
                continue
            if a is None and b in ("", None):
                continue
            kind = "format" if canon(a) == canon(b) or key in MANUAL_FORMAT else "codex"
            note = "SmartFormat↔ICU 转写" if kind == "format" else ""
            if kind == "format" and key[1] + ".!" in {
                k for _, k in have if _ == key[0]
            }:
                note = "codex 把同名叶子键写成“键.!”"
            rows.append(
                _row("codex↔游戏", key[0], key[1], "文本", lang, a, b, kind, note)
            )
    return rows


def sim_rows() -> list[dict[str, str]]:
    game = load()
    rows = []
    for f in sorted(SIM_EN.glob("*.json")):
        for k, v in json.loads(f.read_text(encoding="utf-8")).items():
            g = game.get((f.stem, k))
            if g is None:
                continue  # 模拟器保留旧版本独有键（见其 BUILD.txt），不计差异
            if g["eng"] != v:
                kind = "format" if canon(g["eng"]) == canon(v) else "version"
                rows.append(
                    _row(
                        "模拟器v0.111.0英文↔游戏",
                        f.stem,
                        k,
                        "文本",
                        "eng",
                        v,
                        g["eng"],
                        kind,
                        "",
                    )
                )
    return rows


def _row(
    cmp: str,
    cat: str,
    key: str,
    field: str,
    lang: str,
    old: Any,
    new: Any,
    kind: str,
    note: str,
) -> dict[str, str]:
    def s(x: Any) -> str:
        return "" if x is None else str(x).replace("\t", " ").replace("\n", "\\n")

    return dict(zip(FIELDS, (cmp, cat, key, field, lang, s(old), s(new), kind, note)))


def _tmpl_re(t: str) -> re.Pattern[str]:
    out, depth = "", 0
    for p in re.split(r"(\{|\})", strip_markup(t).replace("''", "'")):
        if p == "{":
            out += "(?:.*?)" if depth == 0 else ""
            depth += 1
        elif p == "}":
            depth -= 1
        elif depth == 0:
            out += re.escape(p)
    return re.compile("^" + re.sub(r"(?:\\\s)+|\s+", r"\\s*", out) + "$", re.DOTALL)


def _fits(rendered: str | None, template: str | None) -> bool:
    if rendered is None or template is None:
        return rendered == template
    r = strip_markup(rendered).replace("''", "'")
    t = template.replace("[E]", "{e}")
    return bool(_tmpl_re(t).match(r))


# 数据库有意不照抄游戏文本的条目（分类 game：游戏文本自身与代码或界面不符），见 gamedb/build.py。
GAME_TEXT_ISSUES = {
    (
        "card",
        "TRANSFIGURE",
    ): "游戏中文模板多写了“1”，与 energyIcons() 连用渲染成“11”；英文与代码均为 1",
    (
        "power",
        "CRAB_RAGE",
    ): "游戏静态描述写 5 点力量，代码 PowerVar<StrengthPower>(6m)，层数描述显示 6",
    ("power", "ASLEEP"): "游戏静态描述是 TODO",
}


def _static(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.replace("{singleStarIcon}", "★")
    return re.sub(
        r"\{energyPrefix:energyIcons\((\d)\)\}", lambda m: "[E]" * int(m[1]), s
    )


def db_rows(db: Path = DB, cmp: str = "数据库↔游戏") -> list[dict[str, str]]:
    """数据库与游戏本地化的逐实体比对。"""
    from sim.textfmt import strip_markup as sm

    rows: list[dict[str, str]] = []

    def jl(name: str) -> Any:
        return json.loads((db / f"{name}.json").read_text(encoding="utf-8"))

    def name_check(
        cat: str, eid: str, cur: dict[str, Any], table: str, key: str, note: str = ""
    ) -> None:
        for lang in LANGS:
            g = text(table, key, lang)
            if cur.get(lang) != g:
                rows.append(
                    _row(cmp, cat, eid, "名称", lang, cur.get(lang), g, "codex", note)
                )

    for c in jl("cards"):
        name_check("card", c["id"], c["name"], "cards", f"{c['id']}.title")
        for lang in LANGS:
            g = text("cards", f"{c['id']}.description", lang)
            if c["template"][lang] != g and not (g is None and not c["template"][lang]):
                issue = GAME_TEXT_ISSUES.get(("card", c["id"]))
                kind = (
                    "game"
                    if issue
                    else (
                        "codex" if canon(c["template"][lang]) != canon(g) else "format"
                    )
                )
                rows.append(
                    _row(
                        cmp,
                        "card",
                        c["id"],
                        "描述模板",
                        lang,
                        c["template"][lang],
                        g,
                        kind,
                        issue or "",
                    )
                )
            if g and not _fits(c["desc"][lang]["base"], g):
                rows.append(
                    _row(
                        cmp,
                        "card",
                        c["id"],
                        "渲染描述",
                        lang,
                        c["desc"][lang]["base"],
                        g,
                        "codex",
                        "",
                    )
                )
    for kind, table in (("relic", "relics"), ("potion", "potions")):
        for c in jl(table):
            name_check(kind, c["id"], c["name"], table, f"{c['id']}.title")
            for lang in LANGS:
                g = text(table, f"{c['id']}.description", lang)
                if c["template"][lang] != g:
                    rows.append(
                        _row(
                            cmp,
                            kind,
                            c["id"],
                            "描述模板",
                            lang,
                            c["template"][lang],
                            g,
                            "codex"
                            if canon(c["template"][lang]) != canon(g)
                            else "format",
                            "",
                        )
                    )
                if g and not _fits(c["desc"][lang], g):
                    rows.append(
                        _row(
                            cmp,
                            kind,
                            c["id"],
                            "渲染描述",
                            lang,
                            c["desc"][lang],
                            g,
                            "codex",
                            "",
                        )
                    )
    for p in jl("powers"):
        key = p.get("loc_key") or f"{p['id']}_POWER"
        if p.get("origin"):
            o = p["origin"]
            name_check(
                "power",
                p["id"],
                p["name"],
                o["table"],
                f"{o['id']}.title",
                "游戏显示来源实体名",
            )
        else:
            name_check("power", p["id"], p["name"], "powers", f"{p['id']}_POWER.title")
        for lang in LANGS:
            g = text("powers", f"{key}.description", lang)
            gs = _static(g)
            if g is not None and p["desc"][lang] != sm(gs or "", lang):
                issue = GAME_TEXT_ISSUES.get(("power", p["id"]))
                if issue:
                    kind, note = "game", issue
                elif "{" in (gs or ""):
                    kind, note = (
                        "format",
                        "游戏静态文本含层数变量，数据库沿用 codex 渲染",
                    )
                else:
                    kind, note = "codex", ""
                rows.append(
                    _row(
                        cmp,
                        "power",
                        p["id"],
                        "静态描述",
                        lang,
                        p["desc"][lang],
                        g,
                        kind,
                        note,
                    )
                )
            g = text("powers", f"{key}.smartDescription", lang)
            cur = p["smart_template"][lang]
            if cur != g and canon(cur) != canon(g):
                rows.append(
                    _row(
                        cmp, "power", p["id"], "层数描述模板", lang, cur, g, "codex", ""
                    )
                )
    for m in jl("monsters"):
        key = m.get("loc_id") or (
            "DECIMILLIPEDE_SEGMENT"
            if m["id"].startswith("DECIMILLIPEDE_SEGMENT")
            else m["id"]
        )
        cur = m.get("name_template") or m["name"]
        name_check("monster", m["id"], cur, "monsters", f"{key}.name")
        for mv in m["moves"]:
            for lang in LANGS:
                lk = (
                    mv["loc_key"]
                    if "loc_key" in mv
                    else f"{key}.moves.{mv['id']}.title"
                )
                g = text("monsters", lk, lang) if lk else None
                if (mv["name"][lang] or None) != g:
                    rows.append(
                        _row(
                            cmp,
                            "monster_move",
                            f"{m['id']}.{mv['id']}",
                            "名称",
                            lang,
                            mv["name"][lang],
                            g,
                            "codex",
                            "游戏无此招式标题" if g is None else "",
                        )
                    )
    for e in jl("encounters"):
        key = e.get("loc_id") or e["id"]
        name_check(
            "encounter",
            e["id"],
            {lang: e[lang]["name"] for lang in LANGS},
            "encounters",
            f"{key}.title",
        )
    for e in jl("events"):
        k = e["id"]
        for lang in LANGS:
            ent = e[lang]
            g = text("events", f"{k}.title", lang) or text(
                "ancients", f"{k}.title", lang
            )
            if ent["name"] != g:
                rows.append(
                    _row(cmp, "event", k, "名称", lang, ent["name"], g, "codex", "")
                )
            pages = [("INITIAL", ent.get("options"))] + [
                (pg["id"], pg.get("options")) for pg in ent.get("pages") or []
            ]
            for page, opts in pages:
                for o in opts or []:
                    base = f"{k}.pages.{page}.options.{o['id']}"
                    gt, gd = (
                        text("events", base + ".title", lang),
                        text("events", base + ".description", lang),
                    )
                    if gt is None:
                        gt = text(
                            "events", f"{k}.pages.ALL.options.{o['id']}.title", lang
                        )
                        gd = gd or text(
                            "events",
                            f"{k}.pages.ALL.options.{o['id']}.description",
                            lang,
                        )
                    templated = text(
                        "events",
                        f"{k}.pages.{page}.options.{o['id'].split('_')[0]}.title",
                        lang,
                    )
                    if gt is None and templated and "{" in templated:
                        if not _fits(o.get("title"), templated):
                            rows.append(
                                _row(
                                    cmp,
                                    "event_option",
                                    f"{k}.{page}.{o['id']}",
                                    "选项名",
                                    lang,
                                    o.get("title"),
                                    templated,
                                    "codex",
                                    "",
                                )
                            )
                        continue
                    if gt is None and o.get("title"):
                        dyn = (k, page, o["id"]) == ("DOLL_ROOM", "TAKE", "TAKE") and o[
                            "title"
                        ] != "TAKE"
                        rows.append(
                            _row(
                                cmp,
                                "event_option",
                                f"{k}.{page}.{o['id']}",
                                "选项名",
                                lang,
                                o.get("title"),
                                None,
                                "format" if dyn else "codex",
                                "游戏选项名是所选玩偶的遗物名（动态）"
                                if dyn
                                else "游戏无该选项标题键",
                            )
                        )
                    elif (
                        gt is not None
                        and (o.get("title") or "") != gt
                        and not _fits(o.get("title"), gt)
                    ):
                        rows.append(
                            _row(
                                cmp,
                                "event_option",
                                f"{k}.{page}.{o['id']}",
                                "选项名",
                                lang,
                                o.get("title"),
                                gt,
                                "codex",
                                "",
                            )
                        )
                    if gd and o.get("description") and not _fits(o["description"], gd):
                        rows.append(
                            _row(
                                cmp,
                                "event_option",
                                f"{k}.{page}.{o['id']}",
                                "选项描述",
                                lang,
                                o["description"],
                                gd,
                                "codex",
                                "",
                            )
                        )
    misc = jl("misc")
    for t, (lt, df) in {
        "keywords": ("card_keywords", "description"),
        "intents": ("intents", "description"),
        "enchantments": ("enchantments", "description"),
        "orbs": ("orbs", "smartDescription"),
        "afflictions": ("afflictions", "description"),
        "characters": ("characters", "description"),
        "acts": ("acts", None),
    }.items():
        for e in misc[t]:
            k = e["id"]
            name_check(
                t.rstrip("s"),
                k,
                {lang: (e[lang] or {}).get("name") for lang in LANGS},
                lt,
                f"{k}.title",
            )
            if df:
                for lang in LANGS:
                    g = text(lt, f"{k}.{df}", lang)
                    d = (e[lang] or {}).get("description_raw") or (e[lang] or {}).get(
                        "description"
                    )
                    if (
                        g is not None
                        and d != g
                        and canon(d) != canon(g)
                        and not _fits(d, g)
                    ):
                        rows.append(
                            _row(cmp, t.rstrip("s"), k, "描述", lang, d, g, "codex", "")
                        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-only", action="store_true")
    ap.add_argument(
        "--before", type=Path, help="修复前的数据库目录副本，另行比对并单列"
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = {"数据库↔游戏": db_rows()}
    if args.before:
        groups = {
            "修复前数据库↔游戏": db_rows(args.before, "修复前数据库↔游戏"),
            **groups,
        }
    if not args.db_only:
        groups = {
            "codex↔游戏": codex_rows(),
            "模拟器v0.111.0英文↔游戏": sim_rows(),
            **groups,
        }
    rows = [r for g in groups.values() for r in g]
    with (OUT / ("本地化差异.tsv" if not args.db_only else "数据库差异.tsv")).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w: csv.DictWriter[str] = csv.DictWriter(
            f, list(FIELDS), delimiter="\t", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)
    summary = {
        name: {
            "差异条数": len(g),
            "按分类": dict(Counter(r["分类"] for r in g)),
            "按类别与分类": dict(Counter(f"{r['类别']}/{r['分类']}" for r in g)),
        }
        for name, g in groups.items()
    }
    summary["游戏本地化"] = {"表": len({t for t, _ in load()}), "条": len(load())}
    if not args.db_only:
        (OUT / "本地化比对汇总.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
