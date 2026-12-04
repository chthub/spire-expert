"""Render five actual paired boss traces, selecting representative worlds deterministically."""

from __future__ import annotations

import gzip
import json
from collections import OrderedDict
from os.path import relpath
from pathlib import Path

from combat_common import ROOT
from combat_host import W
from combat_mcts import engine  # frozen runtime path and canonical-name registry
from combat_statistics import ROLES
from sts2_hint.adapter import registry_card_id
from sts2_hint.canonical_maps import MONSTER_TITLE_TO_ID
from sts2env.protocol import ActionKind
from sts2rl.catalog import Catalog


def load_trace(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def main():
    folder = ROOT / "analysis-v1"
    summary = json.loads((folder / "summary.json").read_text())
    entries = {
        r["key"]: r
        for r in [
            json.loads(line)
            for line in (folder / "accepted.jsonl").read_text().splitlines()
        ]
    }
    vocab = Catalog().vocab
    loc = {
        kind: json.loads(
            (W / "out/game/res/localization/zhs" / f"{kind}.json").read_text()
        )
        for kind in ("cards", "monsters", "potions", "relics", "encounters")
    }

    aliases = {"cards": {}, "monsters": {}}
    for category, suffix in (("cards", ".title"), ("monsters", ".name")):
        english = json.loads(
            (W / "out/game/res/localization/eng" / f"{category}.json").read_text()
        )
        for key, title in english.items():
            if not key.endswith(suffix) or key not in loc[category]:
                continue
            if category == "cards":
                try:
                    ident = registry_card_id(
                        "CARD." + key.removesuffix(suffix), "$.trace_name"
                    )
                except ValueError:
                    continue
            else:
                ident = MONSTER_TITLE_TO_ID.get(title)
            if ident:
                aliases[category][ident] = loc[category][key]
    assert engine.src_hash() == "f79571bdc1e03746"

    def clean(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    def named(identifier, kind=None):
        if not identifier:
            return "自身"
        if isinstance(identifier, int):
            identifier = vocab[identifier]
        if "." in identifier:
            prefix, entry = identifier.split(".", 1)
        else:
            prefix, entry = "", identifier
        category = (
            kind
            or {
                "CARD": "cards",
                "MONSTER": "monsters",
                "POTION": "potions",
                "RELIC": "relics",
                "ENCOUNTER": "encounters",
            }.get(prefix)
            or ""
        )
        suffix = ".name" if category == "monsters" else ".title"
        text = loc.get(category, {}).get(
            entry + suffix, aliases.get(category, {}).get(entry, entry)
        )
        if prefix == "CHARACTER":
            text = ROLES.get(entry, entry)
        if category == "monsters":
            # The static localization has an instance-number template, but the
            # visible trace carries no resolved Count; retain the official name.
            text = text.replace(" #C{Count}", "")
        return clean(text)

    def card_obj(obj):
        if obj is None:
            return ""
        text = named(obj[1])
        if obj[0] == 4 and isinstance(obj[3], int) and obj[3] > 0:
            text += "+" * obj[3]
        return text

    def native_action(step):
        compact = step["obs"]
        kind, a, b, *_ = compact["c"][step["action"]]
        if kind == ActionKind.END_TURN:
            return "结束回合"
        if kind == ActionKind.PLAY_CARD:
            return card_obj(a) + ("→" + card_obj(b) if b is not None else "")
        if kind == ActionKind.USE_POTION:
            return (
                "饮用「"
                + card_obj(a)
                + "」"
                + ("→" + card_obj(b) if b is not None else "")
            )
        if kind == ActionKind.SELECT_CARD:
            return "选「" + card_obj(a) + "」"
        if kind == ActionKind.CONFIRM_SELECTION:
            return "确认选择"
        return f"动作 {kind}：{card_obj(a)}"

    def rust_card(card):
        text = named(card["id"], "cards")
        return text + ("+" if card.get("upgraded") else "")

    def rust_action(step):
        action, state = step["action"], step["state"]
        kind = action["action"]
        if kind == "end_turn":
            return "结束回合"
        if kind == "play_card":
            text = rust_card(state["deck"]["hand"][action["hand_idx"]])
            target = action.get("target_index")
            if target is not None:
                text += "→" + named(state["encounter"][target]["kind"], "monsters")
            return text
        if kind == "drink_potion":
            potions = [p for p in state["player"]["potions"] if p is not None]
            return "饮用「" + named(potions[action["potion_slot"]], "potions") + "」"
        if kind == "combat_resolve_choice":
            index = action.get("option")
            choice = step.get("choice") or {}
            if index is None:
                return "确认／跳过选择"
            cards = choice.get("cards") or []
            return (
                "选「"
                + (rust_card(cards[index]) if index < len(cards) else f"选项 {index}")
                + "」"
            )
        if kind == "combat_resolve_choice_take_first":
            return f"选择前 {action['count']} 张"
        return clean(action)

    def hp_and_enemies(step):
        if "obs" in step:
            obs = step["obs"]
            hp = (obs.get("pl") or {}).get("hp", obs["g"][2])
            enemies = "、".join(
                f"{named(e['n'])} {e['hp']}HP/{e['b']}盾"
                for e in obs.get("en", [])
                if e.get("al")
            )
        else:
            state = step["state"]
            hp = state["player"]["hp"]
            enemies = "、".join(
                f"{named(e['kind'], 'monsters')} {e['hp']}HP/{e['block']}盾"
                for e in state["encounter"]
                if not e.get("is_dead") and not e.get("is_escaped")
            )
        return f"{hp}HP；敌：{enemies or '无存活敌人'}"

    def rounds(records):
        steps = [r for r in records if r["type"] == "step"]
        result = next(r for r in reversed(records) if r["type"] == "result")
        grouped = OrderedDict()
        for step in steps:
            key = step["round"]
            grouped.setdefault(key, []).append(step)
        rendered = {}
        keys = list(grouped)
        for i, key in enumerate(keys):
            actions = [
                native_action(s) if "obs" in s else rust_action(s) for s in grouped[key]
            ]
            if i + 1 < len(keys):
                next_state = hp_and_enemies(grouped[keys[i + 1]][0])
            else:
                next_state = f"{result['hp']}HP；" + (
                    "阵亡"
                    if result["dead"]
                    else "获胜"
                    if result["won"]
                    else "超时／逃离"
                )
            rendered[key] = (" → ".join(actions), next_state)
        return rendered, result

    text = [
        "# 五场首领战：实际逐回合并排轨迹",
        "",
        "入场按各自 8 次均值的绝对生命变化差排序；展示该入场最接近平均差的一个配对世界。动作全部来自实际执行日志。表中的 HP 为本回合动作后首次可决策点／最终结算的状态，包含下回合开场效果。",
        "",
    ]
    for number, example in enumerate(summary["boss_examples"], 1):
        row = entries[example["entry"]]
        world = example["world"]
        stem = f"{row['key']}-w{world}.jsonl.gz"
        alpha_path = ROOT / "formal-alpha-v1/traces" / stem
        mcts_path = Path(row["mcts_run"]) / "traces" / stem
        a, ar = rounds(load_trace(alpha_path))
        m, mr = rounds(load_trace(mcts_path))
        title = named(row["encounter"], "encounters")
        text += [
            f"## {number}. {ROLES[row['character']]} · 第{row['act']}幕 · {title}",
            "",
            f"入场 `{row['key']}`，进房前 {row['pre_room_hp']}/{row['pre_room_max_hp']} HP；MCTS 后端 `{row['backend']}`。8 次平均 Δ生命 **{row['delta']['hp_change']:+.2f} HP**。",
            "",
            f"展示世界 {world}，种子 `{row['world_seeds'][world]}`；Alpha 生命变化 {ar['hp_change']:+}、MCTS {mr['hp_change']:+} HP，主动用药 {ar['active_potions']}/{mr['active_potions']} 瓶。",
            "",
            f"[Alpha 原始轨迹]({relpath(alpha_path, folder)}) · [MCTS 原始轨迹]({relpath(mcts_path, folder)})",
            "",
            "| 回合 | Alpha 实际动作 | Alpha 下次决策／结算 | MCTS 实际动作 | MCTS 下次决策／结算 |",
            "|---:|---|---|---|---|---|",
        ]
        for turn in sorted(set(a) | set(m)):
            aa, ah = a.get(turn, ("已结算", "—"))
            ma, mh = m.get(turn, ("已结算", "—"))
            text.append(f"| {turn if turn else '开场'} | {aa} | {ah} | {ma} | {mh} |")
        text.append("")
    temporary = folder / "boss-comparisons.md.tmp"
    temporary.write_text("\n".join(text))
    temporary.replace(folder / "boss-comparisons.md")
    print(folder / "boss-comparisons.md", flush=True)


if __name__ == "__main__":
    main()
