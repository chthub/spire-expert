"""原生宿主公开状态适配；页面复用 ObservationBuilder 与 compact_view。

输入只含当前界面、主牌组、公开地图和已发生的战斗记录。动作引用与
原生候选下标另存，概率／价值不进入公开快照。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from release_config import path
from sim.compact_battle import BattleSummary
from sim.compact_route_variants import (
    candidate_graph,
    candidate_variant_rows,
    complete_candidates,
    move_targets,
)
from sim.compact_view import (
    ACT_CANDIDATES,
    REACHABLE_CANDIDATES,
    compact_snapshot,
    format_compact_text,
)
from sim.deck_choices import TARGET_PURPOSES, visible_key
from sim.display_context import _CHARACTERS
from sim.env import SpireEnv
from sim.mapfmt import PublicMap, PublicNode, room_label
from sim.native_action_plan import shop_removal_plans
from sim.native_targets import normalize_targets
from sim.observation import ObservationBuilder
from sim.textfmt import render_smart, strip_markup

PHASES = {
    "EVENT": "事件",
    "MAP": "地图选路",
    "CARD_REWARD": "奖励",
    "REWARDS": "奖励",
    "BUNDLE": "奖励",
    "SHOP": "商店",
    "REST_SITE": "篝火",
    "TREASURE": "宝箱",
    "CARD_SELECT": "选牌",
    "MINIGAME": "小游戏",
}
ROOMS = {
    "Monster": "战",
    "Elite": "精",
    "Boss": "首领",
    "Event": "事",
    "Merchant": "店",
    "RestSite": "火",
    "Treasure": "宝",
    "Unknown": "?",
    "Ancient": "先古",
}


class NativePageError(ValueError):
    """按字段／页面原因记录，不用默认数值制造完整页面。"""


@dataclass
class NativePage:
    snapshot: dict[str, Any]
    compact: dict[str, Any]
    text: str
    actions: tuple[dict[str, Any], ...]
    labels: tuple[str, ...]
    native_indices: tuple[int, ...]
    category: str
    notes: tuple[str, ...]
    native_groups: tuple[tuple[int, ...], ...] = ()
    target_deck_indices: tuple[tuple[int, ...], ...] = ()


class NativeStrategicAdapter:
    def __init__(self, localization_dir: Path | None = None, *, vocabulary: tuple[str, ...] = ()):
        if localization_dir is None:
            localization_dir = path("CONTENT_LOCALIZATION", "gamedb/public/v0.111.0/localization/zhs")
        self.vocabulary = vocabulary
        self.builder = ObservationBuilder()
        self.text = self.builder.text
        self.loc = {
            p.stem: json.loads(p.read_text()) for p in localization_dir.glob("*.json")
        }
        terms = json.loads(
            (
                path("CONTENT_DB", "gamedb/public/v0.111.0") / "terms.json"
            ).read_text()
        )
        self.terms = {
            (r["category"], r["id"]): r["zhs"] for r in terms["terms"] if r.get("zhs")
        }
        self.by_english = {
            r["eng"]: r for r in terms["terms"] if r.get("eng") and r.get("zhs")
        }
        self.english_pattern = re.compile(
            "|".join(
                re.escape(key) for key in sorted(self.by_english, key=len, reverse=True)
            )
        )

    def name(self, kind: str, identifier: str) -> str:
        key = identifier.rsplit(".", 1)[-1]
        result = self.text.name(kind, key)
        if result == key or result == identifier:
            raise NativePageError(f"名称对不上:{kind}:{key}")
        return result

    def official_text(self, text: str) -> str:
        # 事件StringVar已按宿主英文格式化；只翻译这些实值句子，保留原数值。
        text = strip_markup(text, "zhs")
        text = re.sub(
            r"At the start of the next (?:(\d+) )?combats?, Upgrade your starting hand\.",
            lambda m: f"在接下来的{m[1] or '1'}场战斗开始时，升级你的初始手牌。",
            text,
        )
        text = re.sub(
            r"At the start of the next (?:(\d+) )?combats?, gain (\d+) Strength\.",
            lambda m: f"在接下来的{m[1] or '1'}场战斗开始时，获得{m[2]}点力量。",
            text,
        )
        text = re.sub(
            r"At the start of the next (?:(\d+) )?combats?, shuffle (\d+) (?:Dazed|晕眩) into your (?:draw pile|Draw Pile|抽牌堆)\.",
            lambda m: (
                f"在接下来的{m[1] or '1'}场战斗开始时，将{m[2]}张晕眩洗入你的抽牌堆。"
            ),
            text,
        )
        text = re.sub(r"\bWax ", "蜡制", text)
        text = text.replace("Boss", "首领")
        return strip_markup(
            self.english_pattern.sub(
                lambda match: self.by_english[match[0]]["zhs"], text
            ),
            "zhs",
        )

    def translated_tree(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.official_text(value)
        if isinstance(value, list):
            return [self.translated_tree(item) for item in value]
        if isinstance(value, dict):
            return {key: self.translated_tree(item) for key, item in value.items()}
        return value

    def localize(
        self,
        key: str,
        variables: dict[str, Any] | None = None,
        table_name: str | None = None,
    ) -> str | None:
        tables = [self.loc[table_name]] if table_name in self.loc else self.loc.values()
        for table in tables:
            template = table.get(key)
            if not isinstance(template, str):
                continue
            values = {}
            for name, value in (variables or {}).items():
                if isinstance(value, dict) and not value.get("kind"):
                    string_value = value.get("StringValue")
                    object_value = next(
                        (
                            value[k]
                            for k in ("Card", "Relic", "Potion", "Enchantment", "Model")
                            if isinstance(value.get(k), dict)
                        ),
                        None,
                    )
                    value = (
                        object_value or string_value
                        if string_value is not None or object_value
                        else value.get("BaseValue")
                    )
                if isinstance(value, dict) and value.get("kind") and value.get("id"):
                    category = {
                        "CARD": "cards",
                        "RELIC": "relics",
                        "POTION": "potions",
                        "ENCHANTMENT": "enchantments",
                    }.get(str(value["kind"]))
                    value = (
                        self.name(category, value["id"]) if category else value["id"]
                    )
                if isinstance(value, str):
                    value = self.official_text(value)
                values[name] = value
                values[name + ".StringValue"] = value
            missing: list[str] = []
            rendered = render_smart(template, values, missing)
            if missing:
                raise NativePageError("缺少事件显示变量:" + ",".join(sorted(missing)))
            return self.official_text(rendered)
        return None

    def raw_card(
        self, item: dict[str, Any], detail: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        identifier = item.get("id", "").rsplit(".", 1)[-1]
        self.name("cards", identifier)
        result: dict[str, Any] = {
            "id": identifier,
            "upgraded": bool(item.get("up", item.get("CurrentUpgradeLevel", 0))),
        }
        detail = detail or item
        cost = detail.get("cost", item.get("cost"))
        # 原生不可打出费用为-1；X费以静态牌面标记区分，映射为展示层的-2。
        if cost is not None:
            data = self.text._db["cards"].get(
                identifier.lower(), self.text._db["cards"].get(identifier, {})
            )
            result["base_cost"] = -2 if cost == -1 and not data.get("x_cost") else cost
        en = detail.get("enchantment") or item.get("ench")
        if en:
            result["enchantment"] = en.get("id") if isinstance(en, dict) else en
            amount = en.get("Amount") if isinstance(en, dict) else None
            if amount is not None:
                result["enchantment_amount"] = amount
        replay_count = item.get("replay", detail.get("BaseReplayCount", 0))
        if replay_count:
            result["base_replay_count"] = replay_count
        static = self.text._db["cards"].get(identifier, {})
        static_vars = (
            (static.get("vars_upgraded") if result["upgraded"] else static.get("vars"))
            or static.get("vars")
            or {}
        )
        for variable, key in (("Damage", "base_damage"), ("Block", "base_block")):
            value = detail.get("variables", {}).get(variable, {}).get("base_value")
            if value is not None and value != static_vars.get(variable):
                result[key] = value
        return result

    def card_face(self, item, detail=None):
        return self.builder._translate(self.builder._card(self.raw_card(item, detail)))

    def graph(self, row, visited) -> PublicMap:
        current_raw = row["state"]["run"].get("coord")
        current = (current_raw[1], current_raw[0]) if current_raw is not None else None
        raw = row["map"]
        available = {(c, r) for r, c, _, _ in raw["nodes"]}
        nodes = {}
        for r, c, kind, children in raw["nodes"]:
            kind = {"Merchant": "Shop"}.get(kind, kind)
            if kind not in ROOMS and kind not in {"Shop", "Boss", "Ancient"}:
                raise NativePageError(f"地图房型不存在:{kind}")
            position = (c, r)
            edges = tuple((col, r + 1) for col in children if (col, r + 1) in available)
            nodes[position] = PublicNode(
                position=position,
                kind=kind,
                children=edges,
                visited=position in visited,
                current=position == current,
            )
        if current is None:
            starts = [p for p, n in nodes.items() if n.kind == "Ancient"]
            if len(starts) == 1:
                current = starts[0]
        relics = row.get("public_details", {}).get("relics", [])
        boots = next((r for r in relics if r and r["id"] == "WINGED_BOOTS"), None)
        charges = 0
        if boots:
            if not isinstance(boots.get("DisplayAmount"), int):
                raise NativePageError("缺少字段:羽翼之靴剩余次数")
            charges = boots["DisplayAmount"]
        bosses = [p for p, n in nodes.items() if n.kind == "Boss"]
        boss_names = (
            {min(bosses, key=lambda p: p[1]): self.name("encounters", raw["boss"])}
            if bosses
            else {}
        )
        if len(bosses) == 2 and raw.get("second_boss"):
            boss_names[max(bosses, key=lambda p: p[1])] = self.name(
                "encounters", raw["second_boss"]
            )
        act_name = (
            self.name("acts", raw["name"])
            if "acts" in self.text._db
            else self.terms.get(("act", raw["name"]))
        )
        if not act_name:
            raise NativePageError("名称对不上:地图:" + raw["name"])
        return PublicMap(nodes, current, act_name, boss_names, charges)

    def event_option(
        self, choice, detail: dict[str, Any], global_vars=None, canonical_relic=False
    ):
        key = choice[1]
        if canonical_relic:
            term = self.by_english.get(detail.get("text"))
            if term and term["category"] == "relic":
                return (
                    term["zhs"]
                    + "；"
                    + self.text.entity_data("relics", term["id"])["description"]
                )
        detail = {
            **detail,
            "title_vars": {**(global_vars or {}), **(detail.get("title_vars") or {})},
            "description_vars": {
                **(global_vars or {}),
                **(detail.get("description_vars") or {}),
            },
        }
        title = self.localize(
            detail.get("title_key") or key + ".title",
            detail.get("title_vars"),
            detail.get("title_table"),
        )
        description = self.localize(
            detail.get("description_key") or key + ".description",
            detail.get("description_vars"),
            detail.get("description_table"),
        )
        if title is None and detail.get("text") in self.by_english:
            term = self.by_english[detail["text"]]
            title = term["zhs"]
            category = {"relic": "relics", "card": "cards", "potion": "potions"}.get(
                term["category"]
            )
            if category and description is None:
                description = self.text.entity_data(category, term["id"]).get(
                    "description"
                )
        if title is None:
            # 有些选项只有 description 本地化键。
            title = self.localize(key, detail.get("description_vars"))
        if title is None:
            raise NativePageError("缺少事件选项中文:" + key)
        return title + (
            "：" + description if description and description != title else ""
        )

    def render(
        self,
        row: dict[str, Any],
        *,
        visited=(),
        history=(),
        battle: BattleSummary | None = None,
    ) -> NativePage:
        if row.get("in_combat"):
            raise NativePageError("局内页面不属于战略页")
        if row["decision"] not in PHASES:
            raise NativePageError("页面不存在:" + row["decision"])
        run = row["state"]["run"]
        details = row.get("public_details") or {}
        if "rare_card_offset" not in details:
            raise NativePageError("缺少字段:rare_card_offset")
        deck_detail = details.get("deck", [])
        deck = [
            self.raw_card(c, deck_detail[i] if i < len(deck_detail) else None)
            for i, c in enumerate(run["deck"])
        ]
        graph = self.graph(row, set(visited))
        potions = [
            {"槽位": i, "名称": self.name("potions", p)}
            for i, p in enumerate(run["potions"])
            if p
        ]
        relics = []
        for i, identifier in enumerate(run["relics"]):
            r: dict[str, Any] = {"名称": self.name("relics", identifier)}
            d = (
                details.get("relics", [])[i]
                if i < len(details.get("relics", []))
                else {}
            )
            if (
                d
                and d.get("ShowCounter") is True
                and isinstance(d.get("DisplayAmount"), int)
            ):
                r["可见计数"] = d["DisplayAmount"]
            for source, target in (("IsWax", "蜡制"), ("IsMelted", "已熔化")):
                if d and source in d:
                    r[target] = d[source]
            relics.append(r)
        current = graph.current
        location = (
            room_label(graph.nodes[current].kind, current)
            if current in graph.nodes
            else "当前位置未知"
        )
        phase = PHASES[row["decision"]]
        full: dict[str, Any] = {
            "游戏版本": "v0.111.0",
            "角色": _CHARACTERS[row["character"].lower()][0],
            "进阶": row["ascension"],
            "层数": run["floor"] - 1,
            "当前阶段": phase,
            "地图": {
                "幕数": row["map"]["act"] + 1,
                "地图名称": graph.name,
                "本幕最终Boss": [
                    {"名称": name, "位置": room_label("Boss", p)}
                    for p, name in graph.boss_names.items()
                ],
            },
            "玩家": {
                "生命": run["hp"],
                "最大生命": run["max_hp"],
                "金币": run["gold"],
                "药水容量": run["potion_slots"],
                "药水": potions,
            },
            "遗物": relics,
            "牌组": self.builder._translate(self.builder._deck(deck)),
            "当前房间": {"位置": location, "类型": phase},
            "当前决策": {"选项": []},
        }
        decision = full["当前决策"]
        if row["decision"] == "EVENT" and details.get("context"):
            decision["页面说明"] = [self.name("events", details["context"])]
        actions, labels, indices, notes = [], [], [], []
        shop = row.get("observation", {}).get("extra", {}).get("shop", {})
        shop_items = shop.get("items", [])
        shop_slots = {}
        type_counts = {}
        for item in shop_items:
            typ = item["k"]
            slot = type_counts.get(typ, 0)
            type_counts[typ] = slot + 1
            if item.get("id"):
                shop_slots[(typ, item["id"].rsplit(".", 1)[-1])] = slot
        choice_details = details.get("choices", [])
        category = row["decision"]
        if category == "EVENT" and details.get("context") == "NEOW":
            category = "ANCIENT"
        select_info = details.get("select_info") or {}
        target_context = " ".join(
            str(select_info.get(k) or "") for k in ("method", "prompt_key")
        ).lower()
        target_context += " " + str(details.get("context") or "").lower()
        if row["decision"] == "CARD_SELECT":
            purpose_kind = next(
                (
                    kind
                    for word, kind, cat in (
                        ("upgrade", "upgrade_deck_card", "UPGRADE"),
                        ("remove", "remove_deck_card", "REMOVE"),
                        ("transform", "transform_deck_card", "TRANSFORM"),
                        ("enchant", "enchant_deck_card", "ENCHANT"),
                    )
                    if word in target_context
                ),
                None,
            )
            if purpose_kind:
                category = {
                    "upgrade_deck_card": "UPGRADE",
                    "remove_deck_card": "REMOVE",
                    "transform_deck_card": "TRANSFORM",
                    "enchant_deck_card": "ENCHANT",
                }[purpose_kind]
                decision["用途"] = TARGET_PURPOSES[purpose_kind][0]
            decision["页面说明"] = [str(details.get("context") or "")]
        if row["decision"] == "MINIGAME":
            decision["用途"] = "水晶球"
            board_notes = [self.official_text(str(details.get("context") or ""))]
            categories = (
                "遗物",
                "普通药水",
                "稀有药水",
                "普通卡牌",
                "罕见卡牌",
                "稀有卡牌",
                "诅咒",
                "小堆金币",
                "大堆金币",
            )
            unseen = {}
            for ti, tf in zip(
                row["observation"]["tok_ints"],
                row["observation"]["tok_feats"],
                strict=True,
            ):
                if ti[0] != 11:
                    continue
                kind = (
                    next((categories[i] for i in range(9) if tf[3 + i]), "空格")
                    if tf[2]
                    else "空格"
                )
                if tf[19]:
                    descriptor = f"{kind}（{int(tf[16])}×{int(tf[17])}）"
                    unseen[descriptor] = unseen.get(descriptor, 0) + 1
                else:
                    descriptor = f"已揭开({int(tf[0])},{int(tf[1])})：{kind}"
                    if tf[2]:
                        descriptor += (
                            f"，在物品内({int(tf[12])},{int(tf[13])})，物品{int(tf[16])}×{int(tf[17])}，"
                            + ("已全部揭开" if tf[14] else "尚未全部揭开")
                        )
                    board_notes.append(descriptor)
            if unseen:
                board_notes.append(
                    "尚未露面的固定物品："
                    + "、".join(f"{item}×{n}" for item, n in unseen.items())
                )
            decision["页面说明"] = board_notes
        for n, native in enumerate(row["state"]["choices"]):
            kind = native[0]
            d = choice_details[n] if n < len(choice_details) else {}
            action: dict[str, Any]
            face = None
            if kind == "map":
                pos = (native[2], native[1])
                if pos not in graph.nodes:
                    raise NativePageError("合法地图目标缺节点")
                action = {"action": "move", "col": pos[0]}
                label = "前往 " + room_label(graph.nodes[pos].kind, pos)
            elif kind == "event":
                action = {"action": "event_choice", "idx": n}
                label = self.event_option(
                    native,
                    d,
                    details.get("event_vars"),
                    details.get("context") == "NEOW",
                )
            elif kind == "card_reward":
                action = {
                    "action": "pick_card_reward",
                    "idx": sum(a["action"] == "pick_card_reward" for a in actions),
                }
                face = self.card_face({"id": native[1], "up": native[2]}, d.get("a"))
                label = face["名称"] + ("+" if face.get("已升级") else "")
            elif kind == "card_alt":
                key = native[1] or ""
                if "SKIP" in key.upper():
                    action = {"action": "pick_card_reward", "idx": None}
                    label = "跳过本次卡牌奖励"
                elif key == "ALT:REROLL":
                    action = {"action": "reroll_card_reward"}
                    label = "重抽卡牌奖励"
                elif key == "ALT:SACRIFICE":
                    action = {"action": "sacrifice_card_reward"}
                    label = "献祭本次卡牌奖励给佩尔（佩尔之翼）"
                else:
                    raise NativePageError("动作语法缺少卡牌奖励替代项:" + key)
            elif kind == "rest":
                option = str(native[1]).upper().rsplit(".", 1)[-1]
                from sim.strategic import _localization
                from sim.strategic_tool_view import smith_description
                option={'REST':'HEAL','FORGE':'SMITH'}.get(option,option)
                translated=_localization('zhs','rest_site_ui').get('OPTION_'+option,{})
                if not translated.get('name'):
                    raise NativePageError("篝火选项未对应:" + option)
                action = {"action": "rest_option", "idx": n}
                label = translated['name']
                if option=='SMITH' and row.get('tool_mode'):
                    count=(details['choices'][n].get('a') or {}).get('SmithCount',1)
                    targets=sum(bool(card.get('IsUpgradable')) for card in details['deck'])
                    label+='；'+smith_description(count,targets)
                if option in {"HEAL", "REST"}:
                    ref = row["observation"]["cand_ints"][n][1]
                    if ref >= 0:
                        features = row["observation"]["tok_feats"][ref]
                        healing = round(features[2] * run["max_hp"])
                        label += f"；休息后生命增加{healing}点。"
            elif kind == "buy":
                typ = native[1]
                if typ == "REMOVAL":
                    # 原生先买服务、再选目标；不伪造它尚未选定的根牌组编号。
                    action = {"action": "shop_remove_card", "deck_idx": None}
                    label = "移除一张牌"
                    decision["移除牌价格"] = native[3]
                    notes.append(
                        "购买移除服务与选择目标分两步；目标在后续原生选牌页绑定"
                    )
                else:
                    field = {"CARD": "卡牌", "RELIC": "遗物", "POTION": "药水"}[typ]
                    rows = decision.setdefault(field, [])
                    action = {
                        "action": {
                            "CARD": "shop_buy_card",
                            "RELIC": "shop_buy_relic",
                            "POTION": "shop_buy_potion",
                        }[typ],
                        "idx": shop_slots.get(
                            (typ, native[2].removesuffix("+")), len(rows)
                        ),
                    }
                    identifier = native[2].removesuffix("+")
                    face = (
                        self.card_face(
                            {"id": identifier, "up": int(native[2].endswith("+"))},
                            d.get("a"),
                        )
                        if typ == "CARD"
                        else {
                            "名称": self.name(
                                {"RELIC": "relics", "POTION": "potions"}[typ],
                                identifier,
                            )
                        }
                    )
                    rows.append({**face, "价格": native[3], "动作": n + 1})
                    label = "购买：" + face["名称"] + f", ${native[3]}"
                    face = None
            elif kind in {"potion", "discard_potion"}:
                slot = d.get("potion_slot")
                if not isinstance(slot, int) or slot < 0:
                    positions = [
                        i for i, p in enumerate(run["potions"]) if p == native[1]
                    ]
                    if len(positions) != 1:
                        raise NativePageError("药水同名候选缺少槽位引用")
                    slot = positions[0]
                action = {
                    "action": "use_potion" if kind == "potion" else "discard_potion",
                    "potion_slot": slot,
                }
                label = ("用" if kind == "potion" else "弃") + self.name(
                    "potions", native[1]
                )
                category = (
                    "OUTSIDE_POTION"
                    if kind == "potion" and n == row["action"]
                    else "DISCARD_POTION"
                    if n == row["action"]
                    else category
                )
            elif kind == "relic":
                action = {"action": "pick_relic_reward", "idx": n}
                label = "领取遗物【" + self.name("relics", native[1]) + "】"
                face = {"名称": self.name("relics", native[1])}
            elif kind == "skip_relic":
                action, label = {"action": "skip_relic"}, "跳过遗物"
            elif kind == "select":
                master = d.get("deck_index")
                if (not isinstance(master, int) or master < 0) and any(
                    method in target_context
                    for method in ("chooseacardscreen", "simplegridforrewards")
                ):
                    action = {"action": "grant_deck_card", "idx": n}
                    face = self.card_face(
                        {"id": native[1], "up": native[2]}, d.get("a")
                    )
                    decision["选项"].append({**face, "动作": n + 1})
                    decision["用途"] = "选择获得的卡牌"
                    decision["页面说明"] = [str(details.get("context") or "")]
                    actions.append(action)
                    labels.append("获得：" + face["名称"])
                    indices.append(n)
                    category = "GENERATED_CARD_CHOICE"
                    continue
                if not isinstance(master, int) or master < 0:
                    raise NativePageError("选牌屏缺少根牌组实例引用:" + target_context)
                if "smith" in target_context or "upgrade" in target_context:
                    action, verb, category = (
                        {
                            "action": "smith_card"
                            if run.get("room") == "RestSite"
                            else "upgrade_deck_card",
                            "idx": master,
                        },
                        "锻造" if run.get("room") == "RestSite" else "升级",
                        "UPGRADE",
                    )
                elif "remove" in target_context or "purge" in target_context:
                    action, verb, category = (
                        {"action": "remove_deck_card", "idx": master},
                        "移除",
                        "REMOVE",
                    )
                elif "transform" in target_context:
                    action, verb, category = (
                        {"action": "transform_deck_card", "idx": master},
                        "变化",
                        "TRANSFORM",
                    )
                elif 'dollys_mirror.selectionscreenprompt' in target_context:
                    action, verb, category = (
                        {'action': 'copy_deck_card', 'idx': master},
                        '复制',
                        'COPY',
                    )
                elif "enchant" in target_context:
                    action, verb, category = (
                        {"action": "enchant_deck_card", "idx": master},
                        "附魔",
                        "ENCHANT",
                    )
                else:
                    raise NativePageError("选牌屏用途未对应:" + target_context)
                decision["用途"] = TARGET_PURPOSES[action["action"]][0]
                decision["页面说明"] = [str(details.get("context") or "")]
                decision.setdefault("目标牌组", []).append(
                    {
                        "名称": self.name("cards", native[1]),
                        "牌组编号": master,
                        "动作": n + 1,
                    }
                )
                label = (
                    verb
                    + "："
                    + self.name("cards", native[1])
                    + ("+" if native[2] else "")
                )
                if category == "UPGRADE":
                    before = self.builder._card(deck[master])
                    upgraded_card = (
                        self.raw_card({"id": native[1], "up": True}, d.get("b"))
                        if d.get("b")
                        else {**deck[master], "upgraded": True}
                    )
                    after = self.builder._card(upgraded_card)
                    decision["目标牌组"][-1]["升级后牌面"] = upgraded_card
                    changes = {k: v for k, v in after.items() if before.get(k) != v}
                    if removed := [k for k in before if k not in after]:
                        changes["removed_fields"] = [
                            next(iter(self.builder._translate({k: None})))
                            for k in removed
                        ]
                    decision["目标牌组"][-1]["升级变化"] = self.builder._translate(
                        changes
                    )
            elif kind == "leave" and row["decision"] == "CARD_SELECT":
                action = {"action": "cancel_deck_selection"}
                label = "取消选牌，返回上一页"
            elif kind == "leave":
                action = {
                    "action": {
                        "SHOP": "leave_shop",
                        "REWARDS": "leave_rewards",
                        "REST_SITE": "leave_rest_site",
                        "TREASURE": "skip_relic",
                    }.get(row["decision"], "leave_event")
                }
                label = {"SHOP": "离开商店", "REST_SITE": "离开篝火"}.get(
                    row["decision"], "离开"
                )
            elif kind == "reward":
                action = {"action": "claim_reward", "slot": d.get("reward_slot", n) if d.get("reward_slot", -1) >= 0 else n}
                if native[1] == "GOLD":
                    label = f"领取金币：{native[2]}"
                elif native[1] in {"POTION", "RELIC"}:
                    label = "领取：" + self.name(
                        {"POTION": "potions", "RELIC": "relics"}[native[1]], native[2]
                    )
                elif native[1] == "CARDS":
                    label = "查看选牌：" + "、".join(
                        self.name("cards", key.removesuffix("+"))
                        + ("+" if key.endswith("+") else "")
                        for key in native[2]
                    )
                elif native[1] == "SpecialCardReward":
                    label = "查看特殊卡牌奖励"
                elif native[1] == "CardRemovalReward":
                    label = "移除卡牌奖励"
                else:
                    raise NativePageError("奖励类型未对应:" + str(native[1]))
                notes.append("原生逐项进入领奖子页；金币或无代价遗物的自动领取另列")
            elif kind == "bundle":
                action = {"action": "pick_card_reward", "idx": native[1]}
                label = "领取牌包" + str(native[1] + 1)
                cards = []
                if details.get("bundles"):
                    cards = [self.card_face({"id":card["id"],"up":card.get("CurrentUpgradeLevel",0)},card) for card in details["bundles"][native[1]]]
                else:
                    if not self.vocabulary:
                        raise NativePageError("牌包页缺少公开观测词表")
                    for ti, tf in zip(row["observation"]["tok_ints"], row["observation"]["tok_feats"], strict=True):
                        if ti[0] != 4 or ti[2] != 10 + native[1]:
                            continue
                        identifier = self.vocabulary[ti[1]].rsplit(".", 1)[-1]
                        cost = -1 if tf[1] == 1 else int(tf[0])
                        cards.append(self.card_face({"id": identifier, "up": int(tf[3])}, {"cost": cost}))
                if not cards:
                    raise NativePageError("牌包公开观测中没有卡牌")
                decision.setdefault("牌包", []).append({"动作": n + 1, "卡牌": cards})
            elif kind == "confirm":
                action, label = {"action": "confirm_deck_selection"}, "确认已选牌"
            elif kind == "cancel":
                action = {"action": "cancel_deck_selection"}
                label = "取消选牌，返回上一页"
            elif kind == "cell":
                action = {
                    "action": "choose_minigame_cell",
                    "x":native[1],
                    "y":native[2],
                    "big":bool(native[3]) if len(native)>3 else False,
                }
                label = f"占卜格子({native[1]},{native[2]})" + (
                    "（范围占卜）" if len(native) > 3 and native[3] else ""
                )
            else:
                raise NativePageError("动作语法未覆盖:" + str(kind))
            if face is not None:
                decision["选项"].append({**face, "动作": n + 1})
            actions.append(action)
            labels.append(label)
            indices.append(n)
        if row["decision"] == "SHOP" and shop_items:
            stock_groups = {"CARD": "卡牌", "RELIC": "遗物", "POTION": "药水"}
            stock_faces = {field: [] for field in stock_groups.values()}
            for item in shop_items:
                typ = item["k"]
                if typ not in stock_groups:
                    if typ == "REMOVAL":
                        decision["移除牌价格"] = item["cost"]
                    continue
                field = stock_groups[typ]
                identifier = (item.get("id") or "").rsplit(".", 1)[-1]
                if not item.get("stock"):
                    stock_faces[field].append({"已售罄": True})
                    continue
                matched = next(
                    (
                        i
                        for i, choice in enumerate(row["state"]["choices"])
                        if choice[0] == "buy"
                        and choice[1] == typ
                        and choice[2].removesuffix("+") == identifier
                    ),
                    None,
                )
                if typ == "CARD":
                    upgraded = matched is not None and row["state"]["choices"][matched][
                        2
                    ].endswith("+")
                    face = self.card_face({"id": identifier, "up": upgraded})
                else:
                    face = cast(
                        dict[str, Any],
                        {
                            "名称": self.name(
                                {"RELIC": "relics", "POTION": "potions"}[typ],
                                identifier,
                            )
                        },
                    )
                face["价格"] = item["cost"]
                if matched is not None:
                    face["动作"] = matched + 1
                stock_faces[field].append(face)
            decision.update(stock_faces)
        if "probabilities" in row and len(actions) != len(row["probabilities"]):
            raise NativePageError("候选概率数量不一致")
        if row["decision"] == "SHOP" and any(
            card.get("IsRemovable") is not None for card in details.get("deck", [])
        ):
            plans = shop_removal_plans(row)
            if plans:
                expanded, expanded_labels, expanded_indices, positions, targets = (
                    [],
                    [],
                    [],
                    {},
                    [],
                )
                for i, (action, label) in enumerate(zip(actions, labels, strict=True)):
                    positions[i + 1] = len(expanded) + 1
                    if action["action"] == "shop_remove_card":
                        for plan in plans:
                            number = len(expanded) + 1
                            root = plan.target_deck_idx
                            expanded.append(plan.action)
                            expanded_labels.append(
                                "付费移除："
                                + self.name("cards", run["deck"][root]["id"])
                            )
                            expanded_indices.append(plan.native_index)
                            targets.append(
                                {
                                    "牌组编号": root,
                                    "名称": self.name("cards", run["deck"][root]["id"]),
                                    "动作": number,
                                    "用途": TARGET_PURPOSES["shop_remove_card"][0],
                                }
                            )
                    else:
                        expanded.append(action)
                        expanded_labels.append(label)
                        expanded_indices.append(indices[i])

                def remap(value: Any) -> Any:
                    if isinstance(value, dict):
                        return {
                            key: positions[item]
                            if key == "动作" and isinstance(item, int)
                            else remap(item)
                            for key, item in value.items()
                        }
                    if isinstance(value, list):
                        return [remap(item) for item in value]
                    return value

                decision = remap(decision)
                decision["目标牌组"] = targets
                full["当前决策"] = decision
                actions, labels, indices = expanded, expanded_labels, expanded_indices
        actions, labels, indices, native_groups = normalize_targets(
            full, deck, actions, labels, indices
        )
        decision = full["当前决策"]
        if row["decision"] == "CARD_SELECT" and category in {
            "UPGRADE",
            "REMOVE",
            "TRANSFORM",
            "ENCHANT",
        }:
            verb = {
                "UPGRADE": "升级",
                "REMOVE": "移除",
                "TRANSFORM": "变化",
                "ENCHANT": "附魔",
            }[category]
            selected_count = re.search(r"已选\s*(\d+)", details.get("context") or "")
            remaining = select_info.get("max", 1) - (
                int(selected_count[1]) if selected_count else 0
            )
            decision["用途"] = verb + "目标"
            if category == "ENCHANT":
                enchantment = select_info.get("enchantment") or {}
                enchantment_id = enchantment.get("id")
                enchantment_name = (
                    self.name("enchantments", enchantment_id)
                    if enchantment_id
                    else "附魔"
                )
                note = f"{enchantment_name}；剩余{remaining}张；" + (
                    "可提前结束" if select_info.get("min") == 0 else "必须选择"
                )
            else:
                note = f"还需{verb}{remaining}张"
            decision["页面说明"] = [note]
        smith_projection = None
        if (
            row["decision"] == "REST_SITE"
            and any(
                a["action"] == "rest_option"
                and str(row["state"]["choices"][a["idx"]][1]).upper() == "SMITH"
                for a in actions
            )
            and all("upgrade_preview" in card for card in details["deck"])
        ):
            groups, previews = {}, {}
            eligible = [
                i for i, card in enumerate(details["deck"]) if card.get("IsUpgradable")
            ]
            for local, master in enumerate(eligible):
                key = visible_key(self.builder._card(deck[master]))
                preview = details["deck"][master]["upgrade_preview"]
                if preview is None:
                    raise NativePageError("合法锻造目标缺少原生升级预览")
                previews[master] = self.raw_card(
                    {**run["deck"][master], "up": 1}, preview
                )
                if key not in groups:
                    groups[key] = ([master], {"action": "smith_card", "idx": local})
                else:
                    groups[key][0].append(master)
            smith_projection = {"targets": list(groups.values()), "previews": previews}
        from sim.native_reward_menu import native_reward_rows
        reward_items = native_reward_rows(details,self.raw_card)
        facade = SimpleNamespace(
            strategic_tool_mode=row.get("tool_mode", False),
            rm=SimpleNamespace(
                card_rarity_offset=details["rare_card_offset"],
                potion_reward_odds=details.get("potion_reward_odds"),
                pending_reward_potions=details.get("pending_potions", []),
                max_potion_slots=lambda: run["potion_slots"],
                rest_site_options=lambda: [
                    (str(choice[1]).upper(), True)
                    for choice in row["state"]["choices"]
                    if choice[0] == "rest"
                ],
            ),
            ascension=row["ascension"],
            phase=row["decision"].lower(),
            compact_finished_battle=lambda: battle,
            prior_rooms=lambda: list(history),
        )
        compact, final_labels, final_actions = compact_snapshot(
            full,
            cast(SpireEnv, cast(object, facade)),
            self.builder,
            actions=actions,
            labels=labels,
            route_plan=None,
            raw_deck=deck,
            reward_items=reward_items if row.get("tool_mode") and row["decision"] in {"REWARDS","CARD_REWARD"} else None,
            merge_smith=smith_projection is not None,
            smith_projection=smith_projection,
        )
        target_roots = []
        new_indices, new_groups = [], []
        consumed_indices = set()
        for number, action in enumerate(final_actions, 1):
            original = action["rest"] if action["action"] == "compact_smith" else action
            old_index = next(
                i
                for i, old in enumerate(actions)
                if old == original
                and (action["action"] == "compact_smith" or i not in consumed_indices)
            )
            if action["action"] != "compact_smith":
                consumed_indices.add(old_index)
            new_indices.append(indices[old_index])
            new_groups.append(native_groups[old_index])
            if action["action"] == "compact_smith":
                assert smith_projection is not None
                roots = next(
                    masters
                    for masters, pick in smith_projection["targets"]
                    if pick == action["target"]
                )
            else:
                roots = next(
                    (
                        target["牌组编号"]
                        for target in full["当前决策"].get("目标牌组", [])
                        if target.get("动作") == number
                    ),
                    [],
                )
            target_roots.append(tuple(roots))
        indices, native_groups = new_indices, tuple(new_groups)
        if row["decision"] == "MAP" or category == "ANCIENT":
            columns = frozenset(a["col"] for a in actions if a["action"] == "move")
            if category == "ANCIENT" and graph.current in graph.nodes:
                columns = frozenset(p[0] for p in graph.nodes[graph.current].children)
            ordinary, _ = move_targets(graph, columns, can_fly=row["decision"] == "MAP")
            if ordinary:
                candidate_map = candidate_graph(graph, ordinary)
                variants = complete_candidates(
                    candidate_map,
                    graph,
                    frozenset(p[0] for p in ordinary),
                    cut="two",
                    two_room=True,
                )
                if variants:
                    compact[
                        ACT_CANDIDATES
                        if category == "ANCIENT"
                        else REACHABLE_CANDIDATES
                    ] = candidate_variant_rows(candidate_map, graph, variants)
        if row["decision"] == "MAP":
            from sim.compact_flight_routes import flight_candidate_rows
            from sim.compact_view import FLIGHT_CANDIDATES

            flight_columns=frozenset(action['col'] for action in actions if action['action']=='move')
            if not flight_columns and graph.current in graph.nodes:
                flight_columns=frozenset(point[0] for point in graph.nodes[graph.current].children)
            if flight_rows := flight_candidate_rows(graph, flight_columns):
                compact[FLIGHT_CANDIDATES] = flight_rows
        # 与 ObservationBuilder 一样把选择屏放在路线候选之后。
        current_decision = compact.pop("当前决策")
        compact["当前决策"] = current_decision
        compact = self.translated_tree(compact)
        final_labels = tuple(self.official_text(label) for label in final_labels)
        payload = {"公开局面": compact}
        text = format_compact_text(payload)
        if re.search(r"\{[^}]+\}", text):
            raise NativePageError("页面含未替换占位符")
        return NativePage(
            full,
            compact,
            text,
            final_actions,
            final_labels,
            tuple(indices),
            category,
            tuple(dict.fromkeys(notes)),
            native_groups,
            tuple(target_roots),
        )
