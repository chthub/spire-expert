"""第三层人工验收题：正常对局取样、真实手牌执行及当前时刻移除遗物。

只使用CPU；完整wire仅留在专属私有取样文件，题面由正式公开观察器生成。
"""

from __future__ import annotations

from release_config import path as release_path

import copy
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagen.knowledge import terminology as T

# 在加载Rust/数值库前限制线程；不加载LLM或访问模型服务。
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sts2_rs as _engine

from sim.env import EXCLUDED_EVENT_IDS, GAME_VERSION, SpireEnv, Teacher
from sim.observation import ObservationBuilder
from sim.strategic import _cards

engine: Any = _engine
Record = dict[str, Any]
SYSTEM = (
    "你熟悉《杀戮尖塔2》v0.111.0。用简洁、自然的中文回答；未另行说明时没有其他加成。"
)
OUTPUT_DIR = release_path('REAL_DATA_KNOWLEDGE_V0_PREVIEW_COMBO', 'data/knowledge/v0/preview_combo')
CHARACTERS = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")
SIMS, BOSS_SIMS, WORKERS = 128, 512, 10
# 每个split每个角色两局；不同角色也不用相同seed。
RUNS = (
    tuple(
        (split, character, base + ci * 100 + i)
        for split, base in (("train", 21000), ("exam", 31000))
        for ci, character in enumerate(CHARACTERS[:3])
        for i in range(2)
    )
    + tuple(
        (split, "Silent", base + i)
        for split, base in (("train", 21100), ("exam", 31100))
        for i in range(2, 6)
    )
    + tuple(
        (split, character, base + ci * 100 + i)
        for split, base in (("train", 21300), ("exam", 31300))
        for ci, character in enumerate(CHARACTERS[3:])
        for i in range(4)
    )
    + tuple(
        (split, character, base + ci * 100 + i)
        for split, base in (("train", 21500), ("exam", 31500))
        for ci, character in enumerate(CHARACTERS[:3])
        for i in range(2)
    )
)
SAFE_CARDS = frozenset(
    {
        "STRIKE_IRONCLAD",
        "STRIKE_SILENT",
        "STRIKE_DEFECT",
        "DEFEND_IRONCLAD",
        "DEFEND_SILENT",
        "DEFEND_DEFECT",
        "BASH",
        "ANGER",
        "CLEAVE",
        "IRON_WAVE",
        "TWIN_STRIKE",
        "HEAVY_BLADE",
        "PERFECTED_STRIKE",
        "BODY_SLAM",
        "NEUTRALIZE",
        "DAGGER_SPRAY",
        "SLICE",
        "POISONED_STAB",
        "DASH",
        "DEADLY_POISON",
        "CLOAK_AND_DAGGER",
        "BACKSTAB",
        "SHIV",
        "CLAW",
        "GO_FOR_THE_EYES",
        "BEAM_CELL",
        "LEAP",
        "CHARGE_BATTERY",
        "STEAM_BARRIER",
        "BOOT_SEQUENCE",
        "BALL_LIGHTNING",
        "COLD_SNAP",
    }
)


def _dump(path: Path, rows: list[Record]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _metadata(**extra: Any) -> Record:
    return {
        "preview_only": True,
        "game_version": GAME_VERSION,
        "build_info": engine.build_info(),
        **extra,
    }


def _harvest(spec: tuple[str, str, int]) -> Record:
    """一位环境拥有者顺序执行一局；不改变老师选择或真实资源。"""
    split, character, seed = spec
    env = SpireEnv().reset(seed, character=character, game_version=GAME_VERSION)
    sims, boss_sims = (
        (512, 1024) if character == "Silent" and seed % 100 >= 2 else (SIMS, BOSS_SIMS)
    )
    if character in {"Regent", "Necrobinder"} or seed % 10000 >= 1500:
        sims, boss_sims = 512, 2048
        os.environ["STS2_PPO_FEATURES"] = (
            "card_mods,reward_upgrade" if character == "Ironclad" else ""
        )
    teacher = Teacher(seed=seed, sims=sims, boss_sims=boss_sims)
    assert env.rm is not None
    observation = ObservationBuilder()
    prefix: list[Record] = []
    snapshots: list[Record] = []
    seen: Counter[tuple[int, int]] = Counter()
    combats: list[Record] = []
    previous_combat = False
    combat_actions = 0
    error = None
    for _ in range(6000):
        if env.is_over:
            break
        if env.in_combat:
            cs = env.combat_state()
            d = engine.state_to_dict(cs)
            entry = not previous_combat
            combat_actions = 0 if entry else combat_actions
            n_deck = len(env.rm.master_deck())
            n_relic = len(env.rm.relics())
            if entry:
                combats.append(
                    {
                        "act": env.rm.act_index,
                        "floor": env.floor,
                        "deck_size": n_deck,
                        "relic_count": n_relic,
                    }
                )
            key = (env.floor, d["turn"])
            # 每场取入口、第二回合第一步与一次中途步；保留不达规模的战斗统计。
            wanted = entry or (d["turn"] <= 4 and seen[key] < 3)
            if wanted and 20 <= n_deck <= 40 and 5 <= n_relic <= 20:
                try:
                    public = observation.observe_combat(cs)
                    deck = _cards(
                        env.rm.master_deck_detailed(), env.rm.master_deck_enchantments()
                    )
                    public["完整牌组"] = observation._translate(
                        {"deck": observation._deck(deck)}
                    )["牌组"]
                    snapshots.append(
                        {
                            "wire": d,
                            "public": public,
                            "metadata": _metadata(
                                split=split,
                                character=character,
                                seed=seed,
                                mode=env.mode,
                                ascension=0,
                                neow_start=True,
                                excluded_events=list(EXCLUDED_EVENT_IDS),
                                act=env.rm.act_index,
                                floor=env.floor,
                                turn=d["turn"],
                                combat_entry=entry,
                                combat_actions=combat_actions,
                                observed_at=datetime.now(UTC).isoformat(),
                                action_prefix=copy.deepcopy(prefix),
                                deck_size=n_deck,
                                relic_count=n_relic,
                                teacher_sims=sims,
                                teacher_boss_sims=boss_sims,
                                teacher_features=os.environ.get(
                                    "STS2_PPO_FEATURES", ""
                                ),
                                cpu_threads=len(os.listdir("/proc/self/task")),
                            ),
                        }
                    )
                except (ValueError, KeyError) as exc:
                    error = f"公开渲染失败：{exc}"
                seen[key] += 1
            combat_actions += 1
        previous_combat = env.in_combat
        try:
            legal = env.legal_actions()
            record = teacher.step(env)
            if record is None:
                error = "老师未返回动作"
                break
            action = record["action"]
            if action not in legal:
                raise ValueError(f"老师动作不在前置合法列表：{action}")
            prefix.append(action)
        except (ValueError, RuntimeError) as exc:
            error = f"对局停止：{type(exc).__name__}: {exc}"
            break
    return {
        "snapshots": snapshots,
        "metadata": _metadata(
            split=split,
            character=character,
            seed=seed,
            mode=env.mode,
            ascension=0,
            neow_start=True,
            teacher_sims=sims,
            teacher_boss_sims=boss_sims,
            teacher_features=os.environ.get("STS2_PPO_FEATURES", ""),
            cpu_threads=len(os.listdir("/proc/self/task")),
            action_prefix=prefix,
            combats=combats,
            over=env.is_over,
            won=env.won,
            floor=env.floor,
            error=error,
        ),
    }


def _collect(output_dir: Path) -> list[Record]:
    private_dir = output_dir / "real_private"
    private_dir.mkdir(parents=True, exist_ok=True)
    private_dir.chmod(0o700)
    missing = [
        spec
        for spec in RUNS
        if not (private_dir / f"{spec[0]}_{spec[1]}_{spec[2]}.json").exists()
    ]
    if missing:
        with ProcessPoolExecutor(max_workers=min(WORKERS, len(missing))) as pool:
            for spec, run in zip(missing, pool.map(_harvest, missing), strict=True):
                path = private_dir / f"{spec[0]}_{spec[1]}_{spec[2]}.json"
                path.write_text(json.dumps(run, ensure_ascii=False))
    paths = [private_dir / f"{s}_{c}_{seed}.json" for s, c, seed in RUNS]
    for path in paths:
        path.chmod(0o600)
    return [json.loads(path.read_text()) for path in paths]


def _without_instance_ids(value: Any) -> Any:
    """仅忽略往返重编号，保留牌的每一个数值、附魔与战斗变量。"""
    if isinstance(value, dict):
        value = copy.deepcopy(value)
        # wire重建会把固有关键词再次写入战斗变量，两种表示语义相同。
        if "flags" in value and "combat_vars" in value:
            variables = value["combat_vars"]
            for flag in ("ethereal", "exhaust"):
                key = flag + "_this_combat"
                if flag in value["flags"] and variables.get(key) == 1:
                    variables.pop(key)
            if not variables:
                value.pop("combat_vars")
        return {
            k: _without_instance_ids(v)
            for k, v in value.items()
            if k not in {"stable_idx", "uid"}
        }
    if isinstance(value, list):
        return [_without_instance_ids(v) for v in value]
    return value


def _rebuild(
    original: Any,
    removed: str | None = None,
    removed_power: tuple[int | None, str] | None = None,
) -> Any:
    wire = engine.state_to_dict(original)
    modified = copy.deepcopy(wire)
    if removed is not None:
        relics = modified["player"]["relics"]
        kept = [r for r in relics if r["id"] != removed]
        if len(kept) != len(relics) - 1:
            raise ValueError("反事实必须恰好移除一件现有遗物")
        modified["player"]["relics"] = kept
    if removed_power is not None:
        owner, name = removed_power
        creature = modified["player"] if owner is None else modified["encounter"][owner]
        kept_powers = [p for p in creature["powers"] if p["name"] != name]
        if len(kept_powers) != len(creature["powers"]) - 1:
            raise ValueError("反事实必须恰好移除一个现有状态")
        creature["powers"] = kept_powers
    # 从完整真实wire重建，绝不提供牌ID列表或默认构造牌数值。
    rebuilt = engine.state_from_dict(modified)
    rebuilt.transplant_hidden(
        original,
        carry_relic_counters=[r["id"] for r in modified["player"]["relics"]],
        carry_power_counters=[p["name"] for p in modified["player"]["powers"]],
    )
    actual = engine.state_to_dict(rebuilt)
    actual_deck, original_deck = actual["deck"], wire["deck"]

    # calculated_value是派生预览，不是持久牌实例字段；部分公开累计历史
    # 不在wire中，重建后预览会变化。所有持久字段仍逐项比较，题目执行的
    # 数值另由原始/重建/trace三路核对；未审计的历史牌不能据预览作标签。
    def persistent(deck: Record) -> Record:
        return {
            pile: [
                {k: v for k, v in card.items() if k != "calculated_value"}
                if isinstance(card, dict)
                else card
                for card in cards
            ]
            for pile, cards in deck.items()
        }

    actual_deck, original_deck = persistent(actual_deck), persistent(original_deck)
    if _without_instance_ids(actual_deck) != _without_instance_ids(original_deck):
        raise ValueError("完整牌数值或牌堆内容未被往返保留")
    return rebuilt


def _measure(wire: Record) -> Record:
    return {
        "敌方生命": [e["hp"] for e in wire["encounter"]],
        "敌方格挡": [e["block"] for e in wire["encounter"]],
        "自身格挡": wire["player"]["block"],
        "能量": wire["player"]["energy"],
    }


def _difference(before: Record, after: Record) -> Record:
    return {
        "敌方生命损失": sum(before["敌方生命"]) - sum(after["敌方生命"]),
        "敌方格挡减少": sum(before["敌方格挡"]) - sum(after["敌方格挡"]),
        "自身格挡变化": after["自身格挡"] - before["自身格挡"],
        "剩余能量": after["能量"],
    }


def _safe_actions(cs: Any) -> list[Record]:
    d = engine.state_to_dict(cs)
    return [
        a
        for a in cs.legal_actions()
        if a["action"] == "play"
        and d["deck"]["hand"][a["card_index"]]["id"] in SAFE_CARDS
    ]


def _verified_calculation(before: Record, after: Record, action: Record) -> str:
    """简单牌的规则分解须与本步真实执行相符；复杂修正不猜公式。"""
    card = before["deck"]["hand"][action["card_index"]]
    if card.get("enchantment") or card.get("affliction"):
        return ""
    powers = {p["name"]: p["amount"] for p in before["player"]["powers"]}
    relics = {r["id"]: r for r in before["player"]["relics"] if not r.get("is_melted")}
    damage_cards = {"STRIKE_IRONCLAD", "STRIKE_SILENT", "STRIKE_DEFECT", "ANGER"}
    if card["id"] in damage_cards:
        target = action.get("target_index")
        if target is None:
            return ""
        enemy = before["encounter"][target]
        if enemy["block"]:
            return ""
        enemy_powers = {p["name"]: p["amount"] for p in enemy["powers"]}
        value = card["base_damage"]
        parts = [f"基础伤害{value}"]
        for name, amount in (
            ("力量", powers.get("STRENGTH", 0)),
            ("活力", powers.get("VIGOR", 0)),
            (
                "打击木偶",
                3
                if card["id"].startswith("STRIKE_") and "STRIKE_DUMMY" in relics
                else 0,
            ),
        ):
            if amount:
                value += amount
                parts.append(f"{name}{amount}")
        expression = "＋".join(parts)
        if len(parts) > 1:
            expression = f"（{expression}）"
        result = Fraction(max(0, value))
        if powers.get("WEAK", 0) > 0:
            result *= Fraction(3, 4)
            expression += "×虚弱0.75"
        if enemy_powers.get("VULNERABLE", 0) > 0:
            paper = "PAPER_PHROG" in relics
            result *= Fraction(7, 4) if paper else Fraction(3, 2)
            expression += "×纸蛙易伤1.75" if paper else "×易伤1.5"
        if relics.get("PEN_NIB", {}).get("counter", 0) % 10 == 9:
            result *= 2
            expression += "×钢笔尖2"
        expected = result.numerator // result.denominator
        actual = enemy["hp"] - after["encounter"][target]["hp"]
        # 不把击杀截断或格挡吸收误当成伤害公式正确的证据。
        if enemy["hp"] < expected or expected != actual or expected <= 0:
            return ""
        name = "愤怒" if card["id"] == "ANGER" else "打击"
        rounding = (
            f"＝{float(result):g}，向下取整为{expected}"
            if result.denominator != 1
            else f"＝{expected}"
        )
        return f"{name}的伤害计算：{expression}{rounding}点，与实际生命损失一致。"
    if card["id"] in {"DEFEND_IRONCLAD", "DEFEND_SILENT", "DEFEND_DEFECT"}:
        dexterity = powers.get("DEXTERITY", 0)
        result = Fraction(max(0, card["base_block"] + dexterity))
        expression = f"基础格挡{card['base_block']}" + (
            f"＋敏捷{dexterity}" if dexterity else ""
        )
        if dexterity:
            expression = f"（{expression}）"
        if powers.get("FRAIL", 0) > 0:
            result *= Fraction(3, 4)
            expression += "×脆弱0.75"
        if "VAMBRACE" in relics and relics["VAMBRACE"].get("counter", 0) == 0:
            result *= 2
            expression += "×臂甲2"
        expected = result.numerator // result.denominator
        actual = after["player"]["block"] - before["player"]["block"]
        if expected == actual and expected > 0:
            return f"防御的格挡计算：{expression}，按引擎取整得{expected}点，与实际新增格挡一致。"
    return ""


def _probe(original: Any, actions: list[Record]) -> Record:
    """在原始对局clone上执行；拒绝抽牌、随机遗物、选择屏和跨回合。"""
    cs = original.clone()
    start = engine.state_to_dict(cs)
    if len(start["deck"]["hand"]) > 10:
        raise ValueError("初始手牌超过引擎10张上限")
    steps = []
    for requested in actions:
        # 每步都从此实例的合法动作重新绑定，目标按索引，绝不用target_uid。
        legal = [a for a in cs.legal_actions() if a == requested]
        if len(legal) != 1:
            raise ValueError("测试动作在当前实例不合法")
        before = engine.state_to_dict(cs)
        cs.apply(legal[0])
        after = engine.state_to_dict(cs)
        # 真实有序牌堆不支持rng_fingerprint；直接核对真实run的全部随机流。
        if before.get("rng") != after.get("rng") or before.get(
            "rng_counters"
        ) != after.get("rng_counters"):
            raise ValueError("动作消耗随机流，可能存在随机遗物或随机目标")
        if before["deck"]["draw_pile"] != after["deck"]["draw_pile"]:
            raise ValueError("动作改变真实抽牌堆，拒绝抽牌或重排")
        if len(after["deck"]["hand"]) > 10:
            raise ValueError("出牌后手牌超过引擎10张上限")
        if (
            cs.pending_choice()
            or cs.has_pending_play()
            or before["turn"] != after["turn"]
        ):
            raise ValueError("动作需要未完成选择或跨回合")
        if len(before["encounter"]) != len(after["encounter"]):
            raise ValueError("动作改变敌方阵容")
        invariant = cs.check_invariants("knowledge real probe")
        if invariant:
            raise ValueError(f"引擎不变量失败：{invariant}")
        steps.append(
            {
                "before": _measure(before),
                "after": _measure(after),
                "hand_size_before": len(before["deck"]["hand"]),
                "hand_size_after": len(after["deck"]["hand"]),
                "result": _difference(_measure(before), _measure(after)),
                "calculation": _verified_calculation(before, after, legal[0]),
            }
        )
    return {
        "before": _measure(start),
        "after": steps[-1]["after"],
        "steps": steps,
        "initial_hand_size": len(start["deck"]["hand"]),
        "result": _difference(_measure(start), steps[-1]["after"]),
    }


def _localized_monster(name: str) -> str:
    """引擎展示名 → 官方名（残杀千足虫各段按 terminology.segment_label）。"""
    m = re.fullmatch(r"Decimillipede Segment \((Front|Middle|Back)\)", name)
    if m:
        return T.segment_label(m[1])
    if name == "DenseVegetationWriggler":
        return T.monster_name("DENSE_VEGETATION_WRIGGLER")
    return name


def _game_description(card: Record) -> str:
    """从已有公开牌面取游戏文本，去掉渲染诊断，保留附魔和侵蚀。"""
    description = card.get("效果说明", "")
    if description.startswith("未解析/未核验"):
        description = description.split("静态参考：", 1)[-1]
    description = re.sub(
        r"；(?:未悬停目标牌面值|已含适用增益|部分实例效果未核验|当前费用未核验)[^；]*",
        "",
        description,
    )
    description = re.sub(r"（效果未核验；静态参考：([^）]*)）", r"（\1）", description)
    description = description.replace("（效果未核验）", "")
    description = re.sub(r"；文本未核验[^；]*", "", description)
    for modifier in re.finditer(
        r"(?:附魔|侵蚀)：[^×；（）]+×(\d+)（([^）]+)）", description
    ):
        old = modifier[0]
        description = description.replace(old, old.replace("X", modifier[1]))
    if not description:
        description = "，".join(card.get("关键词", []))
    if (
        not description
        or "？？" in description
        or re.search(r"\{[^}]+\}|\[[A-Za-z]+\]", description)
    ):
        raise ValueError("公开手牌描述不完整")
    return description.replace("。；", "；").rstrip("。；") + "。"


def _printed_card(actual: Record, public: Record) -> Record:
    """牌面用真实实例值重渲染，绝不把目标伤害预览放进题目。"""
    from datagen.knowledge.combo.real_formula import printed_description

    text = ObservationBuilder().text
    custom = printed_description(actual)
    if custom is not None:
        modifiers = re.findall(
            r"(?:附魔|侵蚀)：[^；]+(?:；静态参考：[^）]*）)?",
            public.get("效果说明", ""),
        )
        return {
            **public,
            "效果说明": custom + ("；" + "；".join(modifiers) if modifiers else ""),
        }
    row = text._db["cards"].get(text._key("cards", actual["id"]), {})
    if re.search(r"\{Calculated", row.get("template", {}).get("zhs", "")):
        # 背景牌允许干净的版本化静态规则；不把未核验派生值放进输入。
        static = (
            row.get("desc", {})
            .get("zhs", {})
            .get("upgraded" if actual.get("upgraded") else "base")
        )
        if not static or "{" in static:
            raise ValueError("Calculated牌缺少可用静态描述")
        modifiers = re.findall(
            r"(?:附魔|侵蚀)：[^；]+(?:；静态参考：[^）]*）)?",
            public.get("效果说明", ""),
        )
        return {
            **public,
            "效果说明": static + ("；" + "；".join(modifiers) if modifiers else ""),
        }

    printed = text.card_data(actual, in_combat=False)
    result = {**public, "效果说明": printed["description"]}
    result["关键词"] = printed.get("keywords", [])
    return result


def _card_name(card: Record) -> str:
    return card["名称"] + ("+" if card["已升级"] else "")


def _enemy_name(wire: Record, index: int) -> str:
    text = ObservationBuilder().text
    names = [
        _localized_monster(text.name("monsters", e["kind"])) for e in wire["encounter"]
    ]
    same = [i for i, name in enumerate(names) if name == names[index]]
    if len(same) == 1:
        return names[index]
    rank = same.index(index)
    if len(same) == 2:
        return ("左边的" if rank == 0 else "右边的") + names[index]
    return f"从左数第{rank + 1}只" + names[index]


def _hand_name(public_hand: list[Record], index: int) -> str:
    card = public_hand[index]
    name = _card_name(card)
    same = [i for i, c in enumerate(public_hand) if _card_name(c) == name]
    if len(same) == 1:
        return name
    costs = [public_hand[i]["费用"] for i in same]
    if costs.count(card["费用"]) == 1:
        return f"{card['费用']}费的{name}"
    if len(same) == 2:
        return ("左边的" if index == same[0] else "右边的") + name
    return f"第{same.index(index) + 1}张{name}"


def _visible_counters(
    wire: Record, relevant_card_ids: list[str] | None = None
) -> Record:
    wanted = set(relevant_card_ids or [c["id"] for c in wire["deck"]["hand"]])
    counters = {}
    cards = [
        c
        for pile in wire["deck"].values()
        if isinstance(pile, list)
        for c in pile
        if isinstance(c, dict)
    ]
    for id_, index, key, label in (
        ("FINISHER", 0, "attacks_played_this_turn", "本回合此前已打出{}张攻击牌"),
        ("LUNAR_BLAST", 1, "skills_played_this_turn", "本回合此前已打出{}张技能牌"),
    ):
        if id_ in wanted:
            value = wire["player"].get("cards_played_this_turn", [0] * 5)[index]
            counters[key] = {
                "value": value,
                "text": label.format(value),
                "method": "native_player_history_counter",
            }
    if "CRESCENT_SPEAR" in wanted:
        from datagen.knowledge.combo.real_formula import star_card_count

        value = star_card_count(wire)
        counters["star_cost_cards"] = {
            "value": value,
            "text": f"带星星费用的牌共{value}张",
            "method": "versioned_engine_star_card_table_and_public_piles",
        }
    if "HELIX_DRILL" in wanted:
        value = wire["player"].get("energy_spent_this_turn")
        method = "native_player_history_counter"
        if value is None:
            # Helix的CalculatedHits直接读真实能耗历史，不是伤害预览；不从混乱费用反推。
            values = {
                c["calculated_value"]
                for c in cards
                if c["id"] == "HELIX_DRILL" and c.get("calculated_value") is not None
            }
            value = next(iter(values)) if len(values) == 1 else None
            method = "native_helix_drill_calculated_hits"
        if value is None:
            raise ValueError("未取得真实能耗历史计数")
        if value is not None:
            counters["energy_spent_this_turn"] = {
                "value": value,
                "text": f"本回合此前已消耗{value}点能量",
                "method": method,
                "source": "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/defect/helix_drill.rs::preview_helix_drill",
            }
    if "MEMENTO_MORI" in wanted:
        value = wire["player"].get("cards_discarded_this_turn")
        if value is None:
            raise ValueError("未取得真实弃牌历史计数，不从费用或模糊前情反推")
        counters["cards_discarded_this_turn"] = {
            "value": value,
            "text": f"本回合已弃牌{value}张",
            "method": "native_player_history_counter",
        }
    if "SOUL_STORM" in wanted:
        value = sum(c["id"] == "SOUL" for c in wire["deck"]["exhaust_pile"])
        if value is not None:
            counters["exhausted_souls"] = {
                "value": value,
                "text": f"当前消耗堆有{value}张灵魂",
                "method": "public_unordered_pile_count",
            }
    return counters


def _public_question(
    snapshot: Record,
    wire: Record,
    history: list[str],
    *,
    relevant_card_ids: list[str] | None = None,
) -> str:
    public = snapshot["public"]
    m, player = snapshot["metadata"], public["玩家"]
    hand = [
        _printed_card(actual, visible)
        for actual, visible in zip(wire["deck"]["hand"], public["手牌"], strict=True)
    ]

    def effects(owner: Record) -> str:
        entries = [
            p for field in ("增益", "减益", "其他状态") for p in owner.get(field, [])
        ]
        # 临时力量记录回合结束时的力量回退；当前力量已在“力量”中，不另加数值。
        names = {
            "Temporary Strength": "临时力量",
            "Temporary Strength Down": "临时失去力量",
            "Temporary Focus": "临时集中",
            "Temporary Dexterity": "临时敏捷",
        }
        return (
            "、".join(
                f"{names.get(p['名称'], p['名称'])}{p['层数']}层" for p in entries
            )
            or "无"
        )

    relics = [
        r["名称"]
        + (f"（计数{r['可见计数']}）" if "可见计数" in r else "")
        + ("（蜡制）" if r.get("蜡制") else "")
        + ("（已熔化）" if r.get("已熔化") else "")
        for r in player["遗物"]
    ]
    deck = []
    for card in public["完整牌组"]:
        modifiers = re.findall(r"(?:附魔|侵蚀)：[^（；]+", card.get("效果说明", ""))
        deck.append(
            f"{card.get('数量', 1)}×{_card_name(card)}"
            + ("（" + "、".join(modifiers) + "）" if modifiers else "")
        )
    lines = [
        (
            f"第{m['act']}幕，{player['名称']}，进阶{m['ascension']}，第{wire['turn']}回合；"
            f"生命{player['生命']}/{player['最大生命']}，格挡{player['格挡']}，能量{player['能量']}。"
        ),
        f"遗物（{m['relic_count']}件）：" + "、".join(relics) + "。",
        "自身状态：" + effects(player) + "。",
        f"完整牌组（{m['deck_size']}张，+表示已升级）：" + "、".join(deck) + "。",
        "手牌（从左到右）："
        + "；".join(
            f"{_card_name(c)}（{c['费用']}费"
            + (f"、{c['星星费用']}星星" if c.get("星星费用") is not None else "")
            + f"）：{_game_description(c)}"
            for c in hand
        ),
    ]
    if player.get("星星") is not None:
        lines[0] += f"星星{player['星星']}。"
    if player.get("奥斯提"):
        osty = player["奥斯提"]
        lines[2] += f"奥斯提生命{osty['生命']}/{osty['最大生命']}，格挡{osty['格挡']}。"
    if player.get("充能球"):
        lines[2] += (
            "充能球："
            + "、".join(
                f"{o['名称']}（被动{o.get('被动数值', '未知')}，激发{o.get('激发数值', '未知')}）"
                for o in player["充能球"]
            )
            + "。"
        )
    lines.append(
        "敌人："
        + "；".join(
            f"{_enemy_name(wire, i)}，生命{e['生命']}/{e['最大生命']}，格挡{e['格挡']}，状态{effects(e)}"
            + ("，已离场" if e["已离场"] else "")
            for i, e in enumerate(public["敌人"])
        )
        + "。"
    )
    piles = []
    for field in ("抽牌堆", "弃牌堆", "消耗堆"):
        values = public.get(field, [])
        if values:
            piles.append(
                field
                + ("（无序）" if field == "抽牌堆" else "")
                + "："
                + "、".join(
                    f"{c['名称']}{'+' if c['已升级'] else ''}×{c['数量']}"
                    for c in values
                )
            )
    if piles:
        lines.append("；".join(piles) + "。")
    history = [item for item in history if item and "完成一次公开选牌" not in item]
    if history:
        lines.append("本场此前：" + "；".join(history) + "。")
    counts = wire["player"].get("cards_played_this_turn", [0] * 5)
    played = [
        f"{n}{c}张"
        for n, c in zip(("攻击", "技能", "能力", "诅咒", "状态", "任务"), counts)
        if c
    ]
    if played:
        lines.append("本回合已打出：" + "、".join(played) + "。")
    counters = _visible_counters(wire, relevant_card_ids)
    if counters:
        lines.append("；".join(c["text"] for c in counters.values()) + "。")
    return "\n".join(lines)


def _action_labels(
    wire: Record, actions: list[Record], cs: Any
) -> tuple[list[str], list[int]]:
    initial = {c["stable_idx"]: i for i, c in enumerate(wire["deck"]["hand"])}
    public = ObservationBuilder().observe_combat(cs)["手牌"]
    labels, indexes = [], []
    clone = cs.clone()
    for action in actions:
        current = engine.state_to_dict(clone)
        card = current["deck"]["hand"][action["card_index"]]
        if card["stable_idx"] not in initial:
            raise ValueError("序列产生的新牌不属于题首手牌")
        index = initial[card["stable_idx"]]
        label = _hand_name(public, index)
        target = action.get("target_index")
        if target is not None and len(current["encounter"]) > 1:
            label += "攻击" + _enemy_name(current, target)
        labels.append(label)
        indexes.append(index)
        clone.apply(next(a for a in clone.legal_actions() if a == action))
    return labels, indexes


def _calculation_text(probe: Record, quantity: str) -> str:
    key = "敌方生命损失" if quantity == "damage" else "自身格挡变化"
    pieces = []
    for step in probe["steps"]:
        if not step["result"][key]:
            continue
        text = step.get("calculation", "")
        if quantity == "damage" and "的伤害计算：" in text:
            text = (
                text.replace("的伤害计算：", "：")
                .split("，与实际")[0]
                .replace("，向下取整为", "，取整为")
            )
        elif quantity == "block" and "的格挡计算：" in text:
            text = (
                text.replace("的格挡计算：", "：")
                .split("，与实际")[0]
                .replace("，按引擎取整得", "＝")
                .replace("基础格挡", "")
            )
        else:
            b, a = step["before"], step["after"]
            text = (
                f"这张牌让敌人的生命减少{step['result'][key]}点"
                if quantity == "damage"
                else f"这张牌提供{a['自身格挡'] - b['自身格挡']}点格挡"
            )
        pieces.append(text.rstrip("。"))
    values = [s["result"][key] for s in probe["steps"] if s["result"][key]]
    if len(values) > 1:
        pieces.append("合计" + "＋".join(map(str, values)) + f"＝{sum(values)}")
    return "；".join(pieces) + "。"


def _focused_answer(probe: Record, quantity: str) -> Record:
    return (
        {"伤害": probe["result"]["敌方生命损失"]}
        if quantity == "damage"
        else {"格挡": probe["result"]["自身格挡变化"]}
    )


def _quantity(probe: Record) -> str:
    if probe["result"]["敌方生命损失"] > 0:
        # 选没有格挡吸收和击杀截断的伤害，玩家问的伤害与实际扣血一致。
        for step in probe["steps"]:
            if step["result"]["敌方生命损失"] and (
                any(
                    b != a and (b == 0 or a == 0)
                    for b, a in zip(
                        step["before"]["敌方生命"],
                        step["after"]["敌方生命"],
                        strict=True,
                    )
                )
                or any(step["before"]["敌方格挡"])
            ):
                raise ValueError("伤害存在格挡吸收或击杀截断")
        return "damage"
    if probe["result"]["自身格挡变化"] > 0:
        return "block"
    raise ValueError("没有适合自然问答的非零伤害或格挡")


def _candidate(
    snapshot: Record,
    cs: Any,
    actions: list[Record],
    kind: str,
    history: list[str],
    removed: str | None = None,
) -> Record:
    for card in snapshot["wire"]["deck"]["hand"]:
        variables = card.get("combat_vars", {})
        visible = {"generated_in_combat"}
        if "ethereal" in card.get("flags", []):
            visible.add("ethereal_this_combat")
        if "exhaust" in card.get("flags", []):
            visible.add("exhaust_this_combat")
        if set(variables) - visible or card.get("base_replay_count", 1) != 1:
            raise ValueError("手牌含公开渲染未覆盖的实例变量")
    original = _probe(cs, actions)
    # 原始对局clone与完整wire重建的执行结果必须逐步测量一致。
    rebuilt = _probe(_rebuild(cs), actions)
    if original != rebuilt:
        raise ValueError("原始对局与wire往返逐步执行结果不一致")
    wire = engine.state_to_dict(cs)
    labels, hand_indexes = _action_labels(wire, actions, cs)
    quantity = _quantity(original)
    instruction = (
        "现在打出" + labels[0]
        if len(labels) == 1
        else "先打出" + "，再打出".join(labels)
    )
    amount_name = "伤害" if quantity == "damage" else "格挡"
    instruction += (
        f"，{'会造成' if quantity == 'damage' else '能获得'}多少{amount_name}？"
    )
    result = _focused_answer(original, quantity)
    amount = next(iter(result.values()))
    explanation = (
        f"{'会造成' if quantity == 'damage' else '能获得'}{amount}点{amount_name}。"
        + _calculation_text(original, quantity)
    )
    counterfactual = None
    if removed is not None:
        counterfactual = _probe(_rebuild(cs, removed), actions)
        if quantity != "damage" or _quantity(counterfactual) != "damage":
            raise ValueError("遗物反事实只选自然伤害题")
        relic_name = ObservationBuilder().text.name("relics", removed)
        before_damage, without_damage = (
            original["result"]["敌方生命损失"],
            counterfactual["result"]["敌方生命损失"],
        )
        if before_damage == without_damage:
            raise ValueError("遗物没有改变这次伤害")
        result = {"有遗物时伤害": before_damage, "无遗物时伤害": without_damage}
        instruction += f"如果没有{relic_name}呢？"
        explanation = f"有{relic_name}时造成{before_damage}点伤害，没有它时造成{without_damage}点。"
        explanation += f"有它时{_calculation_text(original, quantity).rstrip('。')}；没有它时{_calculation_text(counterfactual, quantity)}"
    if snapshot["metadata"]["split"] == "exam":
        instruction += "只输出JSON，键为：" + "、".join(result) + "。"
    metadata = {
        **snapshot["metadata"],
        "question_type": kind,
        "asked_quantity": quantity,
        "test_actions": actions,
        "initial_hand_indexes": hand_indexes,
        "removed_relic": removed,
        "counterfactual_semantics": "remove_at_current_moment" if removed else None,
        "engine_result": original,
        "roundtrip_result": rebuilt,
        "counterfactual_result": counterfactual,
        "roundtrip_matches_original": True,
        "all_card_values_preserved": True,
        "no_draw_or_randomness": True,
        "hand_description_source": "serialized_card_values_noncombat_render",
        "state_source": "SpireEnv normal Neow run; exact legal-action replay; original CombatState.clone",
        "private_snapshot": f"real_private/{snapshot['metadata']['split']}_{snapshot['metadata']['character']}_{snapshot['metadata']['seed']}.json",
    }
    return {
        "layer": 3,
        "split": metadata["split"],
        "question": _public_question(snapshot, wire, history) + "\n" + instruction,
        "answer": result,
        "answer_text": explanation,
        "metadata": metadata,
    }


def _influence_candidate(
    snapshot: Record, cs: Any, action: Record, history: list[str]
) -> Record:
    item = _candidate(snapshot, cs, [action], "influence", history)
    if item["metadata"]["asked_quantity"] != "damage":
        raise ValueError("影响辨识只选伤害题")
    wire = engine.state_to_dict(cs)
    baseline = item["metadata"]["engine_result"]["result"]["敌方生命损失"]
    evidence = []
    names: dict[str, list[str]] = {"遗物": [], "状态": []}
    text = ObservationBuilder().text
    comparisons: list[tuple[str, str, Any]] = [
        ("遗物", text.name("relics", r["id"]), (r["id"], None))
        for r in wire["player"]["relics"]
    ]
    owners = [(None, wire["player"]), *enumerate(wire["encounter"])]
    for owner, creature in owners:
        for power in creature["powers"]:
            if power["amount"]:
                label = (
                    "" if owner is None else _enemy_name(wire, owner) + "的"
                ) + text.name("powers", power["name"])
                comparisons.append(("状态", label, (None, (owner, power["name"]))))
    for category, label, (relic, power) in comparisons:
        result = _probe(_rebuild(cs, relic, power), [action])
        affected = result["result"]["敌方生命损失"] != baseline
        if affected:
            names[category].append(label)
        evidence.append(
            {
                "category": category,
                "name": label,
                "removed_relic": relic,
                "removed_power": power,
                "result": result,
                "affected": affected,
            }
        )
    if not names["遗物"] and not names["状态"]:
        raise ValueError("辨识题没有改变伤害的遗物或状态")
    labels, _ = _action_labels(wire, [action], cs)
    question = (
        _public_question(snapshot, wire, history)
        + "\n只打出"
        + labels[0]
        + "，当前哪些遗物和状态在影响它的伤害？"
    )
    if item["split"] == "exam":
        question += "只输出JSON，键为：遗物、状态；值为中文名称列表，无则为空列表。"
    parts = []
    if names["遗物"]:
        parts.append("遗物是" + "、".join(names["遗物"]))
    if names["状态"]:
        parts.append("状态是" + "、".join(names["状态"]))
    explanation = (
        "影响伤害的"
        + "，".join(parts)
        + "。"
        + _calculation_text(item["metadata"]["engine_result"], "damage")
    )
    item.update(question=question, answer=names, answer_text=explanation)
    item["metadata"].update(
        question_type="influence",
        influence_evidence=evidence,
        influence_metric="enemy_hp_loss",
    )
    return item


def _public_history(cs: Any, action: Record) -> str:
    d = engine.state_to_dict(cs)
    text = ObservationBuilder().text
    prefix = f"第{d['turn']}回合："
    if action["action"] == "play_card":
        card = d["deck"]["hand"][action["hand_idx"]]
        name = text.name("cards", card["id"])
        return prefix + f"打出{name}{'（已升级）' if card['upgraded'] else ''}"
    if action["action"] == "end_turn":
        return prefix + "结束回合"
    if action["action"] == "drink_potion":
        potion = d["player"]["potions"][action["potion_slot"]]
        return prefix + "使用" + text.name("potions", potion)
    return ""


def _run_candidates(run: Record, rejections: Counter[str]) -> list[Record]:
    m = run["metadata"]
    env = SpireEnv().reset(
        m["seed"], character=m["character"], game_version=GAME_VERSION
    )
    selected = {len(s["metadata"]["action_prefix"]): s for s in run["snapshots"]}
    history: list[str] = []
    candidates = []
    previous = False
    for index, action in enumerate(m["action_prefix"]):
        if env.in_combat and not previous:
            history = []
        previous = env.in_combat
        snapshot = selected.get(index)
        if snapshot:
            cs = env.combat_state()
            assert cs is not None
            wire = engine.state_to_dict(cs)
            if _without_instance_ids(wire) != _without_instance_ids(snapshot["wire"]):
                raise ValueError(f"真实对局重放不一致：{m['seed']} 动作{index}")
            safe = _safe_actions(cs)
            valid = []
            for test in safe:
                try:
                    candidate = _candidate(snapshot, cs, [test], "single", history)
                    valid.append((test, candidate))
                except (ValueError, RuntimeError, KeyError) as exc:
                    rejections[str(exc)] += 1
            # 每局面保留一个有伤害/格挡的单牌题，选择最大非零结果。
            if valid:
                valid.sort(
                    key=lambda ac: (
                        ac[1]["metadata"]["asked_quantity"] == "damage",
                        bool(
                            ac[1]["metadata"]["engine_result"]["steps"][0][
                                "calculation"
                            ]
                        ),
                    ),
                    reverse=True,
                )
                candidates.append(valid[0][1])
                try:
                    candidates.append(
                        _influence_candidate(snapshot, cs, valid[0][0], history)
                    )
                except (ValueError, RuntimeError, KeyError) as exc:
                    rejections[str(exc)] += 1
            sequence = None
            for first, _ in valid[:5]:
                clone = cs.clone()
                clone.apply(first)
                for second in _safe_actions(clone)[:8]:
                    try:
                        item = _candidate(
                            snapshot, cs, [first, second], "sequence", history
                        )
                        candidates.append(item)
                        sequence = [first, second]
                        break
                    except (ValueError, RuntimeError, KeyError) as exc:
                        rejections[str(exc)] += 1
                if sequence:
                    break
            # 选择直接改变本次伤害的动态遗物，避免开局效果的反事实歧义。
            if valid:
                options = []
                dynamic = {
                    "STRIKE_DUMMY",
                    "PEN_NIB",
                    "PAPER_PHROG",
                    "THE_BOOT",
                    "CROSSBOW",
                    "SPIKED_GAUNTLETS",
                    "KUSARIGAMA",
                    "MINIATURE_CANNON",
                }
                for relic in wire["player"]["relics"]:
                    if relic["id"] not in dynamic:
                        continue
                    for test_action, candidate in valid[:6]:
                        if candidate["metadata"]["asked_quantity"] != "damage":
                            continue
                        try:
                            item = _candidate(
                                snapshot,
                                cs,
                                [test_action],
                                "counterfactual",
                                history,
                                relic["id"],
                            )
                            r = item["answer"]
                            difference = abs(r["有遗物时伤害"] - r["无遗物时伤害"])
                            options.append((difference, item))
                        except (ValueError, RuntimeError, KeyError) as exc:
                            rejections[str(exc)] += 1
                if options:
                    options.sort(key=lambda x: x[0], reverse=True)
                    candidates.append(options[0][1])
        legal = env.legal_actions()
        if action not in legal:
            raise ValueError(f"复现动作不合法：{m['seed']} 动作{index} {action}")
        if env.in_combat:
            history.append(_public_history(env.combat_state(), action))
        env.step(action)
    return candidates


def _select(candidates: list[Record], split: str) -> list[Record]:
    chosen = []
    # 训练每角色5题；闭卷铁甲4题、另两角色各3题。同角色同一局面最多一题。
    for character in CHARACTERS:
        if split == "train":
            kinds = (
                "single",
                "sequence",
                "counterfactual",
                "influence" if character != "Silent" else "single",
                "sequence",
            )
        else:
            kinds = (
                ("single", "sequence", "counterfactual", "influence")
                if character == "Ironclad"
                else ("single", "sequence", "counterfactual")
            )
        used = set()
        pool = [
            c
            for c in candidates
            if c["split"] == split and c["metadata"]["character"] == character
        ]
        for kind in kinds:
            possible = [
                c
                for c in pool
                if c["metadata"]["question_type"] == kind
                and (c["metadata"]["seed"], len(c["metadata"]["action_prefix"]))
                not in used
            ]

            # 贪心轮换seed/幕数/入口/中途，并优先非零遗物反事实。
            def score(
                c: Record, character: str = character, kind: str = kind
            ) -> tuple[Any, ...]:
                m = c["metadata"]
                same_role = [
                    x for x in chosen if x["metadata"]["character"] == character
                ]
                effect = (
                    c["answer"].get("有遗物时伤害") != c["answer"].get("无遗物时伤害")
                    if kind == "counterfactual"
                    else False
                )
                relic_effect = (
                    bool(c["answer"].get("遗物")) if kind == "influence" else False
                )
                state_effect = (
                    bool(c["answer"].get("状态")) if kind == "influence" else False
                )
                return (
                    effect,
                    relic_effect,
                    state_effect,
                    not any(x["metadata"]["act"] == m["act"] for x in chosen),
                    not any(x["metadata"]["act"] == m["act"] for x in same_role),
                    not any(x["metadata"]["seed"] == m["seed"] for x in same_role),
                    not any(
                        x["metadata"]["combat_entry"] == m["combat_entry"]
                        for x in same_role
                    ),
                    bool(c["metadata"]["engine_result"]["steps"][0].get("calculation")),
                    m["act"] == 3,
                    m["combat_entry"],
                    m["floor"],
                )

            if not possible:
                raise ValueError(f"真实规模局面不足：{split} {character} {kind}")
            item = max(possible, key=score)
            used.add((item["metadata"]["seed"], len(item["metadata"]["action_prefix"])))
            chosen.append(item)
    for index, item in enumerate(chosen):
        item["id"] = f"combo_real_{split}_{index:03d}"
        item["messages"] = [
            {
                "role": "system",
                "content": SYSTEM
                + ("只输出题目要求的JSON。" if split == "exam" else ""),
            },
            {"role": "user", "content": item["question"]},
            {
                "role": "assistant",
                "content": json.dumps(item["answer"], ensure_ascii=False)
                if split == "exam"
                else item["answer_text"],
            },
        ]
    return chosen


def _candidate_task(run: Record) -> tuple[list[Record], dict[str, int]]:
    rejections: Counter[str] = Counter()
    candidates = _run_candidates(run, rejections)
    return candidates, dict(rejections)


def generate(output_dir: Path) -> dict[str, Any]:
    """五角色人工验收预览；只消费/追加真实轨迹并进行完整引擎复核。"""
    from importlib import import_module

    # 固定的延迟入口；curriculum复用本文件的真实取样和clone工具，避免静态导入环。
    curriculum: Any = import_module("datagen.knowledge.combo.real_curriculum")
    return curriculum.generate(output_dir)


if __name__ == "__main__":
    print(json.dumps(generate(OUTPUT_DIR), ensure_ascii=False, indent=2), flush=True)
