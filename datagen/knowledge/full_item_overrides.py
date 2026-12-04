"""v0.111.0 遗物／药水缺口的生产定义证据；不运行游戏、不写数据。

overrides() 的键是 (category, id, field)，数值定义与显示字符串不混用。
每次调用重新读取生产源码；定位失败即报错。value 是定义参数，不声称已做
效果执行验证。sources.quote 去注释／测试，行号仍对应原文件闭区间，sha256
是原文件完整字节的 SHA256。DB 仅在 unresolved() 枚举缺口时读取，绝不取值。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from datagen.knowledge.source import production_rust, scan_rust

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
CRATES = "third_party/spire-mentor/sts2-rs/crates/"
CORE = CRATES + "sts2-core/src/"
CONTENT = CRATES + "sts2-content/src/"
EVENT = CONTENT + "relics/event_reward.rs"
SHOP = CONTENT + "relics/shop_event.rs"
NEOW = CONTENT + "relics/neow_relics.rs"
HELPERS = CORE + "relic_effects/helpers.rs"
HOOKS = CORE + "hooks.rs"
Record = dict[str, Any]
Key = tuple[str, str, str]


def overrides() -> dict[Key, Record]:
    """返回独立于 DB 候选值的静态定义补充；调用方负责合并和导出。"""
    files: dict[str, tuple[bytes, str]] = {}
    braces: dict[str, dict[int, int]] = {}
    result: dict[Key, Record] = {}

    def code(path: str) -> str:
        if path not in files:
            raw = (ROOT / path).read_bytes()
            files[path] = raw, production_rust(raw.decode())
        return files[path][1]

    def span(path: str, start: int, end: int) -> Record:
        text = code(path)
        first = text.count("\n", 0, start) + 1
        last = text.count("\n", 0, end - 1) + 1
        quote = "\n".join(text.splitlines()[first - 1 : last]).strip()
        if not quote:
            raise ValueError(f"空生产证据：{path}:{first}-{last}")
        return {
            "path": path,
            "start_line": first,
            "end_line": last,
            "quote": quote,
            "sha256": hashlib.sha256(files[path][0]).hexdigest(),
            "game_version": VERSION,
            "quote_policy": "production_rust，保留原文件行号，移除注释和测试",
        }

    def statement(path: str, needle: str) -> Record:
        text = code(path)
        if text.count(needle) != 1:
            raise ValueError(f"生产定义未唯一定位：{path}: {needle}")
        start = text.index(needle)
        return span(path, start, start + len(needle))

    def braced(path: str, start: int, required: str = "") -> Record:
        text = code(path)
        if path not in braces:
            pairs: dict[int, int] = {}
            stack: list[int] = []
            for token in scan_rust(text):
                if token.kind == "code" and token.text == "{":
                    stack.append(token.start)
                elif token.kind == "code" and token.text == "}":
                    pairs[stack.pop()] = token.end
            braces[path] = pairs
        opening = min(position for position in braces[path] if position >= start)
        source = span(path, start, braces[path][opening])
        if required and required not in source["quote"]:
            raise ValueError(f"字段语义锚点改变：{path}: {required}")
        return source

    def function(path: str, name: str, required: str = "") -> Record:
        matches = list(re.finditer(r"\bfn " + re.escape(name) + r"\s*\(", code(path)))
        if len(matches) != 1:
            raise ValueError(f"生产函数未唯一定位：{path}:{name}")
        return braced(path, matches[0].start(), required)

    def block(path: str, opening: str, required: str) -> Record:
        text = code(path)
        if text.count(opening) != 1:
            raise ValueError(f"机制分支未唯一定位：{path}: {opening}")
        return braced(path, text.index(opening), required)

    def listener(path: str, kind: str, name: str, required: str) -> list[Record]:
        body = function(path, name, required)
        text = code(path)
        # 只检查显式注册调用；同时绑定遗物枚举和函数指针，不按数字搜索。
        registrations = []
        for match in re.finditer(r"\bregister_\w+\s*\(", text):
            end = text.find(";", match.end())
            call = text[match.start() : end + 1]
            if (
                re.search(r"\b" + re.escape(name) + r"\s+as\b", call)
                and f"RelicId::{kind}," in call
            ):
                registrations.append(span(path, match.start(), end + 1))
        if len(registrations) != 1:
            raise ValueError(f"真实 handler 注册未唯一定位：{path}:{kind}:{name}")
        return [*registrations, body]

    def add(
        kind: str,
        entity: str,
        field: str,
        value: int,
        note: str,
        sources: list[Record],
        anchor: str,
        derivation: str = "literal",
    ) -> None:
        if not any(anchor in source["quote"] for source in sources):
            raise ValueError(f"值缺少字段语义锚点：{entity}.{field}")
        identity = statement(CORE + "relics.rs", f'RelicKind::{kind} => "{entity}",')
        key = ("relics", entity, field)
        if key in result:
            raise ValueError(f"重复字段：{key}")
        result[key] = {
            "value": value,
            "value_kind": "numeric",
            "evidence_kind": "production_definition",
            "sources": [identity, *sources],
            "value_anchor": anchor,
            "derivation": derivation,
            "validation_note": note,
            "game_version": VERSION,
            "validation_scope": "v0.111.0 生效的生产定义参数；未新增执行验证",
        }

    def event(
        kind: str,
        entity: str,
        field: str,
        value: int,
        handler: str,
        anchor: str,
        note: str,
    ) -> None:
        add(
            kind,
            entity,
            field,
            value,
            note,
            listener(EVENT, kind, handler, anchor),
            anchor,
        )

    def core_hook(
        kind: str,
        entity: str,
        field: str,
        value: int,
        module: str,
        handler: str,
        anchor: str,
        note: str,
    ) -> None:
        path = CORE + f"relic_effects/{module}.rs"
        add(
            kind,
            entity,
            field,
            value,
            note,
            listener(path, kind, handler, anchor),
            anchor,
        )

    # 直接函数 literal：明确的注册 handler + 所属枚举 + 字段机制。
    core_hook(
        "BoomingConch",
        "BOOMING_CONCH",
        "Energy",
        1,
        "booming_conch",
        "on_after_side_turn_start_booming_conch",
        "state.gain_energy(1);",
        "精英战首个玩家回合的能量增加量为1。",
    )
    core_hook(
        "CloakClasp",
        "CLOAK_CLASP",
        "Block",
        1,
        "cloak_clasp",
        "on_before_turn_end_cloak_clasp",
        "gain_block_player_unpowered(state, hand_size);",
        "格挡直接等于手牌张数，故每张手牌的系数为1；未把总格挡写成常量。",
    )
    result[("relics", "CLOAK_CLASP", "Block")]["derivation"] = "identity_coefficient"

    direct_events = (
        (
            "DarkstonePeriapt",
            "DARKSTONE_PERIAPT",
            "MaxHp",
            6,
            "listener_darkstone_periapt",
            "rs.gain_max_hp(6);",
            "加入诅咒时增加的最大生命参数为6。",
        ),
        (
            "DaughterOfTheWind",
            "DAUGHTER_OF_THE_WIND",
            "Block",
            1,
            "listener_daughter_of_the_wind",
            "gain_block_player_unpowered(state, 1);",
            "打出攻击牌时给予1点无加成格挡。",
        ),
        (
            "EmberTea",
            "EMBER_TEA",
            "StrengthPower",
            2,
            "listener_ember_tea",
            "apply_power_to_creature(state, player_uid, PowerKind::Strength, 2);",
            "剩余战斗次数为正时，战前给予2层力量。",
        ),
        (
            "ForgottenSoul",
            "FORGOTTEN_SOUL",
            "Damage",
            1,
            "listener_forgotten_soul",
            "target_uid,\n        1,\n        ValueProps::UNPOWERED,",
            "消耗牌触发的随机敌人无加成伤害参数为1。",
        ),
        (
            "FragrantMushroom",
            "FRAGRANT_MUSHROOM",
            "HpLoss",
            15,
            "listener_fragrant_mushroom",
            "rs.take_damage(15);",
            "获得时承受的伤害参数为15。",
        ),
        (
            "FragrantMushroom",
            "FRAGRANT_MUSHROOM",
            "Cards",
            2,
            "listener_fragrant_mushroom",
            "rs.upgrade_random_cards_stable(2)",
            "当前生产代码随机升级2张；不采用历史注释中的3。",
        ),
        (
            "FakeHappyFlower",
            "FAKE_HAPPY_FLOWER",
            "Turns",
            5,
            "listener_fake_happy_flower",
            "new_count % 5 != 0",
            "玩家回合计数每逢5的倍数触发。",
        ),
        (
            "FakeHappyFlower",
            "FAKE_HAPPY_FLOWER",
            "Energy",
            1,
            "listener_fake_happy_flower",
            "state.gain_energy(1);",
            "计数触发时给予1点能量。",
        ),
        (
            "FakeOrichalcum",
            "FAKE_ORICHALCUM",
            "Block",
            3,
            "listener_fake_orichalcum",
            "gain_block_player_unpowered(state, 3);",
            "回合结束格挡为零的判定快照通过时给予3点格挡。",
        ),
        (
            "LostWisp",
            "LOST_WISP",
            "Damage",
            8,
            "listener_lost_wisp",
            "deal_damage_to_all_alive_enemies(state, 8,",
            "能力牌触发的全体敌人伤害参数为8。",
        ),
        (
            "RoyalPoison",
            "ROYAL_POISON",
            "Damage",
            4,
            "listener_royal_poison",
            "CreatureRef::Player,\n        4,",
            "首个玩家回合对玩家的不可格挡伤害参数为4。",
        ),
        (
            "ChosenCheese",
            "CHOSEN_CHEESE",
            "MaxHp",
            1,
            "listener_chosen_cheese",
            "rs.gain_max_hp(1);",
            "战斗结束时增加1点最大生命。",
        ),
        (
            "TeaOfDiscourtesy",
            "TEA_OF_DISCOURTESY",
            "DazedCount",
            2,
            "listener_tea_of_discourtesy",
            "for _ in 0..2 {",
            "有效战斗次数内生成Dazed的循环次数为2。",
        ),
        (
            "WarHammer",
            "WAR_HAMMER",
            "Cards",
            4,
            "listener_war_hammer_run",
            "const CARDS: usize = 4;",
            "精英胜利时将局部常量4传给随机升级。",
        ),
    )
    for kind, entity, field, value, handler, anchor, note in direct_events:
        event(kind, entity, field, value, handler, anchor, note)

    # 常量必须同时出现在语义所属 handler 中；不使用 numeric_audit 的候选表。
    constant_hooks = (
        (
            "BigMushroom",
            "BIG_MUSHROOM",
            "Cards",
            2,
            CORE + "relic_effects/big_mushroom.rs",
            "on_modify_hand_draw_big_mushroom",
            "(current_draw - BIG_MUSHROOM_DRAW_PENALTY).max(0)",
            HELPERS,
            "pub(crate) const BIG_MUSHROOM_DRAW_PENALTY: i32 = 2;",
            "首回合抽牌减少参数为2。",
        ),
        (
            "FresnelLens",
            "FRESNEL_LENS",
            "NimbleAmount",
            2,
            EVENT,
            "listener_fresnel_lens_card_reward",
            "card.add_enchantment(EnchantmentId::Nimble, FRESNEL_LENS_NIMBLE);",
            EVENT,
            "const FRESNEL_LENS_NIMBLE: i32 = 2;",
            "奖励牌的Nimble附魔参数为2。",
        ),
        (
            "FakeVenerableTeaSet",
            "FAKE_VENERABLE_TEA_SET",
            "Energy",
            1,
            EVENT,
            "listener_fake_venerable_tea_set_consume",
            "state.gain_energy(FAKE_VENERABLE_TEA_SET_ENERGY);",
            EVENT,
            "const FAKE_VENERABLE_TEA_SET_ENERGY: i32 = 1;",
            "休息处标记消费时给予1点能量。",
        ),
        (
            "LavaRock",
            "LAVA_ROCK",
            "Relics",
            2,
            EVENT,
            "listener_lava_rock_rewards",
            "for _ in 0..LAVA_ROCK_RELICS {",
            EVENT,
            "const LAVA_ROCK_RELICS: usize = 2;",
            "第一幕Boss奖励追加2件遗物奖励。",
        ),
        (
            "WongosMysteryTicket",
            "WONGOS_MYSTERY_TICKET",
            "Repeat",
            3,
            EVENT,
            "listener_wongos_mystery_ticket_rewards",
            "for _ in 0..WONGOS_RELICS {",
            EVENT,
            "const WONGOS_RELICS: usize = 3;",
            "完成计数后给予3件遗物奖励。",
        ),
        (
            "WongosMysteryTicket",
            "WONGOS_MYSTERY_TICKET",
            "RemainingCombats",
            5,
            EVENT,
            "listener_wongos_mystery_ticket_rewards",
            "counter < WONGOS_COMBATS_NEEDED",
            EVENT,
            "const WONGOS_COMBATS_NEEDED: i32 = 5;",
            "初始战斗门槛5；不是已进行对局中的动态剩余量。",
        ),
        (
            "PaelsTooth",
            "PAELS_TOOTH",
            "Cards",
            5,
            EVENT,
            "listener_paels_tooth_after_obtained",
            "candidates.len().min(PAELS_TOOTH_CARDS)",
            EVENT,
            "const PAELS_TOOTH_CARDS: usize = 5;",
            "吞噬最多5张合格牌，实际数量受候选数量限制。",
        ),
        (
            "HeftyTablet",
            "HEFTY_TABLET",
            "Cards",
            3,
            NEOW,
            "listener_hefty_tablet",
            "CardRarity::Rare,\n        HEFTY_TABLET_CARD_COUNT,",
            NEOW,
            "const HEFTY_TABLET_CARD_COUNT: usize = 3;",
            "稀有卡牌选择池的候选数量参数为3。",
        ),
        (
            "PhialHolster",
            "PHIAL_HOLSTER",
            "Potions",
            2,
            NEOW,
            "listener_phial_holster",
            "PHIAL_HOLSTER_POTION_COUNT,",
            NEOW,
            "const PHIAL_HOLSTER_POTION_COUNT: usize = 2;",
            "获取药水数量参数为2，与额外槽位数量分开。",
        ),
        (
            "SereTalon",
            "SERE_TALON",
            "Wishes",
            3,
            SHOP,
            "listener_sere_talon",
            "for _ in 0..SERE_TALON_WISHES {",
            SHOP,
            "const SERE_TALON_WISHES: usize = 3;",
            "生成Wish卡牌的循环次数为3；v111的代价分支不改变此数量。",
        ),
        (
            "SilverCrucible",
            "SILVER_CRUCIBLE",
            "Cards",
            3,
            SHOP,
            "listener_silver_crucible_modify_card_reward_options_late",
            "times_used >= SILVER_CRUCIBLE_CARD_REWARDS",
            SHOP,
            "const SILVER_CRUCIBLE_CARD_REWARDS: i32 = 3;",
            "升级前3次卡牌奖励，不是每次奖励里的牌数。",
        ),
        (
            "SealOfGold",
            "SEAL_OF_GOLD",
            "Energy",
            1,
            SHOP,
            "listener_seal_of_gold",
            "state.gain_energy(SEAL_OF_GOLD_ENERGY);",
            SHOP,
            "const SEAL_OF_GOLD_ENERGY: i32 = 1;",
            "支付金币成功时获得1点能量。",
        ),
        (
            "PaelsTears",
            "PAELS_TEARS",
            "Energy",
            2,
            CORE + "relic_effects/paels_tears.rs",
            "on_after_side_turn_start_paels_tears",
            "state.gain_energy(PAELS_TEARS_ENERGY);",
            HELPERS,
            "pub const PAELS_TEARS_ENERGY: i32 = 2;",
            "上回合剩余能量标记生效时给予2点能量。",
        ),
    )
    for (
        kind,
        entity,
        field,
        value,
        path,
        handler,
        use,
        const_path,
        definition,
        note,
    ) in constant_hooks:
        add(
            kind,
            entity,
            field,
            value,
            note,
            [*listener(path, kind, handler, use), statement(const_path, definition)],
            definition,
        )

    # 回合／战斗计数初始化及消耗：初始化 getter 不能单独证明机制。
    for kind, entity, value, handler, use in (
        ("EmberTea", "EMBER_TEA", 5, "listener_ember_tea", "relic.counter -= 1;"),
        (
            "BoneTea",
            "BONE_TEA",
            1,
            "listener_bone_tea_player_turn_start",
            "bone_tea_upgrade_hand(state)",
        ),
        (
            "SwordOfStone",
            "SWORD_OF_STONE",
            5,
            "listener_sword_of_stone",
            "relic.counter -= 1;",
        ),
    ):
        anchor = f"RelicKind::{kind} => {value},"
        sources = [
            *listener(EVENT, kind, handler, use),
            function(CORE + "relics.rs", "initial_counter", anchor),
        ]
        if kind == "BoneTea":
            sources.append(
                function(
                    EVENT, "bone_tea_upgrade_hand", "state.relics[idx].counter -= 1;"
                )
            )
        add(
            kind,
            entity,
            "Elites" if kind == "SwordOfStone" else "Combats",
            value,
            "初始有效计数；生产handler每次适用战斗消费一次，归零停用。BoneTea使用v111玩家回合开始分支。",
            sources,
            anchor,
        )

    # v111 HandDrill 转移到了破格挡 hook，不能引用被版本守卫禁用的旧 handler。
    anchor = "PowerKind::Vulnerable,\n        2,"
    add(
        "HandDrill",
        "HAND_DRILL",
        "VulnerablePower",
        2,
        "v111破格挡分派显式调用当前handler，拥有者或宠物打破非玩家格挡时施加2层易伤。",
        [
            function(
                HOOKS,
                "dispatch_after_block_broken",
                "after_block_broken_hand_drill_v0111(state, ctx);",
            ),
            function(HOOKS, "after_block_broken_hand_drill_v0111", anchor),
        ],
        anchor,
    )

    boot = listener(
        EVENT, "TheBoot", "listener_the_boot", "if amount > 0 && amount < 5 {"
    )
    add(
        "TheBoot",
        "THE_BOOT",
        "DamageThreshold",
        4,
        "整数伤害满足0<amount<5，故描述中的含端点上界为5-1=4。",
        boot,
        "amount < 5",
        "integer_strict_upper_bound_minus_one",
    )
    add(
        "TheBoot",
        "THE_BOOT",
        "DamageMinimum",
        5,
        "满足handler条件的伤害返回5；这是伤害下限。",
        boot,
        "\n        5\n",
    )

    pendulum_path = CORE + "relic_effects/pendulum.rs"
    pendulum = listener(
        pendulum_path, "Pendulum", "on_modify_hand_draw_pendulum", "current_draw + 1"
    )
    add(
        "Pendulum",
        "PENDULUM",
        "Cards",
        1,
        "v111抽牌数量修改的增量为1。",
        pendulum,
        "current_draw + 1",
    )
    definition = "const PENDULUM_TURNS: i32 = 3;"
    add(
        "Pendulum",
        "PENDULUM",
        "Turns",
        3,
        "v111抽牌前计数模3，达到阈值时增加抽牌。",
        [
            *pendulum,
            *listener(
                pendulum_path,
                "Pendulum",
                "on_before_hand_draw_pendulum",
                "% PENDULUM_TURNS",
            ),
            statement(pendulum_path, definition),
        ],
        definition,
    )

    # max-energy hook 是原生分派，不经 content 的 marker handler。
    energy_arm = (
        "crate::RelicKind::WhisperingEarring\n"
        "        | crate::RelicKind::SpikedGauntlets\n"
        "        | crate::RelicKind::BlessedAntler\n"
        "        | crate::RelicKind::Sozu\n"
        "        | crate::RelicKind::BloodSoakedRose\n"
        "        | crate::RelicKind::PhilosophersStone\n"
        "        | crate::RelicKind::Ectoplasm"
    )
    # 注释移除会留下空白行，用token序列核验整个共享match臂。
    energy_definition = function(HOOKS, "relic_modify_max_energy")
    actual_tokens = [t.text for t in scan_rust(energy_definition["quote"])]
    expected_arm = [
        t.text
        for t in scan_rust(
            energy_arm
            + " | crate::RelicKind::PrismaticGem | crate::RelicKind::VelvetChoker => 1,"
        )
    ]
    if not any(
        actual_tokens[i : i + len(expected_arm)] == expected_arm
        for i in range(len(actual_tokens))
    ):
        raise ValueError("最大能量共享match臂改变，必须重新核验所属遗物和值")
    energy_sources = [
        function(HOOKS, "modify_max_energy", "relic_modify_max_energy(state, relic)"),
        energy_definition,
    ]
    for kind, entity in (
        ("VelvetChoker", "VELVET_CHOKER"),
        ("PrismaticGem", "PRISMATIC_GEM"),
        ("WhisperingEarring", "WHISPERING_EARRING"),
    ):
        add(
            kind,
            entity,
            "Energy",
            1,
            "原生最大能量修改分派中，同一match臂返回1；对应每回合可用能量增加量。",
            energy_sources,
            "| crate::RelicKind::VelvetChoker => 1,",
        )
    add(
        "PumpkinCandle",
        "PUMPKIN_CANDLE",
        "Energy",
        1,
        "有效战斗计数大于零时，bool转整数给出最大能量增量1。",
        energy_sources,
        "crate::RelicKind::PumpkinCandle => i32::from(relic.counter > 0),",
        "bool_to_integer",
    )
    definition = "pub const PUMPKIN_CANDLE_KINDLE_AMOUNT: i32 = 5;"
    add(
        "PumpkinCandle",
        "PUMPKIN_CANDLE",
        "CombatCount",
        5,
        "获得／添火的有效战斗计数增量为5，战斗退出时消费一次。",
        [
            *listener(
                SHOP,
                "PumpkinCandle",
                "listener_pumpkin_candle",
                "sts2_core::runstate::PUMPKIN_CANDLE_KINDLE_AMOUNT;",
            ),
            statement(CORE + "runstate.rs", definition),
            statement(
                CONTENT + "run_callbacks.rs",
                "exit_combat: Some(crate::run_bridge::exit_combat),",
            ),
            block(
                CONTENT + "run_bridge.rs",
                "if rs.owns_active_relic(sts2_core::RelicId::PumpkinCandle) {",
                "*c = (*c - 1).max(0);",
            ),
        ],
        definition,
    )

    definition = "pub const WINGED_BOOTS_MAX_USES: u32 = 3;"
    add(
        "WingedBoots",
        "WINGED_BOOTS",
        "Rooms",
        3,
        "跨连线移动的初始使用上限为3；纯getter检验未耗尽次数且拥有遗物。",
        [
            statement(CORE + "runstate.rs", definition),
            function(
                CORE + "runstate.rs",
                "winged_boots_uses_remaining",
                "Self::WINGED_BOOTS_MAX_USES",
            ),
            function(
                CORE + "runstate.rs",
                "winged_boots_record_off_path",
                "saturating_add(1)",
            ),
        ],
        definition,
    )

    for kind, entity, field, value, handler, anchor, note in (
        (
            "NewLeaf",
            "NEW_LEAF",
            "Cards",
            1,
            "listener_new_leaf",
            "rs.offer_transform_cards_reward(1);",
            "变化目标数量为1。",
        ),
        (
            "PreciseScissors",
            "PRECISE_SCISSORS",
            "Cards",
            1,
            "listener_precise_scissors",
            "rs.remove_cards_from_deck(1);",
            "移除目标数量为1。",
        ),
        (
            "NeowsBones",
            "NEOWS_BONES",
            "Relics",
            2,
            "listener_neows_bones",
            ".take(2)",
            "v111有效遗物池中选取2件。",
        ),
    ):
        path = NEOW if kind == "NeowsBones" else SHOP
        add(
            kind,
            entity,
            field,
            value,
            note,
            listener(path, kind, handler, anchor),
            anchor,
        )
    definition = "const NEOWS_BONES_CURSES: usize = 1;"
    add(
        "NeowsBones",
        "NEOWS_BONES",
        "Curses",
        1,
        "获得时登记的后续诅咒数量为1，待遗物选择结束后消费。",
        [
            *listener(
                NEOW,
                "NeowsBones",
                "listener_neows_bones",
                "let curse_count = NEOWS_BONES_CURSES as u32;",
            ),
            statement(NEOW, definition),
        ],
        definition,
    )

    definition = "const FISHING_ROD_COMBATS: i32 = 3;"
    fishing_anchor = "if combats_seen % FISHING_ROD_COMBATS == 0 {"
    add(
        "FishingRod",
        "FISHING_ROD",
        "Combats",
        3,
        "战斗退出桥中仅普通战斗胜利累加计数，每3次升级牌组中的一张牌。",
        [
            statement(CONTENT + "run_bridge.rs", definition),
            statement(
                CONTENT + "run_callbacks.rs",
                "exit_combat: Some(crate::run_bridge::exit_combat),",
            ),
            block(
                CONTENT + "run_bridge.rs",
                "if combat.player_won\n        && rs.owns_active_relic(sts2_core::RelicId::FishingRod)\n        && !combat.is_elite\n        && !combat.is_boss",
                fishing_anchor,
            ),
        ],
        definition,
    )

    anchor = "i32::from(is_strike)"
    add(
        "FakeStrikeDummy",
        "FAKE_STRIKE_DUMMY",
        "ExtraDamage",
        1,
        "Strike标签判定为真时bool转整数返回1，作为伤害加法增量。",
        listener(EVENT, "FakeStrikeDummy", "listener_fake_strike_dummy", anchor),
        anchor,
        "bool_to_integer",
    )
    anchor = "i32::from(crate::relic_effects::helpers::player_owns_relic("
    add(
        "InfusedCore",
        "INFUSED_CORE",
        "ExtraDamage",
        1,
        "Lightning伤害计算加上lightning_orb_bonus；拥有遗物的bool转整数为1。",
        [
            function(
                CORE + "orbs.rs",
                "lightning_orb_bonus",
                "crate::RelicKind::InfusedCore,",
            ),
            statement(
                CORE + "orbs.rs",
                "let dmg = focus_scaled(8, focus) + lightning_orb_bonus(state);",
            ),
        ],
        anchor,
        "bool_to_integer",
    )

    definition = "pub(crate) const JOSS_PAPER_EXHAUST_THRESHOLD: i32 = 5;"
    add(
        "JossPaper",
        "JOSS_PAPER",
        "ExhaustAmount",
        5,
        "消耗handler累加计数后调用阈值函数，后者按每5张消耗抽牌并取模。",
        [
            *listener(
                CORE + "relic_effects/joss_paper.rs",
                "JossPaper",
                "on_after_card_exhausted_joss_paper",
                "joss_paper_draw_if_threshold_met(state);",
            ),
            function(
                CORE + "relic_effects/joss_paper.rs",
                "joss_paper_draw_if_threshold_met",
                "count / JOSS_PAPER_EXHAUST_THRESHOLD",
            ),
            statement(HELPERS, definition),
        ],
        definition,
    )
    anchor = "const CARDS: usize = 2;"
    add(
        "Kaleidoscope",
        "KALEIDOSCOPE",
        "Cards",
        2,
        "注册的获得handler调用roll_kaleidoscope_card_rewards，循环生成2份卡牌奖励。",
        [
            *listener(
                SHOP,
                "Kaleidoscope",
                "listener_kaleidoscope",
                "roll_kaleidoscope_card_rewards(rs, owner)",
            ),
            function(
                CONTENT + "cards/spec_index.rs",
                "roll_kaleidoscope_card_rewards",
                anchor,
            ),
        ],
        anchor,
    )
    anchor = "if count.is_multiple_of(2) {"
    add(
        "PaelsWing",
        "PAELS_WING",
        "Sacrifices",
        2,
        "献祭动作分派至拥有遗物检查后的handler，每2次献祭取出1件遗物。",
        [
            statement(
                CORE + "run_manager.rs",
                "(Phase::CardReward, RunAction::SacrificeCardReward) => self.do_card_reward_sacrifice(),",
            ),
            function(CORE + "run_manager.rs", "do_card_reward_sacrifice", anchor),
        ],
        anchor,
    )
    anchor = "sts2_core::GameVersion::V0_111_0 | sts2_core::GameVersion::V0_113_0 => 3,"
    add(
        "SealOfGold",
        "SEAL_OF_GOLD",
        "Gold",
        3,
        "支付handler调用版本函数，v111分支明确返回3，未采用v107常量。",
        [
            *listener(
                SHOP,
                "SealOfGold",
                "listener_seal_of_gold",
                "seal_of_gold_cost(state.game_version)",
            ),
            function(SHOP, "seal_of_gold_cost", anchor),
        ],
        anchor,
    )
    return result


def unresolved() -> list[Record]:
    """单独列出审计中仍无补充的字段，显示／实例字符串与游戏数值分开。"""
    audit = json.loads((ROOT / f"gamedb/{VERSION}/numeric_audit.json").read_text())
    if audit["version"] != VERSION:
        raise ValueError("缺口清单必须使用v0.111.0审计")
    known = overrides()
    result = []
    for category in ("relics", "potions"):
        for row in audit[category]:
            for check in row["checks"]:
                field = check["field"]
                if (
                    check["status"] != "unavailable"
                    or (category, row["id"], field) in known
                ):
                    continue
                presentation = field in {"energyPrefix", "singleStarIcon"}
                numeric = (
                    isinstance(check.get("database"), (int, float)) and not presentation
                )
                reason = (
                    "图标／渲染前缀，不作为游戏数值；未提供字符串替换。"
                    if presentation
                    else "依赖角色／实例或名称映射，未独立核验固定字符串。"
                )
                sources: list[Record] = []
                if row["id"] == "FOUL_POTION" and field == "Gold":
                    reason = "生产药水handler仅实现战斗伤害；商店金币效果未实现，不能用DB候选100补齐。"
                    path = CONTENT + "potions/dispatch/foul_potion.rs"
                    raw = (ROOT / path).read_bytes()
                    lines = production_rust(raw.decode()).splitlines()
                    start = next(
                        i
                        for i, line in enumerate(lines)
                        if "fn drink_foul_potion(" in line
                    )
                    sources = [
                        {
                            "path": path,
                            "start_line": start + 1,
                            "end_line": len(lines),
                            "quote": "\n".join(lines[start:]).strip(),
                            "sha256": hashlib.sha256(raw).hexdigest(),
                            "game_version": VERSION,
                        }
                    ]
                elif numeric:
                    reason = "未取得独立且绑定字段语义的v111生产定义证据。"
                result.append(
                    {
                        "category": category,
                        "id": row["id"],
                        "field": field,
                        "value_kind": "numeric"
                        if numeric
                        else "presentation"
                        if presentation
                        else "string",
                        "status": "unresolved",
                        "reason": reason,
                        "sources": sources,
                    }
                )
    return result
