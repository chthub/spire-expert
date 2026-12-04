"""第一批卡牌 unavailable ID 排序前80项的静态生产定义补充。

仅读取 v0.111.0 生效的生产源码，不写 data、不运行游戏或模型。键为
(id, field, upgraded)。值是定义参数；条件成立与否、实际执行结果不在此推断。
未取得独立字段语义证据的项由 unresolved() 单列。DB 只用于缺口枚举。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagen.knowledge.source import production_rust, scan_rust

ROOT = Path(__file__).resolve().parents[2]
VERSION = "v0.111.0"
CRATES = "third_party/spire-mentor/sts2-rs/crates/"
CONTENT = CRATES + "sts2-content/src/cards/"
CORE = CRATES + "sts2-core/src/"
Key = tuple[str, str, bool]
Record = dict[str, Any]
SCOPE_IDS = (
    "ACCELERANT",
    "AUTOMATION",
    "BAD_LUCK",
    "BANSHEES_CRY",
    "BEAT_DOWN",
    "BECKON",
    "BELIEVE_IN_YOU",
    "BLAZE",
    "BLUR",
    "BORROWED_TIME",
    "BUBBLE_BUBBLE",
    "BURST",
    "CACOPHONY",
    "CHARGE",
    "CHARGE_BATTERY",
    "CHILD_OF_THE_STARS",
    "CLAW",
    "COLOSSUS",
    "CONCOCT",
    "CONSTELLATION",
    "CONVERGENCE",
    "COORDINATE",
    "CORROSIVE_WAVE",
    "CORRUPTION",
    "CREATIVE_AI",
    "DANSE_MACABRE",
    "DEATHS_DOOR",
    "DEBT",
    "DECISIONS_DECISIONS",
    "DELAY",
    "DEMESNE",
    "DEMON_FORM",
    "DIRGE",
    "DISINTEGRATION",
    "DOMINATE",
    "DOUBT",
    "DOWSING",
    "DRAIN_POWER",
    "DREDGE",
    "DRUM_OF_BATTLE",
    "DUAL_WIELD",
    "ECHO_FORM",
    "EQUILIBRIUM",
    "EXPOSE",
    "FADE",
    "FASTEN",
    "FEED",
    "FEEL_NO_PAIN",
    "FLAME_BARRIER",
    "FRIENDSHIP",
    "FTL",
    "FURNACE",
    "GENESIS",
    "GENETIC_ALGORITHM",
    "GLIMMER",
    "GLITTERSTREAM",
    "GO_FOR_THE_EYES",
    "GUILTY",
    "HAND_OF_GREED",
    "HAUNT",
    "HEAVENLY_DRILL",
    "HEGEMONY",
    "HIDDEN_DAGGERS",
    "HIDDEN_GEM",
    "IMITATION_LEARNING",
    "INVOKE",
    "JACKPOT",
    "KINGLY_PUNCH",
    "KNOCKOUT_BLOW",
    "LANTERN_KEY",
    "LOOP",
    "MAD_SCIENCE",
    "MAKE_IT_SO",
    "MAUL",
    "MELANCHOLY",
    "METAMORPHOSIS",
    "MIMIC",
    "MIND_ROT",
    "MONARCHS_GAZE",
    "MONOLOGUE",
)


@dataclass(frozen=True)
class Definition:
    entity: str
    fields: str
    module: str
    values: tuple[int, int]
    anchors: tuple[str, ...]
    note: str
    power_kind: str = ""
    handler: str = ""
    extra: tuple[tuple[str, str], ...] = ()


def _branch(
    entity: str,
    fields: str,
    module: str,
    base: int,
    upgraded: int,
    variable: str,
    predicate: str,
    effect: str,
    power: str = "",
    *,
    handler: str = "",
    declaration: str = "let",
    note: str = "",
    extra: tuple[tuple[str, str], ...] = (),
) -> Definition:
    anchor = (
        f"{declaration} {variable} = if {predicate} {{ {upgraded} }} else {{ {base} }};"
    )
    return Definition(
        entity,
        fields,
        module,
        (base, upgraded),
        (anchor, effect),
        note or "按当前结算牌的升级布尔选择基础／升级定义参数。",
        power,
        handler,
        extra,
    )


def _fixed(
    entity: str,
    fields: str,
    module: str,
    value: int,
    effect: str,
    power: str = "",
    *,
    note: str = "",
    handler: str = "",
    extra: tuple[tuple[str, str], ...] = (),
) -> Definition:
    return Definition(
        entity,
        fields,
        module,
        (value, value),
        (effect,),
        note or "此字段在基础／升级两种牌面中使用同一个生产literal。",
        power,
        handler,
        extra,
    )


# 每条明确绑定当前handler的变量赋值和真实效果参数；不按DB候选数字搜索源码。
DEFINITIONS = (
    _branch(
        "ACCELERANT",
        "Accelerant",
        "silent/accelerant",
        1,
        2,
        "amount",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Accelerant, amount);",
        "Accelerant",
    ),
    _fixed(
        "BLUR",
        "Blur",
        "silent/blur",
        1,
        "apply_power_to_player(state, PowerKind::Blur, 1);",
        "Blur",
    ),
    _branch(
        "BURST",
        "Skills",
        "silent/burst",
        1,
        2,
        "amount",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Burst, amount);",
        "Burst",
    ),
    _branch(
        "BEAT_DOWN",
        "Cards",
        "colorless/beat_down",
        3,
        4,
        "take",
        "current_upgraded(state)",
        "shuffled.into_iter().take(take).collect()",
        note="随机自动打出攻击牌的数量上限，非本次实际打出数量。",
    ),
    _branch(
        "BELIEVE_IN_YOU",
        "Energy",
        "colorless/believe_in_you",
        2,
        3,
        "energy",
        "current_upgraded(state)",
        "sts2_core::coop::with_card_target(state, |state| state.gain_energy(energy));",
        note="给指定队友的能量参数；不声称单人对局已触发。",
    ),
    _branch(
        "BLAZE",
        "StrengthPower Strength",
        "ironclad/blaze",
        5,
        7,
        "amount",
        "card_effects::resolving_card_upgraded(state)",
        "sts2_core::coop::apply_power_to_card_target(state, PowerKind::Strength, amount);",
        "Strength",
    ),
    _fixed(
        "BORROWED_TIME",
        "ExtraCost",
        "necrobinder/borrowed_time",
        1,
        "apply_power_to_player(state, PowerKind::BorrowedTime, 1);",
        "BorrowedTime",
        extra=(
            (
                CORE + "hooks.rs",
                "PowerKind::BorrowedTime => { if power.amount > 0 { Some(CardCostMod::Add(power.amount)) } else { None } }",
            ),
        ),
        note="BorrowedTime的amount直接作为CardCostMod::Add，费用增量为1。",
    ),
    _branch(
        "BUBBLE_BUBBLE",
        "PoisonPower Poison",
        "silent/bubble_bubble",
        9,
        12,
        "poison_amt",
        "current_card_upgraded(state)",
        "apply_power_to_enemy(state, t, PowerKind::Poison, poison_amt);",
        "Poison",
        note="目标已有中毒时的施加参数；不推断当前目标是否满足条件。",
    ),
    _branch(
        "CHILD_OF_THE_STARS",
        "BlockForStars",
        "regent/child_of_the_stars",
        2,
        3,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::ChildOfTheStars, amt);",
        "ChildOfTheStars",
    ),
    _branch(
        "CLAW",
        "Increase",
        "defect/claw",
        2,
        3,
        "increase",
        "current_card_upgraded(state)",
        "c.base_damage = c.base_damage.saturating_add(increase);",
        note="handler对CardId::Claw实例增加的伤害参数。",
    ),
    _fixed(
        "COLOSSUS",
        "Colossus",
        "ironclad/colossus",
        1,
        "apply_power_to_player(state, PowerKind::Colossus, 1);",
        "Colossus",
    ),
    _branch(
        "CONCOCT",
        "ConcoctPower Concoct",
        "silent/concoct_card",
        3,
        4,
        "amount",
        "current_card_upgraded(state)",
        "sts2_core::coop::apply_power_to_card_target(state, PowerKind::Concoct, amount);",
        "Concoct",
        handler="play_concoct",
    ),
    _fixed(
        "CONSTELLATION",
        "Cards",
        "regent/constellation",
        1,
        "let _ = sts2_core::cards::draw_via_state(state, 1);",
        note="在队友目标作用域中抽1张牌；无目标时不推断效果发生。",
    ),
    _fixed(
        "CONSTELLATION",
        "Energy",
        "regent/constellation",
        1,
        "state.gain_energy(1);",
        note="队友目标作用域内的能量增加参数。",
    ),
    _fixed(
        "CONVERGENCE",
        "Energy",
        "regent/convergence",
        1,
        "apply_power_to_player(state, PowerKind::EnergyNextTurn, 1);",
        "EnergyNextTurn",
    ),
    _branch(
        "CONVERGENCE",
        "Stars",
        "regent/convergence",
        1,
        2,
        "stars",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::StarNextTurn, stars);",
        "StarNextTurn",
    ),
    _branch(
        "COORDINATE",
        "StrengthPower Strength",
        "colorless/coordinate_card",
        5,
        8,
        "amount",
        "current_upgraded(state)",
        "sts2_core::coop::apply_power_to_card_target(state, PowerKind::Strength, amount);",
        "Strength",
        handler="play_coordinate_card",
    ),
    _branch(
        "CORROSIVE_WAVE",
        "CorrosiveWave",
        "silent/corrosive_wave",
        2,
        3,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::CorrosiveWave, amt);",
        "CorrosiveWave",
    ),
    _fixed(
        "CORRUPTION",
        "Power",
        "ironclad/corruption",
        1,
        "apply_power_to_player(state, PowerKind::Corruption, 1);",
        "Corruption",
    ),
    _fixed(
        "CREATIVE_AI",
        "CreativeAi",
        "defect/creative_ai",
        1,
        "apply_power_to_player(state, PowerKind::CreativeAi, 1);",
        "CreativeAi",
    ),
    _fixed(
        "CHARGE_BATTERY",
        "Energy",
        "defect/charge_battery",
        1,
        "apply_power_to_player(state, PowerKind::EnergyNextTurn, 1);",
        "EnergyNextTurn",
    ),
    _fixed(
        "DEATHS_DOOR",
        "Repeat",
        "necrobinder/deaths_door",
        2,
        "if state.combat_log.doom_applied_by_player_this_turn { block_gains += 2; }",
        note="施加灾厄条件成立时额外获得格挡2次，不把总次数3误当此字段。",
    ),
    _branch(
        "DELAY",
        "Energy",
        "necrobinder/delay",
        1,
        2,
        "energy",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::EnergyNextTurn, energy);",
        "EnergyNextTurn",
    ),
    _fixed(
        "DEMESNE",
        "Cards",
        "necrobinder/demesne",
        1,
        "apply_power_to_player(state, PowerKind::Demesne, 1);",
        "Demesne",
        extra=(
            (
                CORE + "hooks.rs",
                "PowerKind::Demesne if owner_of_listener(state, listener) == Some(CreatureRef::Player) => { power.amount }",
            ),
        ),
        note="modify_hand_draw中Demesne返回amount；本牌施加1。",
    ),
    _fixed(
        "DEMESNE",
        "Energy",
        "necrobinder/demesne",
        1,
        "apply_power_to_player(state, PowerKind::Demesne, 1);",
        "Demesne",
        extra=(
            (
                CORE + "hooks.rs",
                "PowerKind::Demesne if owner_of_listener(state, listener) == Some(CreatureRef::Player) => { power.amount }",
            ),
        ),
        note="modify_max_energy中Demesne返回amount；本牌施加1。",
    ),
    _branch(
        "DIRGE",
        "Summon",
        "necrobinder/dirge",
        3,
        4,
        "summon",
        "upgraded",
        "state.summon_osty(summon);",
        note="每次X循环召唤参数为3／4，不是累计召唤量。",
    ),
    _fixed(
        "DOMINATE",
        "StrengthPerVulnerable",
        "ironclad/dominate",
        1,
        "apply_power_to_player(state, PowerKind::Strength, vuln);",
        "Strength",
        note="enemy_vulnerable所得层数直接传给Strength，逐层增量系数为1。",
    ),
    _branch(
        "DRAIN_POWER",
        "Cards",
        "necrobinder/drain_power",
        2,
        3,
        "count",
        "current_card_upgraded(state)",
        "for uid in upgradable.into_iter().take(count)",
        note="弃牌堆随机升级数量上限。",
    ),
    _fixed(
        "DREDGE",
        "Cards",
        "necrobinder/dredge",
        3,
        "let cards_var: usize = 3;",
        note="Cards选择上限3，实际数量还受手牌空位与弃牌堆数量限制。",
    ),
    _fixed(
        "ECHO_FORM",
        "EchoForm",
        "defect/echo_form",
        1,
        "apply_power_to_player(state, PowerKind::EchoForm, 1);",
        "EchoForm",
    ),
    _fixed(
        "EQUILIBRIUM",
        "Equilibrium",
        "colorless/equilibrium",
        1,
        "apply_power_to_creature(state, uid, PowerKind::RetainHand, 1);",
        "RetainHand",
        note="Equilibrium模板辅助字段对应实际RetainHand能力施加量1。",
    ),
    _branch(
        "EXPOSE",
        "Power",
        "silent/expose",
        2,
        3,
        "vuln",
        "current_card_upgraded(state)",
        "apply_power_to_enemy(state, t, PowerKind::Vulnerable, vuln);",
        "Vulnerable",
    ),
    _branch(
        "FADE",
        "DexterityPower Dexterity",
        "silent/fade_card",
        6,
        9,
        "amount",
        "current_card_upgraded(state)",
        "sts2_core::coop::apply_power_to_card_target(state, PowerKind::Dexterity, amount);",
        "Dexterity",
        handler="play_fade",
    ),
    _branch(
        "FEED",
        "MaxHp",
        "ironclad/feed",
        3,
        4,
        "amt",
        "current_upgraded(state)",
        "state.creature_gain_max_hp(player_uid, amt)",
        note="Fatal条件通过且击杀时的最大生命增量参数。",
    ),
    _branch(
        "FEEL_NO_PAIN",
        "Power",
        "ironclad/feel_no_pain",
        3,
        4,
        "amount",
        "current_upgraded(state)",
        "apply_power_to_player(state, PowerKind::FeelNoPain, amount);",
        "FeelNoPain",
    ),
    _branch(
        "FLAME_BARRIER",
        "DamageBack",
        "ironclad/flame_barrier",
        4,
        6,
        "damage_back",
        "current_upgraded(state)",
        "apply_power_to_player(state, PowerKind::FlameBarrier, damage_back);",
        "FlameBarrier",
    ),
    _fixed(
        "FRIENDSHIP",
        "Energy",
        "necrobinder/friendship",
        1,
        "apply_power_to_player(state, PowerKind::Friendship, 1);",
        "Friendship",
        extra=(
            (
                CORE + "hooks.rs",
                "PowerKind::Friendship if owner_of_listener(state, listener) == Some(CreatureRef::Player) => { power.amount }",
            ),
        ),
        note="Friendship在原生最大能量hook中返回amount，本牌为1。",
    ),
    _branch(
        "FTL",
        "PlayMax",
        "defect/ftl",
        3,
        4,
        "play_max",
        "current_card_upgraded(state)",
        "state.count_player_cards_played_this_turn(None) < play_max",
        note="抽牌条件的已打出牌数严格上界参数。",
    ),
    _branch(
        "FURNACE",
        "Forge",
        "regent/furnace",
        5,
        7,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Furnace, amt);",
        "Furnace",
    ),
    _branch(
        "GENESIS",
        "StarsPerTurn",
        "regent/genesis",
        2,
        3,
        "amount",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Genesis, amount);",
        "Genesis",
    ),
    _branch(
        "GENETIC_ALGORITHM",
        "Increase",
        "defect/genetic_algorithm",
        3,
        4,
        "increase: i32",
        "current_card_upgraded(state)",
        "card.base_block = card.base_block.saturating_add(increase);",
        note="此牌实例的基础格挡永久增长参数。",
    ),
    _branch(
        "GLITTERSTREAM",
        "BlockNextTurn",
        "regent/glitterstream",
        5,
        7,
        "bnt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::BlockNextTurn, bnt_modified);",
        "BlockNextTurn",
        note="5／7是下一回合格挡基础参数；先经modify_player_block_move修正，不声称实得格挡固定。",
    ),
    _branch(
        "GO_FOR_THE_EYES",
        "WeakPower Weak",
        "defect/go_for_the_eyes",
        1,
        2,
        "weak",
        "current_card_upgraded(state)",
        "apply_power_to_enemy(state, t, PowerKind::Weak, weak);",
        "Weak",
        note="敌人有攻击意图时的Weak施加参数，不猜测目标当前意图。",
    ),
    _fixed(
        "HEAVENLY_DRILL",
        "Energy",
        "regent/heavenly_drill",
        4,
        "if x >= 4 { x = x.saturating_mul(2); }",
        note="X加倍的能量阈值为4，非能量获得量。",
    ),
    _branch(
        "HEGEMONY",
        "Energy",
        "regent/hegemony",
        2,
        3,
        "energy",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::EnergyNextTurn, energy);",
        "EnergyNextTurn",
    ),
    _fixed(
        "HIDDEN_DAGGERS",
        "Cards",
        "silent/hidden_daggers",
        2,
        "let discard_count = original.len().min(2);",
        note="弃牌数量上限2；与同handler生成Shiv数量分别绑定。",
    ),
    _branch(
        "IMITATION_LEARNING",
        "ImitationLearningPower ImitationLearning",
        "defect/imitation_learning_card",
        2,
        3,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::ImitationLearning, amt)",
        "ImitationLearning",
        handler="play_imitation_learning",
        note="指定另一玩家的ImitationLearning参数；不声称单人目标存在。",
    ),
    _branch(
        "INVOKE",
        "Summon",
        "necrobinder/invoke",
        2,
        3,
        "summon",
        "upgraded",
        "apply_power_to_player(state, PowerKind::SummonNextTurn, summon);",
        "SummonNextTurn",
    ),
    _branch(
        "INVOKE",
        "Energy",
        "necrobinder/invoke",
        2,
        3,
        "energy",
        "upgraded",
        "apply_power_to_player(state, PowerKind::EnergyNextTurn, energy);",
        "EnergyNextTurn",
    ),
    _fixed(
        "JACKPOT",
        "Cards",
        "colorless/jackpot",
        3,
        "for _ in 0..3 {",
        note="生成池可用时的生成次数参数3，不推断当前角色池中的具体结果。",
    ),
    _fixed(
        "KNOCKOUT_BLOW",
        "Stars",
        "regent/knockout_blow",
        5,
        "gain_stars(state, 5);",
        note="击杀条件成立时获得的星星参数。",
    ),
    _branch(
        "LOOP",
        "Loop",
        "defect/loop",
        1,
        2,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Loop, amt);",
        "Loop",
    ),
    _fixed(
        "MAKE_IT_SO",
        "Cards",
        "regent/make_it_so",
        3,
        "card.set_combat_var(sts2_core::cards::VarKey::MakeItSoInterval, 3);",
        note="本牌MakeItSoInterval的初始定义3；不覆盖已被改变的战斗实例变量。",
    ),
    _branch(
        "METAMORPHOSIS",
        "Cards",
        "colorless/metamorphosis",
        3,
        5,
        "count",
        "current_upgraded(state)",
        "create_character_cards_into_arena(state, character, count, Some(sts2_core::cards::CardType::Attack), false,)",
        note="生成攻击牌的数量参数，不推断当前角色或具体随机结果。",
    ),
    _fixed(
        "MONARCHS_GAZE",
        "StrengthLoss",
        "regent/monarchs_gaze_card",
        1,
        "apply_power_to_player(state, PowerKind::MonarchsGaze, 1);",
        "MonarchsGaze",
        handler="play_monarchs_gaze_card",
    ),
    _fixed(
        "MONOLOGUE",
        "Power",
        "regent/monologue_card",
        1,
        "apply_power_to_player(state, PowerKind::Monologue, 1);",
        "Monologue",
        handler="play_monologue_card",
    ),
    _fixed(
        "AUTOMATION",
        "Energy",
        "colorless/automation",
        1,
        "apply_power_to_creature(state, uid, PowerKind::Automation, 1);",
        "Automation",
        note="Automation的施加amount为1，抽牌监听达到阈值后gain_energy(instance_amount)。",
    ),
    _branch(
        "CACOPHONY",
        "Damage",
        "necrobinder/cacophony_card",
        66,
        99,
        "amt",
        "current_card_upgraded(state)",
        "apply_power_to_player(state, PowerKind::Cacophony, amt);",
        "Cacophony",
        handler="play_cacophony",
    ),
    _fixed(
        "CACOPHONY",
        "Cards",
        "necrobinder/cacophony_card",
        33,
        "apply_power_to_player(state, PowerKind::Cacophony, amt);",
        "Cacophony",
        handler="play_cacophony",
        note="Cacophony抽牌监听中的局部CACOPHONY_CARDS常量为33，与施加的伤害amount分开。",
    ),
    _fixed(
        "CHARGE",
        "Cards",
        "regent/charge",
        2,
        "sts2_core::ChoiceKind::TransformDrawCardsToMinionDiveBomb, options, 2, 2, false,",
        note="抽牌堆变化目标选择的min_select和max_select均为2；候选不足时按现有数量执行。",
    ),
    Definition(
        "FASTEN",
        "ExtraBlock",
        "colorless/fasten",
        (4, 6),
        ("PowerKind::Fasten, if current_upgraded(state) { 6 } else { 4 },",),
        "实际Fasten能力施加参数为4／6。",
        "Fasten",
    ),
    Definition(
        "HAND_OF_GREED",
        "Gold",
        "colorless/hand_of_greed",
        (20, 25),
        (
            "let gold = if current_upgraded(state) { HAND_OF_GREED_GOLD + 5 } else { HAND_OF_GREED_GOLD };",
            "gain_gold_in_combat(state, gold)",
        ),
        "Fatal且击杀时金币基础20，升级加5。",
        extra=(
            (
                CONTENT + "colorless/helpers.rs",
                "pub const HAND_OF_GREED_GOLD: i32 = 20;",
            ),
        ),
    ),
    Definition(
        "HIDDEN_GEM",
        "Replay",
        "colorless/hidden_gem",
        (2, 3),
        (
            "let replays = if current_upgraded(state) { HIDDEN_GEM_REPLAY_UPGRADED } else { HIDDEN_GEM_REPLAY };",
            "state.cards[idx].base_replay_count.saturating_add(replays)",
        ),
        "目标牌重放增量基础2／升级3，候选选择不影响此定义参数。",
        extra=(
            (CONTENT + "colorless/helpers.rs", "pub const HIDDEN_GEM_REPLAY: i32 = 2;"),
            (
                CONTENT + "colorless/helpers.rs",
                "pub const HIDDEN_GEM_REPLAY_UPGRADED: i32 = 3;",
            ),
        ),
    ),
    Definition(
        "DEMON_FORM",
        "StrengthPower Strength",
        "ironclad/demon_form",
        (3, 4),
        (
            "let base = if crate::cards::v0111::is_v0111(state.game_version) { 3 } else { 2 };",
            "let amt = if current_upgraded(state) { base + 1 } else { base };",
            "apply_power_to_player(state, PowerKind::DemonForm, amt);",
        ),
        "v111版本分支基础3，升级+1；DemonForm回合监听将amount施加为Strength。",
        "DemonForm",
    ),
    Definition(
        "HAUNT",
        "HpLoss",
        "necrobinder/haunt",
        (7, 9),
        (
            "let base = if crate::cards::v0111::is_v0111(state.game_version) { 7 } else { 6 };",
            "let amount = if current_card_upgraded(state) { base + 2 } else { base };",
            "apply_power_to_player(state, PowerKind::Haunt, amount);",
        ),
        "v111版本分支的Haunt参数基础7，升级+2；不推断是否打出Soul。",
        "Haunt",
    ),
    Definition(
        "MAUL",
        "Increase",
        "colorless/maul",
        (2, 3),
        (
            "let base: i32 = if crate::cards::v0111::is_v0111(state.game_version) { 2 } else { 1 };",
            "let increase: i32 = if current_upgraded(state) { base + 1 } else { base };",
            "card.base_damage = card.base_damage.saturating_add(increase);",
        ),
        "v111明确使用基础增量2，升级+1，应用于同名牌伤害。",
    ),
    _fixed(
        "DECISIONS_DECISIONS",
        "Repeat",
        "regent/decisions_decisions",
        3,
        "state.open_auto_play_skill_from_hand();",
        note="后续技能选择helper的decisions_repeat_run调用固定传入3；不拿抽牌量冒充重放次数。",
    ),
    _fixed(
        "GLIMMER",
        "PutBack",
        "regent/glimmer",
        1,
        "state.open_put_back_from_hand();",
        note="后续放回选择helper明确min_select=max_select=1。",
    ),
)


class _Sources:
    """每次接口调用独立的只读源码缓存；行号保留，注释／测试不作为证据。"""

    def __init__(self) -> None:
        self.files: dict[str, tuple[bytes, str]] = {}
        self.tokens: dict[str, list[Any]] = {}

    def code(self, path: str) -> str:
        if path not in self.files:
            raw = (ROOT / path).read_bytes()
            self.files[path] = raw, production_rust(raw.decode())
        return self.files[path][1]

    def quote(self, path: str, start: int, end: int) -> Record:
        text = self.code(path)
        first, last = text.count("\n", 0, start) + 1, text.count("\n", 0, end - 1) + 1
        return {
            "path": path,
            "start_line": first,
            "end_line": last,
            "quote": "\n".join(text.splitlines()[first - 1 : last]).strip(),
            "sha256": hashlib.sha256(self.files[path][0]).hexdigest(),
            "game_version": VERSION,
            "quote_policy": "production_rust，原文件闭区间，移除注释和测试",
        }

    def fragment(
        self, path: str, needle: str, *, occurrence: int | None = None
    ) -> Record:
        text = self.code(path)
        tokens = self.tokens.setdefault(path, [])
        if not tokens:
            tokens.extend(scan_rust(text))
        wanted = [t.text for t in scan_rust(needle)]
        actual = [t.text for t in tokens]
        matches = [
            i
            for i in range(len(actual) - len(wanted) + 1)
            if actual[i : i + len(wanted)] == wanted
        ]
        if (occurrence is None and len(matches) != 1) or not matches:
            raise ValueError(f"生产片段未唯一定位：{path}: {needle}")
        i = matches[0 if occurrence is None else occurrence]
        return self.quote(path, tokens[i].start, tokens[i + len(wanted) - 1].end)

    def braced(self, path: str, start: int) -> Record:
        text = self.code(path)
        depth, opened = 0, False
        for token in scan_rust(text[start:]):
            if token.kind != "code":
                continue
            if token.text == "{":
                opened, depth = True, depth + 1
            elif token.text == "}":
                depth -= 1
                if opened and depth == 0:
                    return self.quote(path, start, start + token.end)
        raise ValueError(f"生产定义未闭合：{path}:{start}")

    def arm(self, path: str, power: str) -> Record:
        text = self.code(path)
        matches = list(
            re.finditer(
                r"\bPowerKind::" + re.escape(power) + r"\s*(?:if is_soul\s*)?=>\s*\{",
                text,
            )
        )
        if len(matches) != 1:
            raise ValueError(f"原生PowerKind分支未唯一定位：{path}:{power}")
        return self.braced(path, matches[0].start())

    def function(self, path: str, name: str) -> Record:
        text = self.code(path)
        matches = list(re.finditer(r"\bfn " + re.escape(name) + r"\s*\(", text))
        if len(matches) != 1:
            raise ValueError(f"生产函数未唯一定位：{path}:{name}")
        return self.braced(path, matches[0].start())

    def handler(self, definition: Definition) -> list[Record]:
        character, module = definition.module.split("/")
        name = definition.handler or "play_" + module
        path = CONTENT + definition.module + ".rs"
        registry_path = CONTENT + character + "/mod.rs"
        registry = self.code(registry_path)
        pattern = (
            r"\(\s*CardId::(\w+)\s*,\s*(?:r#)?"
            + re.escape(module + "::" + name)
            + r"\s+as\s+PlayCardFn\s*,?\s*\)"
        )
        matches = list(re.finditer(pattern, registry))
        if len(matches) != 1:
            raise ValueError(f"卡牌真实注册handler未唯一定位：{definition.entity}")
        match = matches[0]
        body = self.function(path, name)
        body_tokens = [t.text for t in scan_rust(body["quote"])]
        for anchor in definition.anchors:
            wanted = [t.text for t in scan_rust(anchor)]
            if not any(
                body_tokens[i : i + len(wanted)] == wanted
                for i in range(len(body_tokens))
            ):
                raise ValueError(f"卡牌字段语义锚点改变：{definition.entity}: {anchor}")
        if (
            definition.power_kind
            and "PowerKind::" + definition.power_kind not in body["quote"]
        ):
            raise ValueError(f"实际PowerKind不符：{definition.entity}")
        return [self.quote(registry_path, match.start(), match.end()), body]


def overrides() -> dict[Key, Record]:
    """静态参数补充，两变体均绑定真实注册handler和源码分支。"""
    source = _Sources()
    result: dict[Key, Record] = {}
    for definition in DEFINITIONS:
        if definition.entity not in SCOPE_IDS:
            raise ValueError("越过前80项分工边界")
        sources = source.handler(definition)
        if definition.entity in {"DEMON_FORM", "HAUNT", "MAUL"}:
            sources.append(source.function(CONTENT + "v0111.rs", "is_v0111"))
        native = {
            "AUTOMATION": ("lib.rs", "Automation"),
            "CACOPHONY": ("lib.rs", "Cacophony"),
            "DEMON_FORM": ("hooks.rs", "DemonForm"),
            "FURNACE": ("hooks.rs", "Furnace"),
            "GENESIS": ("hooks.rs", "Genesis"),
            "HAUNT": ("hooks.rs", "Haunt"),
        }.get(definition.entity)
        if native:
            arm = source.arm(CORE + native[0], native[1])
            expected_native = {
                "AUTOMATION": "self.gain_energy(instance_amount)",
                "CACOPHONY": "const CACOPHONY_CARDS: i32 = 33;"
                if definition.fields == "Cards"
                else "self.cacophony_hit(instance_amount)",
                "DEMON_FORM": "kind: PowerKind::Strength, amount: power.amount,",
                "FURNACE": "Effect::Forge { forger, amount: power.amount, }",
                "GENESIS": "Effect::GainStars { amount: power.amount, }",
                "HAUNT": "target, amount, ValueProps::UNBLOCKABLE.union(ValueProps::UNPOWERED)",
            }[definition.entity]
            expected_tokens = [t.text for t in scan_rust(expected_native)]
            actual_tokens = [t.text for t in scan_rust(arm["quote"])]
            if not any(
                actual_tokens[i : i + len(expected_tokens)] == expected_tokens
                for i in range(len(actual_tokens))
            ):
                raise ValueError(f"延迟效果字段映射已变化：{definition.entity}")
            sources.append(arm)
        if definition.entity in {"DECISIONS_DECISIONS", "GLIMMER"}:
            name = (
                "open_auto_play_skill_from_hand"
                if definition.entity == "DECISIONS_DECISIONS"
                else "open_put_back_from_hand"
            )
            helper = source.function(CORE + "lib.rs", name)
            expected = (
                "decisions_repeat_run(self, uid, 3)"
                if definition.entity == "DECISIONS_DECISIONS"
                else "ChoiceKind::PutBack, options, 1, 1, false"
            )
            wanted = [t.text for t in scan_rust(expected)]
            actual = [t.text for t in scan_rust(helper["quote"])]
            if not any(
                actual[i : i + len(wanted)] == wanted for i in range(len(actual))
            ):
                raise ValueError("后续选择helper参数已改变")
            sources.append(helper)
        for path, needle in definition.extra:
            # Demesne的抽牌／最大能量两个hook使用相同臂；各自附对应闭区间。
            occurrence = None
            if definition.entity == "DEMESNE":
                occurrence = 0 if definition.fields == "Cards" else 1
            sources.append(source.fragment(path, needle, occurrence=occurrence))
        for field in definition.fields.split():
            for upgraded in (False, True):
                key = (definition.entity, field, upgraded)
                if key in result:
                    raise ValueError(f"重复字段：{key}")
                result[key] = {
                    "value": definition.values[int(upgraded)],
                    "evidence_kind": "production_definition",
                    "value_kind": "numeric",
                    "sources": sources,
                    "validation_note": definition.note,
                    "game_version": VERSION,
                    "upgraded": upgraded,
                    "power_kind": definition.power_kind or None,
                    "value_anchors": list(definition.anchors),
                    "validation_scope": "静态定义参数；不声称执行、条件满足或目标存在",
                }
    return result


def unresolved() -> list[Record]:
    """只报告同一审计排序前80个ID内、仍缺独立静态证据的字段／变体。"""
    audit = json.loads((ROOT / f"gamedb/{VERSION}/numeric_audit.json").read_text())
    if audit["version"] != VERSION:
        raise ValueError("仅接受v0.111.0审计")
    variants = audit["cards"]["variants"]
    scope = sorted(
        {
            r["id"]
            for r in variants
            if any(c["status"] == "unavailable" for c in r["checks"])
        }
    )[:80]
    if tuple(scope) != SCOPE_IDS:
        raise ValueError("前80个ID清单已变化，必须重新核验分工边界")
    known = overrides()
    result = []
    for row in variants:
        if row["id"] not in SCOPE_IDS:
            continue
        for check in row["checks"]:
            key = (row["id"], check["field"], row["upgraded"])
            if check["status"] != "unavailable" or key in known:
                continue
            reason = (
                "未在本次限时审阅内建立字段到v111生产handler／监听器的完整静态证据链。"
            )
            if row["id"] == "MAD_SCIENCE":
                reason = (
                    "依赖实例mode／rider；未把未确定条件下的分支值当成无条件牌面参数。"
                )
            elif row["id"] == "DOWSING":
                reason = "当前审计handler为NotImplemented；未找到独立生产定义，保持unresolved。"
            result.append(
                {
                    "id": row["id"],
                    "field": check["field"],
                    "upgraded": row["upgraded"],
                    "status": "unresolved",
                    "reason": reason,
                }
            )
    return result
