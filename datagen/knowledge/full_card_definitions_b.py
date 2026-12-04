"""v111 卡牌 unavailable 后半分片的有限生产定义补充（不执行游戏）。

DB 仅枚举缺口与 sorted(ids)[80:]，绝不读取 database 候选值。
值来自逐项审阅的生产 handler／变量／版本分支；证据 quote 使用
production_rust 去注释与测试，保留原行号，SHA256 对应完整原文件。
这是静态定义证据，不声称编译验证或合法动作执行验证。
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
BASE = "third_party/spire-mentor/sts2-rs/crates/"
CORE = BASE + "sts2-core/src/"
CARDS = BASE + "sts2-content/src/cards/"
Key = tuple[str, str, bool]
Record = dict[str, Any]


@dataclass(frozen=True)
class Definition:
    """人工审阅的字段绑定；anchors 同时锁定变量分支与语义调用。"""

    entity: str
    field: str
    module: str
    base: int
    upgraded: int
    anchors: tuple[str, ...]
    note: str
    function: str = ""
    extra_functions: tuple[str, ...] = ()


# 每项是实际参数，非完整效果总量；变体顺序始终是基础、升级。
DEFINITIONS = (
    Definition(
        "NEOWS_FURY",
        "Cards",
        "colorless/neows_fury",
        2,
        3,
        (
            "let want: usize = if current_upgraded(state) { 3 } else { 2 };",
            "let num = want.min(free);",
            "sts2_core::ChoiceKind::AddFromDiscardToHand",
        ),
        "want 是弃牌回手选择上限，实际受空余手牌位与弃牌数量限制。",
    ),
    Definition(
        "NOXIOUS_FUMES",
        "PoisonPerTurn",
        "silent/noxious_fumes",
        2,
        3,
        (
            "let amt = if current_card_upgraded(state) { 3 } else { 2 };",
            "apply_power_to_player(state, PowerKind::NoxiousFumes, amt);",
        ),
        "NoxiousFumes 层数由回合开始 hook 原样作为 Poison 的 amount。",
    ),
    Definition(
        "NO_ESCAPE",
        "DoomThreshold",
        "necrobinder/no_escape",
        10,
        10,
        (
            "let doom_amt = resolving_preview(state, preview_no_escape, target);",
            "apply_power_to_enemy(state, t, PowerKind::Doom, doom_amt);",
        ),
        "preview 中 existing_doom / 10 的整数除数是门槛；升级只改变 base_amt。",
        extra_functions=("preview_no_escape",),
    ),
    Definition(
        "OBLIVION",
        "DoomPower",
        "necrobinder/oblivion",
        3,
        4,
        (
            "let amount = if current_card_upgraded(state) { 4 } else { 3 };",
            "apply_power_to_enemy(state, t, PowerKind::Oblivion, amount);",
        ),
        "DoomPower 模板参数先存入 Oblivion；hook 将快照量施加为 Doom。",
    ),
    Definition(
        "OBLIVION",
        "Doom",
        "necrobinder/oblivion",
        3,
        4,
        (
            "let amount = if current_card_upgraded(state) { 4 } else { 3 };",
            "apply_power_to_enemy(state, t, PowerKind::Oblivion, amount);",
        ),
        "Doom 是同一延迟 Doom 数量的模板别名。",
    ),
    Definition(
        "ONE_TWO_PUNCH",
        "Attacks",
        "ironclad/one_two_punch",
        1,
        2,
        (
            "let amount = if current_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_player(state, PowerKind::OneTwoPunch, amount);",
        ),
        "OneTwoPunch 的剩余攻击次数参数；不把它解释为单次攻击的总出牌次数。",
    ),
    Definition(
        "ORBIT",
        "Energy",
        "regent/orbit",
        1,
        1,
        ("apply_power_to_player(state, PowerKind::Orbit, 1);",),
        "Orbit 层数乘触发次数后传给 gain_energy；不是能量消耗触发门槛。",
    ),
    Definition(
        "OUTMANEUVER",
        "Energy",
        "colorless/outmaneuver",
        2,
        3,
        (
            "let amt = if current_upgraded(state) { 3 } else { 2 };",
            "apply_power_to_creature(state, player_uid, PowerKind::EnergyNextTurn, amt);",
        ),
        "下回合能量 power 的施加量。",
    ),
    Definition(
        "PACTS_END",
        "Cards",
        "ironclad/pacts_end",
        3,
        3,
        ("if state.player.exhaust.len() >= 3 {", "deal_damage_all_enemies"),
        "造成伤害的消耗堆张数下限；基础升级相同。",
    ),
    Definition(
        "PANACHE",
        "PanacheDamage",
        "colorless/panache_card",
        10,
        14,
        (
            "let damage = if current_upgraded(state) { 14 } else { 10 };",
            "apply_power_to_creature(state, uid, PowerKind::Panache, damage);",
        ),
        "Panache 的 amount 存储触发伤害，与 counter 的剩余张数区分。",
    ),
    Definition(
        "PANIC_BUTTON",
        "Turns",
        "colorless/panic_button",
        2,
        2,
        ("apply_power_to_creature(state, player_uid, PowerKind::NoBlock, 2);",),
        "NoBlock 持续回合计数参数；升级只改变格挡。",
    ),
    Definition(
        "PHOTON_CUT",
        "PutBack",
        "regent/photon_cut",
        1,
        1,
        ("state.open_put_back_from_hand();",),
        "回顶 helper 使用 PutBack min=max=1；升级改变抽牌量，不改变回顶数量。",
    ),
    Definition(
        "PURITY",
        "Cards",
        "colorless/purity",
        3,
        5,
        (
            "let cap = if current_upgraded(state) { PURITY_MAX_EXHAUST_UPGRADED } else { PURITY_MAX_EXHAUST };",
            "let max = u8::try_from(cap).unwrap_or(u8::MAX);",
            "sts2_core::ChoiceKind::ExhaustFromHand",
        ),
        "消耗手牌选择的最大数量，基础与升级引用不同的生产常量。",
    ),
    Definition(
        "PUTREFY",
        "Power",
        "necrobinder/putrefy",
        2,
        3,
        (
            "let amount = if current_card_upgraded(state) { 3 } else { 2 };",
            "apply_power_to_enemy(state, t, PowerKind::Weak, amount);",
            "apply_power_to_enemy(state, t, PowerKind::Vulnerable, amount);",
        ),
        "同一 amount 分别施加 Weak 与 Vulnerable，未将两者求和。",
    ),
    Definition(
        "PYRE",
        "Energy",
        "ironclad/pyre",
        1,
        2,
        (
            "let amount = if current_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_player(state, PowerKind::Pyre, amount);",
        ),
        "Pyre 的 amount 在 max-energy hook 中作为能量上限加法增量。",
    ),
    Definition(
        "QUADCAST",
        "Repeat",
        "defect/quadcast",
        4,
        4,
        ("orbs::evoke_front_n(state, 4);",),
        "前端同一个球的重复激发次数参数；升级只改变费用。",
    ),
    Definition(
        "RAGE",
        "Power",
        "ironclad/rage",
        3,
        5,
        (
            "let amount = if current_upgraded(state) { 5 } else { 3 };",
            "apply_power_to_player(state, PowerKind::Rage, amount);",
        ),
        "Rage power 的施加量。",
    ),
    Definition(
        "RAMPAGE",
        "Increase",
        "ironclad/rampage",
        5,
        10,
        (
            "let upgraded_increase = if crate::cards::v0111::is_v0111(state.game_version) { 10 } else { 9 };",
            "let increase = if current_upgraded(state) { upgraded_increase } else { 5 };",
            "set_card_var(state, uid, VarKey::RampageDamage, bonus + increase);",
        ),
        "v111 升级增量取10，旧版本9分支不生效；基础增量5。",
    ),
    Definition(
        "REFINE_BLADE",
        "Energy",
        "regent/refine_blade",
        1,
        1,
        ("apply_power_to_player(state, PowerKind::EnergyNextTurn, 1);",),
        "EnergyNextTurn 数量1，v111 的 forge 变更不影响该字段。",
    ),
    Definition(
        "RELAX",
        "Energy",
        "colorless/relax",
        2,
        3,
        (
            "let amount = if current_upgraded(state) { 3 } else { 2 };",
            "apply_power_to_creature(state, player_uid, PowerKind::EnergyNextTurn, amount);",
        ),
        "下回合能量的施加量；与同量的下回合抽牌分开绑定。",
    ),
    Definition(
        "RIGHT_HAND_HAND",
        "Energy",
        "necrobinder/right_hand_hand",
        2,
        2,
        (
            "sts2_core::cards::play_energy_value(played) < RIGHT_HAND_HAND_ENERGY_THRESHOLD",
        ),
        "从弃牌堆回手触发所需的能量消耗下限，升级不变。",
        function="right_hand_hand_late_effect",
    ),
    Definition(
        "ROLLING_BOULDER",
        "IncrementAmount",
        "colorless/rolling_boulder",
        5,
        5,
        ("apply_power_to_creature(state, uid, PowerKind::RollingBoulder, amount);",),
        "每回合增长量来自 hook 中 saturating_add(5)；与初始5／升级10的层数分开。",
    ),
    Definition(
        "RUPTURE",
        "StrengthPower",
        "ironclad/rupture",
        1,
        2,
        (
            "let amount = if current_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_player(state, PowerKind::Rupture, amount);",
        ),
        "Rupture 层数作为触发时给予的 Strength 数量，包含延迟应用路径。",
    ),
    Definition(
        "RUPTURE",
        "Strength",
        "ironclad/rupture",
        1,
        2,
        (
            "let amount = if current_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_player(state, PowerKind::Rupture, amount);",
        ),
        "Strength 是同一触发力量数量的模板别名。",
    ),
    Definition(
        "SACRIFICE",
        "CalculationExtra",
        "necrobinder/sacrifice",
        3,
        3,
        (
            "let block_gain = resolving_preview(state, preview_sacrifice, None);",
            "gain_block_player(state, block_gain);",
        ),
        "v111 preview 将存活 Osty 的 max_hp 乘3；这是系数，不是总格挡。",
        extra_functions=("preview_sacrifice",),
    ),
    Definition(
        "SCAVENGE",
        "Energy",
        "defect/scavenge",
        2,
        3,
        (
            "let upgraded = sts2_core::card_effects::resolving_card_upgraded(state);",
            "let energy = if upgraded { 3 } else { 2 };",
            "PowerKind::EnergyNextTurn, energy",
            "sts2_core::PostChoiceEffect::ApplyPlayerPower",
        ),
        "选择消耗后的 ApplyPlayerPower 使用同一个 energy；空手牌直接施加。",
    ),
    Definition(
        "SEANCE",
        "Cards",
        "necrobinder/seance",
        1,
        1,
        ("sts2_core::ChoiceKind::TransformDrawCardToSoul, options, 1, 1, false,",),
        "转化为 Soul 的选择 min=max=1，升级只改变费用。",
    ),
    Definition(
        "SEEKER_STRIKE",
        "Cards",
        "colorless/seeker_strike",
        3,
        3,
        (
            "let offered: SmallVec<[CardUid; 3]> = SmallVec::from_slice(&shuffled[..shuffled.len().min(3)]);",
        ),
        "候选抽牌堆子集的上限3，非最终加入手牌的数量；不保存牌序或RNG。",
    ),
    Definition(
        "SHADOWMELD",
        "Power",
        "silent/shadowmeld",
        1,
        1,
        ("apply_power_to_player(state, PowerKind::Shadowmeld, 1);",),
        "Shadowmeld 的施加层数；升级只改变费用。",
    ),
    Definition(
        "SHOCKWAVE",
        "Power",
        "colorless/shockwave",
        3,
        5,
        (
            "let amt = if current_upgraded(state) { 5 } else { 3 };",
            "apply_power_to_creature(state, uid, PowerKind::Weak, amt);",
            "apply_power_to_creature(state, uid, PowerKind::Vulnerable, amt);",
        ),
        "每个敌人分别获得的 Weak 与 Vulnerable 层数，不求和。",
    ),
    Definition(
        "SIDESTEP",
        "Energy",
        "silent/sidestep",
        1,
        2,
        (
            "let amt = if current_card_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_player(state, PowerKind::EnergyNextTurn, amt);",
        ),
        "v111 新卡的下回合能量施加量。",
    ),
    Definition(
        "SPIRIT_OF_ASH",
        "BlockOnExhaust",
        "necrobinder/spirit_of_ash",
        4,
        5,
        (
            "let amount = if current_card_upgraded(state) { 5 } else { 4 };",
            "apply_power_to_player(state, PowerKind::SpiritOfAsh, amount);",
        ),
        "模板沿用 BlockOnExhaust 名称，实际生产 hook 为打出 Ethereal 牌时加格挡。",
    ),
    Definition(
        "SPUR",
        "Heal",
        "necrobinder/spur",
        5,
        7,
        (
            "let upgraded = current_card_upgraded(state);",
            "let heal = if upgraded { 7 } else { 5 };",
            "state.creature_heal(osty, heal)",
        ),
        "Osty 治疗参数，实际治疗受最大生命限制；不与 summon 数量混用。",
    ),
    Definition(
        "STAMPEDE",
        "Power",
        "ironclad/stampede",
        1,
        1,
        ("apply_power_to_player(state, PowerKind::Stampede, 1);",),
        "Stampede 的施加量，升级只改变费用。",
    ),
    Definition(
        "SUNDER",
        "Energy",
        "defect/sunder",
        3,
        3,
        ("if killed { state.gain_energy(3); }",),
        "本次伤害报告击杀时获得的能量参数，非无条件能量收益。",
    ),
    Definition(
        "THE_BALL",
        "Increase",
        "colorless/the_ball",
        10,
        15,
        (
            "let increase = if current_upgraded(state) { 15 } else { 10 };",
            "card.base_damage = card.base_damage.saturating_add(increase);",
        ),
        "v111 每次打出后的卡牌基础伤害增长量。",
    ),
    Definition(
        "THE_SCYTHE",
        "Increase",
        "necrobinder/the_scythe",
        5,
        7,
        (
            "(true, false) => 5,",
            "(true, true) => 7,",
            "crate::cards::v0111::is_v0111(state.game_version), current_card_upgraded(state),",
            "card.base_damage = card.base_damage.saturating_add(increase);",
        ),
        "v111 分别取 match 的 (true,false)/(true,true)，不取旧版4／5。",
    ),
    Definition(
        "TORIC_TOUGHNESS",
        "Turns",
        "colorless/toric_toughness",
        2,
        2,
        (
            "apply_power_to_creature(state, uid, PowerKind::ToricToughness, TORIC_TOUGHNESS_TURNS);",
        ),
        "ToricToughness 的持续计数常量2，基础升级相同。",
    ),
    Definition(
        "UPPERCUT",
        "Power",
        "ironclad/uppercut",
        1,
        2,
        (
            "let amt = if current_upgraded(state) { 2 } else { 1 };",
            "apply_power_to_enemy(state, t, PowerKind::Weak, amt);",
            "apply_power_to_enemy(state, t, PowerKind::Vulnerable, amt);",
        ),
        "同一 amt 分别施加 Weak 与 Vulnerable。",
    ),
)


def _compact(code: str) -> str:
    return re.sub(r"\s+", " ", code).strip()


class _Sources:
    def __init__(self) -> None:
        self.files: dict[str, tuple[bytes, str]] = {}

    def code(self, path: str) -> str:
        if path not in self.files:
            raw = (ROOT / path).read_bytes()
            self.files[path] = raw, production_rust(raw.decode())
        return self.files[path][1]

    def lines(self, path: str, start: int, end: int, *anchors: str) -> Record:
        code = self.code(path)
        quote = "\n".join(code.splitlines()[start - 1 : end]).strip()
        if not quote or any(_compact(a) not in _compact(quote) for a in anchors):
            raise ValueError(f"生产语义证据改变：{path}:{start}-{end}: {anchors}")
        return {
            "path": path,
            "start_line": start,
            "end_line": end,
            "quote": quote,
            "sha256": hashlib.sha256(self.files[path][0]).hexdigest(),
            "game_version": VERSION,
            "quote_policy": "production_rust，移除注释和测试，保留原文件行号",
        }

    def span(self, path: str, start: int, end: int) -> Record:
        code = self.code(path)
        return self.lines(
            path, code.count("\n", 0, start) + 1, code.count("\n", 0, end - 1) + 1
        )

    def statement(self, path: str, needle: str) -> Record:
        code = self.code(path)
        if code.count(needle) != 1:
            raise ValueError(f"定义未唯一定位：{path}: {needle}")
        start = code.index(needle)
        return self.span(path, start, start + len(needle))

    def function(self, path: str, name: str) -> Record:
        code = self.code(path)
        matches = list(re.finditer(r"\bfn\s+" + re.escape(name) + r"\s*\(", code))
        if len(matches) != 1:
            raise ValueError(f"生产函数未唯一定位：{path}:{name}")
        start = matches[0].start()
        depth = 0
        for token in scan_rust(code[start:]):
            if token.kind != "code":
                continue
            if token.text == "{":
                depth += 1
            elif token.text == "}":
                depth -= 1
                if depth == 0:
                    return self.span(path, start, start + token.end)
        raise ValueError(f"生产函数未闭合：{path}:{name}")


def _gaps() -> list[Key]:
    audit = json.loads((ROOT / f"gamedb/{VERSION}/numeric_audit.json").read_text())
    if audit["version"] != VERSION:
        raise ValueError("必须使用v111审计清单")
    variants = audit["cards"]["variants"]
    ids = sorted(
        {
            row["id"]
            for row in variants
            if any(c["status"] == "unavailable" for c in row["checks"])
        }
    )[80:]
    return sorted(
        {
            (row["id"], c["field"], row["upgraded"])
            for row in variants
            if row["id"] in ids
            for c in row["checks"]
            if c["status"] == "unavailable"
        }
    )


def overrides() -> dict[Key, Record]:
    """返回仅后半分片、基础升级成对的静态参数；定位失败即报错。"""
    source = _Sources()
    gaps = set(_gaps())
    result: dict[Key, Record] = {}
    for definition in DEFINITIONS:
        d = definition
        pool, module = d.module.split("/")
        path = CARDS + d.module + ".rs"
        handler = "play_" + module
        function = d.function or handler
        body = source.function(path, function)
        if any(_compact(anchor) not in _compact(body["quote"]) for anchor in d.anchors):
            raise ValueError(f"字段语义绑定改变：{d.entity}.{d.field}")
        # 明确绑定 enum → module handler，不能靠文件名推断正在生效的函数。
        registry_path = CARDS + pool + "/mod.rs"
        pattern = (
            r"\(\s*CardId::(\w+),\s*"
            + re.escape(module + "::" + handler)
            + r"\s+as\s+PlayCardFn\s*,?\s*\)"
        )
        registrations = list(re.finditer(pattern, source.code(registry_path)))
        if len(registrations) != 1:
            raise ValueError(f"handler注册未唯一定位：{d.entity}")
        registration = registrations[0]
        enum = registration[1]
        identity = re.search(
            r"Self::" + enum + r' => "([A-Z0-9_]+)",',
            source.code(CORE + "card_ids_generated.rs"),
        )
        if identity is None or re.sub(r"_(CARD|STATUS)$", "", identity[1]) != d.entity:
            raise ValueError(f"卡牌实体绑定改变：{d.entity}:{enum}")
        sources = [
            source.span(registry_path, registration.start(), registration.end()),
            source.span(
                CORE + "card_ids_generated.rs", identity.start(), identity.end()
            ),
            source.function(CORE + "cards.rs", "card_model_entry"),
            body,
        ]
        if d.function:
            sources.append(source.function(path, handler))
        sources.extend(source.function(path, name) for name in d.extra_functions)
        sources.extend(_extra_sources(source, d))
        for upgraded, value in ((False, d.base), (True, d.upgraded)):
            key = d.entity, d.field, upgraded
            if key not in gaps or key in result:
                raise ValueError(f"重复或超出后半分片缺口：{key}")
            result[key] = {
                "value": value,
                "evidence_kind": "production_definition",
                "sources": sources,
                "validation_note": (
                    d.note
                    + (" 升级变体。" if upgraded else " 基础变体。")
                    + "仅生产静态定义核验；未编译或执行合法动作验证。"
                ),
            }
    return result


def _extra_sources(s: _Sources, d: Definition) -> list[Record]:
    path = CARDS + d.module + ".rs"
    hooks = CORE + "hooks.rs"
    if d.entity in {"RAMPAGE", "SACRIFICE", "THE_SCYTHE"}:
        out = [s.function(CARDS + "v0111.rs", "is_v0111")]
        if d.entity == "SACRIFICE":
            out.append(
                s.lines(
                    path,
                    45,
                    55,
                    "pet.max_hp",
                    "if crate::cards::v0111::is_v0111(state.game_version) { 3 } else { 2 }",
                )
            )
        return out
    if d.entity == "NO_ESCAPE":
        return [s.statement(path, "base_amt + 5 * (existing_doom / 10)")]
    if d.entity == "PURITY":
        return [
            s.statement(CARDS + "colorless/helpers.rs", a)
            for a in (
                "pub const PURITY_MAX_EXHAUST: i32 = 3;",
                "pub const PURITY_MAX_EXHAUST_UPGRADED: i32 = 5;",
            )
        ]
    if d.entity == "RIGHT_HAND_HAND":
        return [
            s.statement(path, "const RIGHT_HAND_HAND_ENERGY_THRESHOLD: i32 = 2;"),
            s.lines(
                CARDS + "necrobinder/mod.rs",
                346,
                355,
                "CardId::RightHandHand,",
                "right_hand_hand::right_hand_hand_late_effect as card_effects::LateEffectFn,",
                "card_effects::register_many_late_effects(LATE_EFFECTS);",
            ),
        ]
    if d.entity == "TORIC_TOUGHNESS":
        return [s.statement(path, "const TORIC_TOUGHNESS_TURNS: i32 = 2;")]
    if d.entity == "ONE_TWO_PUNCH":
        return [
            s.lines(
                hooks,
                5864,
                5881,
                "PowerKind::OneTwoPunch => {",
                "ctx.card_type != Some(crate::cards::CardType::Attack)",
            ),
            s.lines(
                hooks,
                5971,
                5989,
                "PowerKind::OneTwoPunch => {",
                "Effect::DecrementPowerAmount",
                "delta: -1,",
            ),
        ]
    if d.entity == "PANACHE":
        return [
            s.lines(
                hooks,
                16585,
                16629,
                "PowerKind::Panache => {",
                "Some(power) => (power.amount, power.counter),",
                "crate::damage::apply_damage(",
                "damage_amount,",
            )
        ]
    if d.entity == "NOXIOUS_FUMES":
        return [
            s.lines(
                hooks,
                9487,
                9534,
                "PowerKind::NoxiousFumes => {",
                "kind: PowerKind::Poison,",
                "amount: power.amount,",
            )
        ]
    if d.entity == "OBLIVION":
        return [
            s.lines(
                hooks,
                15239,
                15239,
                "PowerKind::Oblivion => p.counter = p.amount.max(1),",
            ),
            s.lines(
                hooks,
                17515,
                17550,
                "PowerKind::Oblivion",
                "let granted = p.counter;",
                "PowerKind::Doom,",
                "amount,",
            ),
        ]
    if d.entity == "ORBIT":
        return [
            s.lines(
                hooks,
                14016,
                14066,
                "PowerKind::Orbit",
                "energy_gain = energy_gain.saturating_add(p.amount.saturating_mul(fire));",
                "state.gain_energy(energy_gain);",
            )
        ]
    if d.entity == "PYRE":
        return [s.lines(hooks, 5722, 5727, "PowerKind::Pyre", "power.amount")]
    if d.entity == "PHOTON_CUT":
        return [s.function(CORE + "lib.rs", "open_put_back_from_hand")]
    if d.entity == "ROLLING_BOULDER":
        return [
            s.lines(
                CORE + "combat_loop.rs",
                1848,
                1868,
                "crate::PowerKind::RollingBoulder => {",
                "pow.amount = pow.amount.saturating_add(5);",
            )
        ]
    if d.entity == "RUPTURE":
        return [
            s.lines(
                hooks,
                11224,
                11269,
                "PowerKind::Rupture",
                "let amount = state.player_power_amount(PowerKind::Rupture);",
                "PowerKind::Strength,",
            )
        ]
    if d.entity == "SPIRIT_OF_ASH":
        return [
            s.lines(
                hooks,
                15100,
                15102,
                "PowerKind::SpiritOfAsh if card_is_ethereal => {",
                "total_block = total_block.saturating_add(amount);",
            )
        ]
    return []


_UNRESOLVED_REASONS = {
    "NORMALITY": "已定位core/lib.rs的normality_cap_reached，但尚未补齐合法性与模板字段的独立证据链。",
    "PALE_BLUE_DOT": "CardPlay是触发门槛，不能把handler施加的1／2层误当该字段；本批未收口门槛。",
    "RADIATE": "Stars描述计数的比例关系，handler读取本回合总星数；尚未证明该模板字段是系数还是门槛。",
    "ROYALTIES": "已定位royalties_card.rs和run_bridge胜利奖励，尚未完整绑定奖励helper；暂不收录。",
    "SHADOW_STEP": "Cards与丢弃整手及ShadowStep施加层数的对应关系未独立证实，不用层数猜张数。",
    "SHAME": "Frail经apply_curse_debuff_with_skip施加；尚未完整引用helper的固定数量定义。",
    "SLOTH": "已定位knowledge_demon_curse_power的SlothStatus分支，尚未绑定实际选择应用路径。",
    "SPOILS_MAP": "play_spoils_map是空handler，金币属于局外任务逻辑；本批未取得生效的金币定义链。",
    "TANK": "DamageIncrease／DamageDecrease需绑定v111乘法枚举及百分比模板语义，不能用施加层数1代替。",
    "THE_BOMB": "已定位the_bomb_card的amount／counter，但尚未完整绑定倒计时和伤害消费hook。",
    "VOID": "已定位on-draw的saturating_sub(1)，尚未独立绑定该回调完整调用路径。",
    "WASTE_AWAY": "已定位knowledge_demon_curse_power的WasteAway分支，尚未绑定实际选择应用路径。",
}


def unresolved() -> list[Record]:
    """逐变体列出后半分片剩余字段；不回填DB候选值。"""
    known = overrides()
    return [
        {
            "id": entity,
            "field": field,
            "upgraded": upgraded,
            "status": "unresolved",
            "sources": [],
            "reason": _UNRESOLVED_REASONS.get(
                entity, "未取得字段语义对应的v111生产定义证据。"
            ),
        }
        for entity, field, upgraded in _gaps()
        if (entity, field, upgraded) not in known
    ]
