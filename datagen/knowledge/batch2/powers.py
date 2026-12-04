"""机制知识第二批：18个能力状态样例，CPU真实引擎复核，不落盘。

公开接口 generate()。仅 fixture 通过 wire 设置能力/资源和重排原生完整牌实例；
通过 SpireEnv 建局、debug_enter_combat 注入状态、env.step 推进所有动作。
不伪造牌面，不调用模型，不把源码命中冒充已支持的机制。
"""

from __future__ import annotations

import json
from typing import Any

import sts2_rs as _engine

from datagen.knowledge.combo.turn_support import canonical, preserved_card
from sim.env import SpireEnv

from . import power_catalog, power_full, power_sources

ENGINE: Any = _engine
Record = dict[str, Any]
VERSION = power_sources.VERSION

# 效果、层数、持续/衰减、关键边界分别出题；中文规则以本版生产执行为准。
RULES: dict[str, tuple[str, str, str, str]] = {
    "AFTERIMAGE": (
        "你每打出一张牌，在该牌结算后获得格挡。",
        "层数是每张牌获得的格挡数值；多次施加会相加。",
        "层数不会随回合自然减少，持续到战斗结束或被移除。",
        "按打牌前已有的层数结算，新打出的余像不会为自身提供新层数的格挡；此格挡不受敏捷和脆弱影响。",
    ),
    "DEMON_FORM": (
        "在拥有者每个回合开始时给予拥有者力量。",
        "层数是每次增加的力量数值；再次施加会增加每回合收益。",
        "恶魔形态自身不会自然衰减，之前获得的力量也不会由它收回。",
        "施加当下不立刻发放力量，须等到拥有者下一个回合开始；对方回合开始不触发。",
    ),
    "NOXIOUS_FUMES": (
        "在你的回合开始时，给每个存活敌人施加中毒。",
        "层数是每次向每个敌人增加的中毒层数；多份毒雾相加。",
        "毒雾自身不随回合衰减，中毒的伤害和递减另行结算。",
        "回合开始时，毒雾向每个存活敌人增加等于其层数的中毒；这次施加本身不造成攻击伤害。",
    ),
    "INFINITE_BLADES": (
        "在你的回合抽牌前生成小刀并加入手牌。",
        "层数是每次生成的小刀张数；多次施加会相加。",
        "每个自己的回合都会生成，自身层数不自然减少。",
        "生成先于常规抽牌；每张小刀为新生成的牌，仍受手牌容量限制，不能把生成数当作额外抽牌数。",
    ),
    "FEEL_NO_PAIN": (
        "每有一张牌被消耗，你就获得格挡。",
        "层数是每次消耗一张牌所获得的格挡点数；多次施加会相加。",
        "每次消耗均可触发，自身不因触发而减少层数。",
        "无论主动消耗还是虚无导致的消耗都会触发；格挡不受敏捷和脆弱影响。",
    ),
    "DARK_EMBRACE": (
        "每有一张牌被消耗，你就按层数抽牌。",
        "层数是每张被消耗的牌带来的抽牌张数；多份效果相加。",
        "自身不自然衰减，每次消耗均可继续触发。",
        "普通消耗立即抽牌；虚无消耗先计数，在己方回合结束时批量抽取层数乘消耗张数，随后清空计数；无法抽牌仍能阻止这些抽牌。",
    ),
    "JUGGERNAUT": (
        "每次你实际获得正数格挡时，对一个随机存活敌人造成伤害。",
        "层数是每次触发的伤害，不是格挡数量的倍率；多次施加会相加。",
        "自身不随触发或回合自然减少。",
        "一次获得很多格挡也只触发一次；零格挡不触发，伤害不受力量、虚弱和易伤的常规攻击修正。",
    ),
    "FLAME_BARRIER": (
        "拥有者每次受到攻击时，在该段伤害结算后对攻击者造成反击伤害。",
        "层数是每次反击的伤害值；多次施加相加。",
        "在对方回合结束时移除，玩家在己方回合获得后可覆盖紧接着的敌方回合。",
        "完全格挡的攻击也能触发；多段攻击逐段触发，反击本身不再次触发同类攻击反伤。",
    ),
    "VIGOR": (
        "增强拥有者下一条实际执行的攻击指令。",
        "层数作为额外伤害加在每段基础伤害上；多次获得的活力相加。",
        "攻击开始时锁定已有数值，攻击指令结束后消费该次锁定的活力；跨回合不会自行衰减。",
        "多段攻击的每段都获得加成；技能牌不消费，奥斯提发动的攻击不会消费玩家的活力，没有实际攻击指令的攻击牌也不消费。",
    ),
    "BUFFER": (
        "阻止拥有者本来会受到的一次正数生命损失。",
        "层数代表可阻止的次数；多次施加增加次数。",
        "每实际阻止一次生命损失减少一层，归零后移除；不按回合自然衰减。",
        "先结算格挡及更早的生命损失修正，结果已经为零就不消费缓冲；多段攻击可能逐段消费。",
    ),
    "BARRICADE": (
        "阻止拥有者在回合开始时清空格挡。",
        "只需存在便生效，增加数值不会把保留格挡翻倍。",
        "自身不按回合自然衰减，持续到战斗结束或被移除。",
        "只阻止清空格挡，不阻止敌方攻击正常消耗格挡，也不会恢复已经损失的格挡。",
    ),
    "BLUR": (
        "阻止拥有者在接下来的回合开始时清空格挡。",
        "层数表示还可持续多少个自己的回合开始；再次获得会延长持续时间。",
        "每到拥有者回合开始，先完成保留格挡，再减少一层，零层移除。",
        "不会在对方回合开始时减少；攻击仍能正常消耗你保留的格挡。",
    ),
    "RITUAL": (
        "在拥有者回合结束时给予拥有者力量。",
        "层数是每次增加的力量数值；再次施加会叠加数值。",
        "仪式自身不会随触发递减，力量不断累积。",
        "敌人新获得仪式时会跳过第一次己方回合结束的收益，再次到己方回合结束才增加力量；玩家获得时没有这次延迟。",
    ),
    "PLATING": (
        "在拥有者回合结束前按当前层数获得格挡。",
        "层数是格挡点数；多次施加相加。",
        "单人战斗中，玩家从下个自己的回合开始起每次减少一层，额外回合也减少；敌人从第二轮起每个己方回合减少一层，回合结束按减少后的层数获得格挡。",
        "敌人首轮在玩家回合开始也获得覆甲格挡；此格挡不受敏捷或脆弱影响。若沉睡即将结束并移除覆甲，该次不会再获得格挡。",
    ),
    "CURL_UP": (
        "拥有者被来自卡牌的攻击命中后，待整张牌结算完成再获得格挡。",
        "层数是本次蜷身获得的格挡数值，不是可触发次数。",
        "获得格挡后立即移除蜷身，因此每份能力只触发一次。",
        "攻击完全被已有格挡吸收也会触发；同一张多段攻击的后续段不会被新蜷身格挡吸收，格挡不受敏捷和脆弱影响。",
    ),
    "REGEN": (
        "在拥有者回合结束前恢复生命。",
        "层数是本次恢复的生命数值；多次施加会相加。",
        "每次先按当前层数回复生命，再减少一层，归零后移除。",
        "本版本回复发生在回合结束的手牌效果及弃牌之前；回复不超过生命上限，已死亡的拥有者不触发。",
    ),
    "ENRAGE": (
        "玩家每打出一张技能牌，拥有激怒的存活敌人就在该牌结束后获得力量。",
        "层数是每张技能牌给予敌人的力量数值；多份激怒可相加。",
        "激怒不会因触发或换回合减少；已获得的力量保留。",
        "攻击牌和能力牌不会触发；力量给携带激怒的敌人，不给打牌的玩家。",
    ),
    "THORNS": (
        "拥有者受到攻击时，在该段伤害结算前对攻击者造成反击伤害。",
        "层数是每次反击的伤害，多次施加相加。",
        "不因反击减少层数，也不会在回合结束自动移除。",
        "攻击完全被格挡仍会反击，多段攻击逐段触发；通常不响应无加成的效果伤害，本版本万向斩的溅射有额外的反击例外。",
    ),
}
IDS = tuple(RULES)

# 同实体的易混时序/单位作为干扰项，避免用无关规则让答案显而易见。
DISTRACTORS: dict[str, tuple[str, str, str]] = {
    "AFTERIMAGE": (
        "新打出的余像先增加层数，然后按增加后的层数为自身提供格挡；敏捷和脆弱不影响它。",
        "使用打牌前的层数，每张牌之后获得格挡，但敏捷与脆弱仍会修改该格挡。",
        "使用打牌前的层数，每张攻击牌之后获得格挡，技能与能力牌不会触发。",
    ),
    "DEMON_FORM": (
        "施加当下立刻获得一次力量，此后仅在敌方回合开始时再次触发。",
        "施加当下不获得力量，之后在拥有者每次回合结束时增加力量。",
        "下个己方回合开始时增加力量，随后恶魔形态减少一层直至消失。",
    ),
    "NOXIOUS_FUMES": (
        "己方回合开始只对最前方存活敌人中毒，其余敌人不受影响。",
        "每次触发直接造成等于层数的无视格挡伤害，不增加敌人的中毒。",
        "每次触发向全部存活敌人中毒，然后毒雾自身减少一层。",
    ),
    "INFINITE_BLADES": (
        "生成小刀在常规抽牌之后进行；手牌满时先抽到的牌优先占据位置。",
        "每层只使常规抽牌增加一张，抽到的牌被替换为小刀。",
        "每个己方回合抽牌前生成小刀，然后无尽刀刃减少一层。",
    ),
    "FEEL_NO_PAIN": (
        "只有主动消耗牌才获得格挡，虚无引起的消耗不触发。",
        "任何消耗都会获得格挡，但格挡先加敏捷再受到脆弱影响。",
        "任何消耗都会获得格挡，每次触发后无惧疼痛减少一层。",
    ),
    "DARK_EMBRACE": (
        "普通消耗和虚无消耗都在消耗当下立即抽牌，不会延迟。",
        "虚无消耗先累计张数，在下次己方回合抽牌结束后追加抽牌。",
        "虚无消耗虽延迟到回合结束，但此次抽牌不受无法抽牌限制。",
    ),
    "JUGGERNAUT": (
        "一次获得十点格挡会触发十次，每点格挡单独选择目标。",
        "一次获得十点格挡只触发一次，但伤害会受到力量及虚弱修正。",
        "零格挡也视为一次获得格挡，因此每张格挡为零的牌同样触发一次。",
    ),
    "FLAME_BARRIER": (
        "只有攻击造成实际生命损失才反击，完全格挡不触发。",
        "多段攻击只在整条攻击指令结束时反击一次，之后减少一层。",
        "每段攻击都会反击，玩家获得的火焰屏障在本次玩家回合结束立即移除。",
    ),
    "VIGOR": (
        "多段攻击只有第一段获得加成，后续段在活力已消费后按基础伤害结算。",
        "每张攻击类型的牌都会消费玩家活力，即使它没有发起攻击或由奥斯提发起攻击。",
        "多段攻击每段获得加成，但活力在己方回合结束清除，不能跨回合保留。",
    ),
    "BUFFER": (
        "先消费缓冲抵消伤害，再结算格挡；完全格挡的攻击也会减少一层缓冲。",
        "一层缓冲保护整张攻击牌，因此多段攻击最多减少一层缓冲。",
        "格挡后正数生命损失会消费缓冲，但缓冲在每个己方回合开始还会自然减少一层。",
    ),
    "BARRICADE": (
        "保留回合开始的格挡，同时每次受到攻击后自动恢复被消耗的格挡。",
        "每个己方回合开始先保留格挡，再减少一层壁垒，零层移除。",
        "层数越高保留量越大，两层壁垒会把回合开始的剩余格挡翻倍。",
    ),
    "BLUR": (
        "任意一方回合开始都减少一层，因此一层残影会在敌方行动前消失。",
        "先减少层数再决定是否保留格挡，因此一层残影不能保护下个回合。",
        "回合开始保留格挡，但此后受到攻击的损失会在回合结束自动补回。",
    ),
    "RITUAL": (
        "敌人与玩家新获得仪式都立刻在同次己方回合结束获得力量，没有首次延迟。",
        "敌人与玩家都在新获得仪式后跳过第一次己方回合结束，下次才获得力量。",
        "敌人首次延迟后每回合获得力量，同时每次触发仪式都会减少一层。",
    ),
    "PLATING": (
        "玩家与敌人都在首轮减少一层，回合结束按减少后的层数获得格挡。",
        "覆甲格挡先加敏捷再乘脆弱，玩家与敌人均遵守这个修正次序。",
        "玩家每个常规回合开始减少一层，但额外回合不会减少覆甲。",
    ),
    "CURL_UP": (
        "第一次命中后立刻获得格挡，同一张牌的其余段会被这份新格挡吸收。",
        "只在受到正数生命损失后触发，攻击完全被格挡时不会消耗蜷身。",
        "整张攻击牌结束后获得格挡，然后只减少一层蜷身，可按剩余层数多次触发。",
    ),
    "REGEN": (
        "先把层数减少一层，再按剩余层数回复生命；生命已满则不减少。",
        "先回复再减少一层，回复发生在回合结束的手牌效果与弃牌全部结束之后。",
        "先回复再减少一层，发生在回合结束前，但本次能恢复至生命上限以上。",
    ),
    "ENRAGE": (
        "每张技能牌结束后，激怒把力量给予打牌的玩家，敌人不获得力量。",
        "每张技能牌结束后敌人获得力量，随后激怒减少一层。",
        "玩家打出任意牌都会让敌人获得力量，攻击牌与能力牌也触发。",
    ),
    "THORNS": (
        "只有受到攻击后实际损失生命才反击，完全格挡不会触发。",
        "多段攻击在整张牌结算后只反击一次，荆棘不会自然减少。",
        "多段攻击逐段反击，但对方回合结束时荆棘会和火焰屏障一样被移除。",
    ),
}


def _power(row: Record, ident: str) -> int:
    return sum(p["amount"] for p in row["powers"] if p["name"] == ident)


def _summary(wire: Record) -> Record:
    return {
        "player": {
            k: wire["player"][k] for k in ("hp", "max_hp", "block", "energy", "powers")
        },
        "enemies": [
            {k: e[k] for k in ("kind", "hp", "max_hp", "block", "powers", "intents")}
            for e in wire["encounter"]
        ],
        "piles": {
            k: [c["id"] for c in wire["deck"][k]]
            for k in ("hand", "draw_pile", "discard_pile", "exhaust_pile")
        },
        "turn": wire["turn"],
    }


def _enter_combat(state: Any, seed: int) -> SpireEnv:
    """显式独立战斗夹具；整局拥有者与执行入口仍为 SpireEnv。"""
    if seed < 20 or state.game_version != VERSION:
        raise ValueError("能力夹具必须使用种子>=20及v0.111.0")
    env = SpireEnv().reset(
        seed,
        character="Ironclad",
        ascension=0,
        game_version=VERSION,
        neow_start=False,
        mode="agent",
    )
    assert env.rm is not None
    env.rm.debug_enter_combat(state, "monster")
    if not env.in_combat or env.game_version != VERSION:
        raise ValueError("SpireEnv战斗夹具入口或版本不符")
    return env


def _wire(env: SpireEnv) -> Record:
    state = env.combat_state()
    if state is None:
        raise ValueError("能力夹具已离开战斗，不能继续计算标签")
    return ENGINE.state_to_dict(state)


def fixture(
    ident: str,
    amount: int,
    hand: list[str],
    seed: int,
    *,
    owner: str = "player",
    block: int = 0,
    enemy_block: int = 0,
    extras: dict[str, int] | None = None,
    energy: int = 3,
) -> tuple[SpireEnv, Record]:
    """固定能力状态夹具；原生造牌并保留实例，交给SpireEnv持有和推进。"""
    if seed < 20 or amount < 1 or len(hand) > 10:
        raise ValueError("训练/闭卷夹具须使用种子>=20，正层数，至多十张手牌")
    config = {
        "seed": seed,
        "character": "Ironclad",
        "deck": hand + ["ANGER"] * 20,
        "hp": 700,
        "max_hp": 1000,
        "relics": [],
        "potions": [],
        "encounter": "NIBBITS_WEAK",
        "monsters": ["LOUSE_PROGENITOR" if ident == "CURL_UP" else "NIBBIT"],
        "ascension": 0,
        "game_version": VERSION,
    }
    native = ENGINE.build_scenario_state(**config)
    wire = ENGINE.state_to_dict(native)
    cards = [c for pile in wire["deck"].values() for c in pile]
    originals = sorted(json.dumps(preserved_card(c), sort_keys=True) for c in cards)
    arranged = []
    for token in hand:
        index = next(
            i
            for i, card in enumerate(cards)
            if canonical(card["id"]) == canonical(token)
        )
        arranged.append(cards.pop(index))
    wire["deck"] = {
        "hand": arranged,
        "draw_pile": cards,
        "discard_pile": [],
        "exhaust_pile": [],
    }
    wire["player"]["energy"] = energy
    wire["player"]["block"] = block
    enemy = wire["encounter"][0]
    enemy["hp"] = enemy["max_hp"] = 5000
    enemy["block"] = enemy_block
    target = wire["player"] if owner == "player" else enemy
    target["powers"] = [p for p in target["powers"] if p["name"] != ident] + [
        {"name": ident, "amount": amount, "counter": 0}
    ]
    for key, value in (extras or {}).items():
        wire["player"]["powers"].append({"name": key, "amount": value, "counter": 0})
    state = ENGINE.state_from_dict(wire)
    rebuilt = ENGINE.state_to_dict(state)
    copies = sorted(
        json.dumps(preserved_card(c), sort_keys=True)
        for pile in rebuilt["deck"].values()
        for c in pile
    )
    if originals != copies or state.game_version != VERSION:
        raise ValueError("夹具重排改变了原生牌实例或执行版本")
    if (
        _power(
            rebuilt["player"] if owner == "player" else rebuilt["encounter"][0], ident
        )
        != amount
    ):
        raise ValueError("wire恢复后能力层数不一致")
    env = _enter_combat(state, seed)
    if _summary(_wire(env)) != _summary(rebuilt):
        raise ValueError("SpireEnv注入改变了夹具状态")
    return env, {
        "config": config,
        "environment": "sim.env.SpireEnv",
        "fixture_entry": "SpireEnv.reset → RunManager.debug_enter_combat",
        "environment_reset": {
            "seed": seed,
            "game_version": VERSION,
            "neow_start": False,
            "mode": "agent",
        },
        "owner": owner,
        "amount": amount,
        "initial_block": block,
        "enemy_block": enemy_block,
        "extra_powers": extras or {},
        "energy": energy,
        "preserved_native_cards": True,
        "identity_normalization": "复用preserved_card，仅忽略身份编号、动态预览与已有虚无flags的冗余镜像，其余实例字段完整保留",
        "before": _summary(rebuilt),
    }


def _apply(state: SpireEnv, card: str | None, log: list[Record]) -> None:
    wire = _wire(state)
    if card is None:
        candidates = [a for a in state.legal_actions() if a["action"] == "end_turn"]
    else:
        index = next(
            i
            for i, c in enumerate(wire["deck"]["hand"])
            if canonical(c["id"]) == canonical(card)
        )
        candidates = [
            a
            for a in state.legal_actions()
            if a["action"] == "play_card" and a["hand_idx"] == index
        ]
    if len(candidates) != 1:
        raise ValueError(f"夹具没有唯一合法动作：{card}: {candidates}")
    state.step(candidates[0])
    combat = state.combat_state()
    if combat is None:
        raise ValueError("能力样例意外结束战斗")
    if combat.pending_choice() is not None:
        raise ValueError("能力样例出现未登记的选择分支")
    log.append(
        {
            "action": candidates[0],
            "card": card,
            "execution_entry": "SpireEnv.step",
            "after": _summary(_wire(state)),
        }
    )


def run_case(
    ident: str, amount: int, count: int, seed: int, *, exam: bool = False
) -> Record:
    """答案来自真实动作后读数；另用已审阅源码对应的算式逐条断言。"""
    a, n = amount, count
    checks: list[Record] = []

    def verify(label: str, actual: Any, expected_value: Any) -> None:
        passed = actual == expected_value
        checks.append(
            {
                "label": label,
                "actual": actual,
                "expected": expected_value,
                "passed": passed,
            }
        )
        if not passed:
            raise ValueError(
                f"真实执行断言失败：{ident}/{label}: {actual} != {expected_value}"
            )

    owner = (
        "enemy"
        if ident in {"BUFFER", "RITUAL", "CURL_UP", "ENRAGE", "THORNS"}
        else "player"
    )
    hand: list[str] = []
    block = 0
    extras: dict[str, int] = {}
    if ident == "AFTERIMAGE":
        hand = ["STRIKE_IRONCLAD"] * n
        extras = {"DEXTERITY": 7, "FRAIL": 2}
    elif ident in {"FEEL_NO_PAIN", "DARK_EMBRACE", "THORNS"}:
        hand = ["SHIV"] * n
        if ident == "FEEL_NO_PAIN":
            extras = {"DEXTERITY": 7, "FRAIL": 2}
    elif ident in {"JUGGERNAUT", "ENRAGE"}:
        hand = ["DEFEND_IRONCLAD"] * n
    elif ident in {"VIGOR", "CURL_UP"}:
        hand = ["WHIRLWIND"]
    elif ident == "BUFFER":
        hand = ["SHIV"] * (a + n)
    elif ident in {"BARRICADE", "BLUR"}:
        block = 40 + n
    elif ident in {"REGEN", "FLAME_BARRIER"}:
        block = 100
        if ident == "REGEN":
            extras = {"BARRICADE": 1}
    state, evidence = fixture(
        ident,
        a,
        hand,
        seed,
        owner=owner,
        block=block,
        extras=extras,
        energy=n if ident in {"VIGOR", "CURL_UP"} else 3,
    )
    before = _wire(state)
    steps: list[Record] = []
    if hand:
        for card in hand:
            _apply(state, card, steps)
    else:
        for _ in range(n if ident in {"DEMON_FORM", "RITUAL", "REGEN"} else 1):
            _apply(state, None, steps)
    after = _wire(state)
    player, enemy = after["player"], after["encounter"][0]
    bp, be = before["player"], before["encounter"][0]
    name = power_sources.database()[ident]["name"]["zhs"]
    unit = "点"
    if ident in {"AFTERIMAGE", "FEEL_NO_PAIN"}:
        action = (
            f"依次打出{n}张打击"
            if ident == "AFTERIMAGE"
            else f"依次打出并消耗{n}张小刀"
        )
        scene = f"你有{a}层{name}、7点敏捷和2层脆弱，{action}。"
        target = "总共获得多少格挡"
        answer, expected = player["block"], a * n
    elif ident == "DEMON_FORM":
        scene = f"你已有{a}层{name}，之后经历{n}次自己的回合开始。"
        target = "恶魔形态总共增加多少力量"
        answer, expected = _power(player, "STRENGTH"), a * n
    elif ident == "NOXIOUS_FUMES":
        scene = f"你已有{a}层{name}，唯一敌人原本没有中毒，现在来到你的下一个回合开始。"
        target = "毒雾结算后敌人有几层中毒"
        answer, expected, unit = _power(enemy, "POISON"), a, "层"
    elif ident == "INFINITE_BLADES":
        scene = f"你已有{a}层{name}，原本没有小刀，来到下一次抽牌前，手牌空着。"
        target = "本次新生成几张小刀"
        answer = sum(c["id"] == "SHIV" for c in after["deck"]["hand"])
        expected, unit = a, "张"
    elif ident == "DARK_EMBRACE":
        scene = f"你有{a}层{name}，依次打出并消耗{n}张小刀，抽牌堆足够且手牌不会满。"
        target = "这些消耗总共使你抽了几张牌"
        answer = len(before["deck"]["draw_pile"]) - len(after["deck"]["draw_pile"])
        expected, unit = a * n, "张"
        # 调用方限制抽牌总数，确保完整结算不会达到手牌上限。
    elif ident == "JUGGERNAUT":
        scene = (
            f"你有{a}层{name}，战场只有一个无格挡敌人，依次用{n}张防御各获得5点格挡。"
        )
        target = "势不可当累计使敌人失去多少生命"
        answer, expected = be["hp"] - enemy["hp"], a * n
    elif ident == "FLAME_BARRIER":
        scene = f"你有{a}层{name}及100点格挡，紧接着敌人发动一次12点的单段攻击。"
        target = "这次反击使无格挡敌人失去多少生命"
        answer, expected = be["hp"] - enemy["hp"], a
        verify("敌方回合结束移除火焰屏障", _power(player, ident), 0)
    elif ident in {"VIGOR", "CURL_UP"}:
        if ident == "VIGOR":
            scene = f"你有{a}层{name}，用{n}点能量打出未升级旋风斩，每段基础伤害为5，敌人无格挡。"
            target = "整张牌使敌人失去多少生命"
            answer, expected = be["hp"] - enemy["hp"], (5 + a) * n
            verify("攻击指令结束消费活力", _power(player, ident), 0)
        else:
            scene = f"敌人有{a}层{name}且原本无格挡，你用{n}点能量打出未升级旋风斩，每段基础伤害为5。"
            target = "整张牌使敌人失去多少生命"
            answer, expected = be["hp"] - enemy["hp"], 5 * n
            verify("蜷身在整牌结算后获得格挡", enemy["block"], a)
            verify("蜷身触发后移除", _power(enemy, ident), 0)
    elif ident == "BUFFER":
        scene = f"无格挡敌人有{a}层{name}，你依次打出{a + n}张小刀，每张造成4点伤害。"
        target = "全部结算后敌人累计失去多少生命"
        answer, expected = be["hp"] - enemy["hp"], 4 * n
        verify("缓冲按伤害段消费", _power(enemy, ident), 0)
    elif ident in {"BARRICADE", "BLUR"}:
        scene = f"你有{a}层{name}及{block}点格挡，敌人发动一次12点攻击，随后来到你的下个回合。"
        target = "新回合开始后还剩多少格挡"
        answer, expected = player["block"], block - 12
        if ident == "BLUR":
            verify("残影保留格挡后减少一层", _power(player, ident), a - 1)
    elif ident == "RITUAL":
        scene = (
            f"敌人早已获得{a}层{name}，首次延迟已过，之后经过{n}次它自己的回合结束。"
        )
        target = "仪式总共使敌人增加多少力量"
        answer, expected = _power(enemy, "STRENGTH"), a * n
    elif ident == "PLATING":
        scene = f"单人战斗，你有{a}层{name}、没有格挡或其他格挡修正，即将结束回合；敌人紧接着单段攻击12点。"
        target = "覆甲本次帮助你少损失多少生命"
        answer, expected = 12 - (bp["hp"] - player["hp"]), a
        verify("玩家覆甲下一轮层数", _power(player, ident), a - 1)
    elif ident == "REGEN":
        scene = f"你有{a}层{name}且缺少300点生命，已有100点格挡与壁垒，之后经过{n}次自己的回合结束，期间不会受伤。"
        target = "再生总共回复多少生命"
        answer, expected = player["hp"] - bp["hp"], sum(max(0, a - i) for i in range(n))
    elif ident == "ENRAGE":
        scene = f"敌人有{a}层{name}，你依次打出{n}张防御技能牌。"
        target = "激怒总共使敌人增加多少力量"
        answer, expected = _power(enemy, "STRENGTH"), a * n
    elif ident == "THORNS":
        scene = f"敌人有{a}层{name}且没有格挡，你原本没有格挡，依次用{n}张小刀攻击它。"
        target = "你被荆棘反击后累计失去多少生命"
        answer, expected = bp["hp"] - player["hp"], a * n
    else:
        raise KeyError(ident)
    verify("数值答案与源码推导一致", answer, expected)
    question = f"{scene}{target}？"
    if exam:
        question = {
            "AFTERIMAGE": f"角色已有{a}层余像，还带着7点敏捷和2层脆弱。连续打出{n}张打击，余像一共产生几点格挡？",
            "FEEL_NO_PAIN": f"角色已有{a}层无惧疼痛、7点敏捷和2层脆弱。先后打出并消耗{n}张小刀，无惧疼痛共提供几点格挡？",
            "DEMON_FORM": f"恶魔形态为{a}层，接下来跨过{n}次己方回合开始时点。它累计增加几点力量？",
            "NOXIOUS_FUMES": f"新的己方回合开始，{a}层毒雾结算。一个原先没有中毒的敌人现在会有几层中毒？",
            "INFINITE_BLADES": f"抽牌前，{a}层无尽刀刃开始生成小刀，此时手牌空着。本次生成的小刀共有几张？",
            "DARK_EMBRACE": f"黑暗之拥有{a}层，连续{n}张小刀被打出并消耗，抽牌堆足够且手牌未满。它带来的抽牌总数是多少？",
            "JUGGERNAUT": f"只有一个敌人时，{a}层势不可当因你获得格挡而触发{n}次，每次都是用防御获得5点格挡。势不可当累计造成几点伤害？",
            "FLAME_BARRIER": f"玩家带有{a}层火焰屏障，并用100点格挡完全挡住一次12点单段攻击。这一段攻击引发几点反击伤害？",
            "VIGOR": f"本次旋风斩消耗{n}点能量，每段基础伤害为5，角色已有{a}层活力。格挡吸收前，整张牌合计造成几点伤害？",
            "CURL_UP": f"敌人已有{a}层蜷身，原本没有格挡；你用{n}点能量打出旋风斩，每段基础伤害为5。整张牌使它扣掉几点生命？",
            "BUFFER": f"只靠{a}层缓冲防护的敌人，连续受到{a + n}张小刀各4点的伤害。全部结算后合计扣掉几点生命？",
            "BARRICADE": f"玩家已有{block}点格挡和{a}层壁垒，先承受12点攻击，再进入下个己方回合。还能留下几点格挡？",
            "BLUR": f"玩家已有{block}点格挡和{a}层残影，先承受12点攻击，再进入下个己方回合。还能留下几点格挡？",
            "RITUAL": f"敌人的{a}层仪式已经过首次延迟，接下来有{n}次己方回合结束。仪式总计新增几点力量？",
            "PLATING": f"玩家以{a}层覆甲结束回合，随后敌人发动12点单段攻击。仅由这次覆甲获得的格挡吸收了几点伤害？",
            "REGEN": f"玩家有{a}层再生，距离生命上限差300点，另有壁垒与100点格挡。经过{n}次己方回合结束且没有受伤，再生累计回复几点生命？",
            "ENRAGE": f"你先后打出{n}张防御，敌人一直有{a}层激怒。这些技能牌让它总计增加几点力量？",
            "THORNS": f"你没有格挡，用{n}张小刀命中带{a}层荆棘的敌人。全部反击合计让你损失几点生命？",
        }[ident]
    evidence.update(
        {
            "kind": "engine_execution",
            "game_version": VERSION,
            "seed": seed,
            "entity_id": ident,
            "steps": steps,
            "observed_answer": answer,
            "source_expected": expected,
            "checks": checks,
            "assertions_passed": True,
            "parameters": {"amount": a, "count": n},
        }
    )
    explanation = f"本次共{answer}{unit}。"
    if ident in {"AFTERIMAGE", "FEEL_NO_PAIN"}:
        explanation = f"每次获得{a}点格挡，共触发{n}次，总共获得{answer}点格挡；敏捷与脆弱不改变这部分格挡。"
    elif ident in {"DEMON_FORM", "RITUAL", "ENRAGE"}:
        explanation = f"每次增加{a}点力量，共触发{n}次，因此总共增加{answer}点力量。"
    elif ident == "DARK_EMBRACE":
        explanation = f"每张消耗的小刀带来{a}张抽牌，消耗{n}张后共抽{answer}张牌。"
    elif ident == "JUGGERNAUT":
        explanation = f"获得格挡触发了{n}次势不可当，每次造成{a}点伤害，共使敌人失去{answer}点生命。"
    elif ident == "VIGOR":
        explanation = f"每段伤害为5加{a}，即{5 + a}点；{n}段合计造成{answer}点伤害，随后消费活力。"
    elif ident == "CURL_UP":
        explanation = f"{n}段各造成5点伤害，合计{answer}点；蜷身的{a}点格挡在整张旋风斩结算后才获得。"
    elif ident == "BUFFER":
        explanation = f"{a}层缓冲抵消前{a}次生命损失，剩下{n}张小刀各造成4点伤害，合计{answer}点。"
    elif ident in {"BARRICADE", "BLUR"}:
        explanation = f"敌人消耗12点格挡，原有{block}点剩下{answer}点；{name}把这部分保留到下个回合。"
    elif ident == "REGEN":
        heals = "、".join(str(max(0, a - i)) for i in range(n))
        explanation = f"这{n}次回合结束依次回复{heals}点生命，合计{answer}点。"
    elif ident == "THORNS":
        explanation = f"每张小刀触发{a}点荆棘反击，{n}次共损失{answer}点生命。"
    elif ident == "NOXIOUS_FUMES":
        explanation = f"本次回合开始，毒雾给敌人增加{answer}层中毒。"
    elif ident == "INFINITE_BLADES":
        explanation = f"每层生成一张小刀，{a}层本次共生成{answer}张。"
    elif ident == "FLAME_BARRIER":
        explanation = f"这一段攻击触发一次反击，造成{answer}点伤害，完全格挡这次攻击仍能触发反击。"
    elif ident == "PLATING":
        explanation = f"覆甲在回合结束前提供{a}点格挡，替你吸收了{answer}点攻击伤害。"
    return {
        "question": question,
        "answer": answer,
        "unit": unit,
        "evidence": evidence,
        "explanation": explanation,
    }


def _generate_samples() -> Record:
    """生成18状态的中文教材及逐条执行的计算问答。"""
    inventory = {k: v for k, v in power_sources.database().items() if k != "GRAVITY"}
    mapping = power_sources.source_mapping()
    entities: list[Record] = []
    for index, ident in enumerate(IDS):
        name = inventory[ident]["name"]["zhs"]
        rules = RULES[ident]
        sources = power_sources.sources_for(ident)
        qa: list[Record] = []
        for fact_index, (questions, answer) in enumerate(
            zip(
                (
                    (
                        f"{name}有什么效果？",
                        f"请介绍一下{name}。",
                    ),
                    (
                        f"{name}的层数表示什么，再次获得时如何处理？",
                        f"增加{name}的层数，会改变哪一项数值？",
                    ),
                    (
                        f"{name}什么时候减少或消失？",
                        f"{name}触发一次后还能继续生效吗？",
                    ),
                    (
                        f"{name}有哪些容易混淆的结算细节？",
                        f"{name}具体怎样结算？",
                    ),
                ),
                rules,
            )
        ):
            for question in questions:
                qa.append(
                    {
                        "question": question,
                        "answer": answer,
                        "fact_id": f"{ident}.rule.{fact_index}",
                        "kind": "机制",
                    }
                )
        evidence: list[Record] = [{"kind": "source", **s} for s in sources]
        source_indices = list(range(len(evidence)))
        for q in qa:
            q["evidence_indices"] = source_indices
        train_values = [(2, 1), (3, 2), (5, 3)]
        exam_values = [(4, 2), (6, 1)]
        # 将同一题族分组换层数/次数；不产生超过手牌上限或未声明承伤的条件。
        if ident == "DARK_EMBRACE":
            train_values, exam_values = [(1, 1), (2, 2), (3, 2)], [(4, 1), (2, 3)]
        if ident == "RITUAL":
            # 小啃兽第三次行动会自行加力量；本题只跨前两个敌方回合。
            train_values, exam_values = [(2, 1), (3, 2), (5, 2)], [(4, 2), (6, 1)]
        exams: list[Record] = []
        for split, values in (("train", train_values), ("exam", exam_values)):
            for j, (amount, count) in enumerate(values):
                result = run_case(
                    ident,
                    amount,
                    count,
                    120 + index * 10 + j + (1000 if split == "exam" else 0),
                    exam=split == "exam",
                )
                evidence_index = len(evidence)
                evidence.append(result["evidence"])
                meta = {
                    "kind": "计算",
                    "question_type": "calculation",
                    "answer_value": result["answer"],
                    "parameters": {"amount": amount, "count": count},
                    "evidence_indices": source_indices + [evidence_index],
                    "template_split": split,
                }
                if split == "train":
                    for question in (
                        result["question"],
                        f"请根据本次结算帮我算一下：{result['question']}",
                    ):
                        qa.append(
                            {
                                "question": question,
                                "answer": result["explanation"],
                                **meta,
                            }
                        )
                else:
                    exams.append(
                        {
                            "question": result["question"],
                            "answer": result["answer"],
                            **meta,
                        }
                    )
        # 独立闭卷模板，四个中文机制选项；干扰项为同一状态可混淆的时机/数值。
        correct = rules[3]
        options = list(DISTRACTORS[ident])
        position = index % 4
        options.insert(position, correct)
        exams.append(
            {
                "question": f"关于{name}的触发与结算，哪项正确？",
                "answer": "ABCD"[position],
                "options": options,
                "kind": "机制辨析",
                "evidence_indices": source_indices,
                "template_split": "exam",
            }
        )
        qa.append(
            {
                "question": f"下面关于{name}的说法，哪项正确？",
                "answer": correct,
                "answer_value": "ABCD"[position],
                "options": options,
                "kind": "机制选择",
                "question_type": "choice",
                "evidence_indices": source_indices,
            }
        )
        document = power_catalog.document(name, list(rules), sources)
        entities.append(
            {
                "category": "powers",
                "entity_id": ident,
                "name": name,
                "document": document,
                "qa": qa,
                "exams": exams,
                "evidence": evidence,
                "audit": {
                    "game_version": VERSION,
                    "engine_build": ENGINE.build_info(),
                    "engine_cases": len(train_values) + len(exam_values),
                    "engine_assertions_passed": True,
                    "execution_path": "SpireEnv.reset → RunManager.debug_enter_combat → SpireEnv.step",
                    "train_conditions": len(train_values),
                    "exam_conditions": len(exam_values),
                    "source_mapping": mapping[ident],
                    "fixture_scope": "单人、进阶0、固定能力层数与原生卡牌",
                    "support_level": "engine_and_source",
                    "check_summary": {
                        "engine_checks": sum(
                            len(e["checks"])
                            for e in evidence
                            if e["kind"] == "engine_execution"
                        ),
                        "engine_passed": sum(
                            sum(c["passed"] for c in e["checks"])
                            for e in evidence
                            if e["kind"] == "engine_execution"
                        ),
                        "source_checks": len(rules),
                        "source_passed": len(rules),
                    },
                    "seed_min": 120 + index * 10,
                },
            }
        )
    return {"entities": entities, "inventory": list(inventory), "pending": []}


def verified_rules(ident: str) -> list[str]:
    """只读已核对中文规则；未知/未到位/排除身份返回空列表，绝不回退DB描述。"""
    if ident == "GRAVITY":
        return []
    if ident in RULES:
        power_sources.validate_sources()
        return list(RULES[ident])
    record = power_catalog.read_verified_record(ident)
    return [fact["text"] for fact in record["facts"]] if record else []


def verified_rule_sources(ident: str) -> list[Record]:
    """与verified_rules对应的生产源码定位和代码；只读，不调用generate/引擎。"""
    if ident == "GRAVITY":
        return []
    if ident in RULES:
        return power_sources.sources_for(ident)
    record = power_catalog.read_verified_record(ident)
    return power_catalog.sources_and_facts(record)[0] if record else []


def generate(full: bool = False) -> Record:
    """默认18状态；full覆盖264状态。引力仅登记排除，不生成教材或题。"""
    catalog = power_catalog.load_catalog(IDS) if full else {}
    domain = _generate_samples()
    mapping = power_sources.source_mapping()
    inventory = power_sources.database()
    if full:
        candidates = power_full.candidates_for(catalog, domain["entities"])
        by_id = {e["entity_id"]: e for e in domain["entities"]}
        for index, (ident, record) in enumerate(catalog.items()):
            by_id[ident] = power_full.assemble(
                ident, record, candidates, index, mapping[ident]
            )
        domain["entities"] = [by_id[k] for k in domain["inventory"]]
    for ident in domain["inventory"]:
        if ident in IDS:
            continue
        record = catalog.get(ident)
        category, reason = (
            power_full.pending_reason(record)
            if record
            else (
                "数值题缺少执行证据",
                "该状态尚缺专用触发条件的真实执行夹具，未生成数值计算题。",
            )
        )
        if mapping[ident]["wire_restore_ambiguous"]:
            category = "真实施加与同名恢复歧义"
            if record and not record.get("simulation_reason"):
                reason = "需要通过吞噬生命牌真实施加，再由灵魂触发奥斯提召唤；按同名公开字段直接恢复可能选中遗留身份，不能据此验证实际handler的计算结果。"
        candidate = record.get("exclusion_candidate") if record else None
        pending = {
            "entity_id": ident,
            "name": power_full.display_name(ident, record)
            if record
            else inventory[ident]["name"]["zhs"],
            "status": "blocked"
            if candidate
            else "source_only"
            if full
            else "execution_pending",
            "reason_category": category,
            "reason": reason,
            "source_mapping": mapping[ident],
        }
        if candidate:
            pending["exclusion_candidate"] = candidate
        domain["pending"].append(pending)
    gravity = mapping["GRAVITY"]
    domain["excluded"] = [
        {
            "entity_id": "GRAVITY",
            "name": "引力",
            "reason": "用户确认真实游戏没有获得途径；生产扫描只找到能力枚举身份，没有卡牌、遗物、药水、敌人或事件的施加引用。",
            "source": {
                "path": gravity["enum_path"],
                "start_line": gravity["enum_line"],
                "end_line": gravity["enum_line"],
            },
            "production_references": gravity["locations"],
        }
    ]
    domain["exclusion_candidates"] = [
        {
            "entity_id": ident,
            "name": r["name"],
            "candidate": r["exclusion_candidate"],
            "reason": r.get("simulation_reason")
            or (
                r["exclusion_candidate"].get("reason")
                if isinstance(r["exclusion_candidate"], dict)
                else str(r["exclusion_candidate"])
            ),
            "facts": r["facts"],
            "simulation_reason": r.get("simulation_reason"),
        }
        for ident, r in catalog.items()
        if r.get("exclusion_candidate")
    ]
    keys = ("engine_checks", "engine_passed", "source_checks", "source_passed")
    domain["audit"] = {
        "full": full,
        "inventory_entities": len(domain["inventory"]),
        "document_entities": len(domain["entities"]),
        "engine_entities": len(IDS),
        "source_only_entities": len(catalog),
        "excluded_entities": 1,
        "check_summary": {
            key: sum(e["audit"]["check_summary"][key] for e in domain["entities"])
            for key in keys
        },
    }
    return domain
