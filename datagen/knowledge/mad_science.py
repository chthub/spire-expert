"""疯狂科学：按事件“打造时间”（TINKER_TIME，英文 Tinker Time）的选项 → 得到的牌面变体出题。

事件流程（上游 ``sts2-content/src/events/shared_wave_b.rs`` 的 ``tinker_time_*``）：接受 → 从武器（攻击）、护具（技能）、
装置（能力）三种牌型里随机给出两种 → 选一种 → 从该牌型的三个附加效果里随机给出两个 → 选一个 → 获得对应的疯狂科学。
牌型与附加效果的对应（``tt_riders_for``）：武器＝削弱／暴力／扼杀；护具＝充能／智慧／混沌；装置＝专长／好奇／精进。

每个变体的打出效果由引擎执行得到：原生建局后，在状态字典里给这张疯狂科学写明 ``type`` 与 ``tinker_time_rider``
再建局（这两个字段是绑定解析变体的正式入口；往返失真只在导出侧不输出变体，这里不经导出往返），之后只走合法动作。
升级效果（固有）用原生建局、5个种子开局都在手里核对。
"""

from __future__ import annotations

import hashlib
import re
from multiprocessing import Pool
from typing import Any

from datagen.knowledge import terminology as T
from datagen.knowledge.engine_verify.harness import ENGINE, cid

Record = dict[str, Any]
VERSION = "v0.111.0"
TYPE_SHORT = {
    t: T.official_name(f"TINKER_TIME.CHOOSE_CARD_TYPE.{t.upper()}", "event_option") or t
    for t in ("Attack", "Skill", "Power")
}
TYPE_ZH = {
    t: f"{TYPE_SHORT[t]}（{T.official_name(t.upper(), 'card_type')}牌）" for t in TYPE_SHORT
}
RIDERS = {
    "Attack": ("Sapping", "Violence", "Choking"),
    "Skill": ("Energized", "Wisdom", "Chaos"),
    "Power": ("Expertise", "Curious", "Improvement"),
}
RIDER_ZH = {
    r: T.official_name(
        "TINKER_TIME.CHOOSE_RIDER." + re.sub(r"(?<!^)(?=[A-Z])", "_", r).upper(), "event_option"
    )
    or r
    for rs in RIDERS.values()
    for r in rs
}
EVENT = f"{T.official_name('TINKER_TIME', 'event')}（Tinker Time）"


def _h(*k: object) -> int:
    return int(hashlib.sha256("|".join(map(str, k)).encode()).hexdigest()[:8], 16)


def _state(
    ctype: str,
    rider: str,
    *,
    strength: int = 0,
    dexterity: int = 0,
    follow: tuple[str, ...] = (),
) -> Any:
    deck = ["MAD_SCIENCE", *follow] + ["DEFEND_IRONCLAD"] * 12
    cs = ENGINE.build_scenario_state(
        seed=1000,
        character="Ironclad",
        deck=deck,
        hp=80,
        max_hp=80,
        relics=[],
        potions=[],
        encounter="NIBBITS_WEAK",
        monsters=["BigDummy"],
        ascension=0,
        game_version=VERSION,
    )
    d = ENGINE.state_to_dict(cs)
    pool = [c for p in ("hand", "draw_pile") for c in d["deck"][p]]
    first = [next(c for c in pool if cid(c["id"]) == "MAD_SCIENCE")]
    for name in follow:
        first.append(next(c for c in pool if cid(c["id"]) == name and c not in first))
    rest = [c for c in pool if not any(c is x for x in first)]
    first[0]["type"] = ctype
    first[0]["tinker_time_rider"] = rider
    d["deck"]["hand"] = first + rest[: 5 - len(first)]
    d["deck"]["draw_pile"] = rest[5 - len(first) :]
    d["player"]["energy"] = 3
    powers = d["player"]["powers"]
    if strength:
        powers.append({"name": "STRENGTH", "amount": strength})
    if dexterity:
        powers.append({"name": "DEXTERITY", "amount": dexterity})
    for m in d["encounter"]:
        for p in m["powers"]:
            if p["name"] == "BATTLEWORN_DUMMY_TIME_LIMIT":
                p["amount"] = 99
    return ENGINE.state_from_dict(d)


def _play(cs: Any, index: int) -> None:
    legal = [
        a
        for a in cs.legal_actions()
        if a["action"] == "play" and a["card_index"] == index
    ]
    if not legal:
        raise RuntimeError("牌不可打出")
    cs.apply_step(legal[0])


def measure(task: tuple[str, str, int, int, tuple[str, ...]]) -> Record:
    ctype, rider, strength, dexterity, follow = task
    cs = _state(ctype, rider, strength=strength, dexterity=dexterity, follow=follow)
    w0 = ENGINE.state_to_dict(cs)
    _play(cs, 0)
    w1 = ENGINE.state_to_dict(cs)
    extra = []
    for name in follow:
        hand = ENGINE.state_to_dict(cs)["deck"]["hand"]
        idx = next(i for i, c in enumerate(hand) if cid(c["id"]) == name)
        before = ENGINE.state_to_dict(cs)
        _play(cs, idx)
        after = ENGINE.state_to_dict(cs)
        extra.append(
            {
                "card": name,
                "enemy_loss": before["encounter"][0]["hp"]
                - after["encounter"][0]["hp"],
                "block": after["player"]["block"] - before["player"]["block"],
                "energy": after["player"]["energy"] - before["player"]["energy"],
            }
        )
    wn = ENGINE.state_to_dict(cs)
    new_cards = [
        c
        for c in w1["deck"]["hand"]
        if c.get("cost_override") == 0 and cid(c["id"]) not in ("DEFEND_IRONCLAD",)
    ]
    return {
        "type": ctype,
        "rider": rider,
        "strength": strength,
        "dexterity": dexterity,
        "follow": list(follow),
        "cost": w0["deck"]["hand"][0].get("base_cost"),
        "damage": w0["encounter"][0]["hp"] - w1["encounter"][0]["hp"],
        "block": w1["player"]["block"] - w0["player"]["block"],
        "energy_delta": w1["player"]["energy"] - w0["player"]["energy"],
        "hand_delta": len(w1["deck"]["hand"]) - len(w0["deck"]["hand"]),
        "player_powers": {p["name"]: p["amount"] for p in w1["player"]["powers"]},
        "enemy_powers": {p["name"]: p["amount"] for p in w1["encounter"][0]["powers"]},
        "free_cards": len(new_cards),
        "follow_results": extra,
        "total_enemy_loss": w0["encounter"][0]["hp"] - wn["encounter"][0]["hp"],
    }


def innate_check(_: Any = None) -> bool:
    ok = []
    for seed in range(1000, 1005):
        cs = ENGINE.build_scenario_state(
            seed=seed,
            character="Ironclad",
            deck=["MAD_SCIENCE+1"] + ["DEFEND_IRONCLAD"] * 14,
            hp=80,
            max_hp=80,
            relics=[],
            potions=[],
            encounter="NIBBITS_WEAK",
            ascension=0,
            game_version=VERSION,
        )
        hand = ENGINE.state_to_dict(cs)["deck"]["hand"]
        ok.append(any(cid(c["id"]) == "MAD_SCIENCE" for c in hand))
    return all(ok)


TASKS: list[tuple[str, str, int, int, tuple[str, ...]]] = [
    *[(t, r, 0, 0, ()) for t, rs in RIDERS.items() for r in rs],
    ("Attack", "Sapping", 3, 0, ()),
    ("Attack", "Violence", 3, 0, ()),
    ("Attack", "Choking", 0, 0, ("DEFEND_IRONCLAD", "DEFEND_IRONCLAD")),
    ("Skill", "Energized", 0, 0, ()),
    ("Power", "Expertise", 0, 0, ("DEFEND_IRONCLAD",)),
    ("Power", "Curious", 0, 0, ("INFLAME",)),
]


def observe(workers: int = 8) -> dict[str, Any]:
    with Pool(min(workers, len(TASKS))) as pool:
        rows = pool.map(measure, TASKS)
    return {"variants": rows, "innate": innate_check()}


def _get(
    obs: Record, t: str, r: str, s: int = 0, follow: tuple[str, ...] = ()
) -> Record:
    return next(
        v
        for v in obs["variants"]
        if v["type"] == t
        and v["rider"] == r
        and v["strength"] == s
        and tuple(v["follow"]) == follow
    )


def facets(obs: Record) -> list[Record]:
    """返回 {fact, facet, split, q, a, value, wrong} 列表；数值全部取自 obs（引擎执行）。"""
    out: list[Record] = []

    def add(
        fact: str,
        facet: str,
        split: str,
        q: str,
        a: str,
        value: Any,
        wrong: list[str] | None = None,
    ) -> None:
        out.append(
            {
                "fact": fact,
                "facet": facet,
                "split": split,
                "q": q,
                "a": a,
                "value": value,
                "wrong": wrong or [],
            }
        )

    types = list(TYPE_SHORT.values())
    # 事件流程（源码）
    add(
        "event",
        "types",
        "train",
        f"事件{EVENT}一开始会让你在哪些牌型里选？",
        "从武器（攻击牌）、护具（技能牌）、装置（能力牌）三种里随机给出两种，你选其中一种。",
        "从武器、护具、装置三种里随机给出两种",
        [
            "武器、护具、装置三种全部给出",
            "只给武器一种",
            "从武器、护具、装置里随机给出一种",
        ],
    )
    add(
        "event",
        "riders_count",
        "train",
        f"{EVENT}选定牌型后，附加效果会给出几个供你选？",
        "两个：从该牌型的三个附加效果里随机给出两个，你选一个。",
        2,
    )
    for t, rs in RIDERS.items():
        names = "、".join(RIDER_ZH[r] for r in rs)
        add(
            "event",
            f"pool/{t}",
            "train",
            f"{EVENT}里选了{TYPE_ZH[t]}之后，附加效果可能出现哪些？",
            f"{names}这三个里随机出两个。",
            names,
            ["、".join(RIDER_ZH[x] for x in RIDERS[o]) for o in RIDERS if o != t]
            + ["削弱、充能、专长"],
        )
        for r in rs:
            add(
                "event",
                f"owner/{r}",
                "train",
                f"在{EVENT}里，附加效果“{RIDER_ZH[r]}”出现在选哪种牌型之后？",
                f"{TYPE_SHORT[t]}（{T.official_name(t.upper(), 'card_type')}牌）。",
                TYPE_SHORT[t],
                [x for x in types if x != TYPE_SHORT[t]] + ["三种牌型都可能"],
            )
    # 题库：牌型与附加效果的归属（反向问法，事实与训练不同：问“会不会出现”）
    add(
        "event",
        "exam/violence_in_skill",
        "exam",
        f"{EVENT}里选了护具（技能牌）后，附加效果里可能出现“暴力”吗？",
        "不可能：暴力只属于武器（攻击牌）。",
        False,
    )
    add(
        "event",
        "exam/wisdom_in_skill",
        "exam",
        f"{EVENT}里选了护具（技能牌）后，附加效果里可能出现“智慧”吗？",
        "可能：护具的附加效果是充能、智慧、混沌三选二。",
        True,
    )
    # 各变体的打出效果（引擎）
    base = {
        (v["type"], v["rider"]): v
        for v in obs["variants"]
        if not v["strength"] and not v["follow"]
    }
    for (t, r), v in sorted(base.items()):
        name = f"{TYPE_SHORT[t]}＋{RIDER_ZH[r]}的疯狂科学"
        fact = f"variant/{t}/{r}"
        if t == "Attack":
            hits = v["damage"] // 12 if v["damage"] else 0
            extra = {
                "Sapping": f"，再给予{v['enemy_powers'].get('WEAK', 0)}层虚弱和{v['enemy_powers'].get('VULNERABLE', 0)}层易伤",
                "Violence": "",
                "Choking": f"，并让该敌人本回合每当你打出一张牌就失去{v['enemy_powers'].get('STRANGLE', 0)}点生命",
            }[r]
            effect = (
                f"造成12点伤害{'，共' + str(hits) + '次' if hits > 1 else ''}{extra}"
            )
            add(
                fact,
                "effect",
                "train",
                f"{name}打出后有什么效果？",
                f"{v['cost']}费攻击牌：{effect}。",
                f"{effect}",
            )
            add(
                fact,
                "damage",
                "train",
                f"你没有力量，对没有格挡的敌人打出{name}，敌人掉多少生命？",
                f"{v['damage']}点"
                + (f"：12×{hits}＝{v['damage']}。" if hits > 1 else "。"),
                v["damage"],
            )
        elif t == "Skill":
            extra = {
                "Energized": "，再获得2点能量",
                "Wisdom": "，再抽3张牌",
                "Chaos": "，再把一张随机牌放进手牌，这张牌本回合可以免费打出",
            }[r]
            effect = f"获得{v['block']}点格挡{extra}"
            add(
                fact,
                "effect",
                "train",
                f"{name}打出后有什么效果？",
                f"{v['cost']}费技能牌：{effect}。",
                effect,
            )
            add(
                fact,
                "block",
                "train",
                f"你没有敏捷，打出{name}获得多少格挡？",
                f"{v['block']}点。",
                v["block"],
            )
        else:
            pp = v["player_powers"]
            effect = {
                "Expertise": f"获得{pp.get('STRENGTH', 0)}点力量和{pp.get('DEXTERITY', 0)}点敏捷",
                "Curious": "之后你的能力牌耗能减少1",
                "Improvement": "在战斗结束时随机升级一张牌",
            }[r]
            add(
                fact,
                "effect",
                "train",
                f"{name}打出后有什么效果？",
                f"{v['cost']}费能力牌：{effect}；不造成伤害也不给格挡。",
                effect,
            )
            add(
                fact,
                "no_damage",
                "train",
                f"{name}打出时会对敌人造成伤害吗？",
                "不会：装置做出的是能力牌，只获得对应的能力。",
                False,
            )
        add(
            fact,
            "cost",
            "train",
            f"{name}耗能多少？",
            f"{v['cost']}点能量。",
            v["cost"],
        )
    add(
        "upgrade",
        "innate",
        "train",
        "疯狂科学升级后多了什么？",
        "多了固有：战斗开始时一定在手里。效果数值不变。",
        "获得固有",
        ["伤害或格挡提高", "耗能减少1", "获得保留"],
    )
    # 题库：新局面（力量、后续出牌）下的结果，局面不在训练里
    s = _get(obs, "Attack", "Violence", 3)
    add(
        "variant/Attack/Violence",
        "exam/strength3",
        "exam",
        "你有3点力量，对没有格挡的敌人打出武器＋暴力的疯狂科学，敌人一共掉多少生命？",
        f"{s['damage']}点：（12＋3）×3＝{s['damage']}。",
        s["damage"],
    )
    s = _get(obs, "Attack", "Sapping", 3)
    add(
        "variant/Attack/Sapping",
        "exam/strength3",
        "exam",
        "你有3点力量，对没有格挡、没有易伤的敌人打出武器＋削弱的疯狂科学，这一下敌人掉多少生命？",
        f"{s['damage']}点：12＋3＝15；易伤是打完才给的，这一下不加成。",
        s["damage"],
    )
    s = _get(obs, "Attack", "Choking", 0, ("DEFEND_IRONCLAD", "DEFEND_IRONCLAD"))
    add(
        "variant/Attack/Choking",
        "exam/followup",
        "exam",
        "你没有力量，对没有格挡的敌人打出武器＋扼杀的疯狂科学，同一回合又打出2张防御。这回合敌人一共失去多少生命？",
        f"{s['total_enemy_loss']}点：疯狂科学12点，之后每打出一张牌敌人失去6点，2张共12点。",
        s["total_enemy_loss"],
    )
    s = _get(obs, "Skill", "Energized")
    add(
        "variant/Skill/Energized",
        "exam/energy",
        "exam",
        "你有3点能量，打出护具＋充能的疯狂科学（1费）后还剩几点能量？",
        f"{3 + s['energy_delta']}点：3−1＋2＝4。",
        3 + s["energy_delta"],
    )
    s = _get(obs, "Power", "Expertise", 0, ("DEFEND_IRONCLAD",))
    add(
        "variant/Power/Expertise",
        "exam/defend",
        "exam",
        "你原本没有敏捷，先打出装置＋专长的疯狂科学，再打出一张防御（5点格挡），这张防御获得多少格挡？",
        f"{s['follow_results'][0]['block']}点：专长给了2点敏捷，5＋2＝7。",
        s["follow_results"][0]["block"],
    )
    s = _get(obs, "Power", "Curious", 0, ("INFLAME",))
    add(
        "variant/Power/Curious",
        "exam/inflame",
        "exam",
        "打出装置＋好奇的疯狂科学后，再打出一张1费的能力牌燃烧，要花几点能量？",
        f"{-s['follow_results'][0]['energy']}点：好奇让能力牌耗能减少1。",
        -s["follow_results"][0]["energy"],
    )
    add(
        "variant/Power/Improvement",
        "exam/when",
        "exam",
        "装置＋精进的疯狂科学会在打出时立刻升级一张牌吗？",
        "不会：精进是在战斗结束时随机升级一张牌。",
        False,
    )
    return out


def check(obs: Record) -> list[str]:
    """引擎结果与源码描述（mad_science.rs）一致性核对；返回不一致项。"""
    bad = []
    exp = {
        ("Attack", "Sapping"): {
            "damage": 12,
            "enemy_powers": {"WEAK": 2, "VULNERABLE": 2},
        },
        ("Attack", "Violence"): {"damage": 36},
        ("Attack", "Choking"): {"damage": 12, "enemy_powers": {"STRANGLE": 6}},
        ("Skill", "Energized"): {"block": 8, "energy_delta": 1},
        ("Skill", "Wisdom"): {"block": 8, "hand_delta": 2},
        ("Skill", "Chaos"): {"block": 8, "free_cards": 1},
        ("Power", "Expertise"): {"player_powers": {"STRENGTH": 2, "DEXTERITY": 2}},
        ("Power", "Curious"): {"player_powers": {"CURIOUS": 1}},
        ("Power", "Improvement"): {"player_powers": {"IMPROVEMENT": 1}},
    }
    for v in obs["variants"]:
        if v["strength"] or v["follow"]:
            continue
        for k, want in exp[(v["type"], v["rider"])].items():
            if v[k] != want:
                bad.append(f"{v['type']}/{v['rider']} {k}={v[k]} 预期 {want}")
        if v["cost"] != 1:
            bad.append(f"{v['type']}/{v['rider']} 耗能 {v['cost']}")
    if not obs["innate"]:
        bad.append("升级后不固有")
    return bad
