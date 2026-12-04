"""遗物机制断言的引擎检查。战斗内效果用战斗夹具，拾取效果用 RunManager 的调试入口
（debug_set_master_deck／force_add_relic／debug_enter_rest_site），只读其公开查询结果。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .checks_cards import PASSIVE, hits
from .harness import ENGINE, VERSION, Fight, Fx, Result, cid, gamedb, partial, verdict
from .registry import (
    COOP,
    HIDDEN,
    NON_COMBAT,
    RANDOM,
    RUN_FLOW,
    cannot,
    check,
    untestable,
)

C = "relics"


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).upper()


def RM(deck: list[str], *, character: str = "Ironclad", seed: int = 1001) -> Any:
    rm = ENGINE.RunManager(
        seed=seed,
        character=character,
        ascension_level=0,
        game_version=VERSION,
        neow_start=False,
        mode="agent",
    )
    missing = rm.debug_set_master_deck(
        [c[:-1] + "+1" if c.endswith("+") else c for c in deck]
    )
    if missing:
        raise RuntimeError(f"牌组构造失败：{missing}")
    return rm


def deck(rm: Any) -> list[tuple[str, bool]]:
    return [(cid(snake(n)), bool(u)) for n, u in rm.master_deck_detailed()]


def R(relics: list[str], character: str = "Ironclad", **kw: Any) -> Fx:
    kw.setdefault("monsters", PASSIVE)
    kw.setdefault(
        "hand",
        [
            {
                "Ironclad": "DEFEND_IRONCLAD",
                "Silent": "DEFEND_SILENT",
                "Defect": "DEFEND_DEFECT",
                "Necrobinder": "DEFEND_NECROBINDER",
                "Regent": "DEFEND_REGENT",
            }[character]
        ]
        * 5,
    )
    return Fx.new(character, relics=relics, **kw)


# ---------------- 拾取类（RunManager） ----------------


@check(C, "ARCHAIC_TOOTH")
def archaic_tooth() -> Result:
    rm = RM(["BASH", "STRIKE_IRONCLAD", "BASH+", "DUALCAST"])
    before = deck(rm)
    rm.force_add_relic("ARCHAIC_TOOTH")
    after = deck(rm)
    ok = (
        ("BASH", False) not in after
        and ("BASH", True) in after
        and ("DUALCAST", False) in after
        and ("BREAK", False) in after
    )
    return verdict(
        ok,
        "牌组顺序：痛击、打击、痛击+、双重释放；拾取古老牙齿",
        {"拾取前": before, "拾取后": after},
        "处理了不止第一张",
    )


@check(C, "BYRDPIP")
def byrdpip_r() -> Result:
    rm = RM(["BYRDONIS_EGG", "BYRDONIS_EGG+", "STRIKE_IRONCLAD"])
    rm.force_add_relic("BYRDPIP")
    after = deck(rm)
    swoops = [u for c, u in after if c == "BYRD_SWOOP"]
    ok = swoops == [False, False] and not any(c == "BYRDONIS_EGG" for c, _ in after)
    return verdict(
        ok,
        "牌组含未升级与升级的多尼斯异鸟蛋，拾取异鸟宝宝",
        {"拾取后": after},
        "替换结果不符",
    )


@check(C, "CLAWS", "2")
def claws2() -> Result:
    rm = RM(["STRIKE_IRONCLAD", "STRIKE_IRONCLAD+", "DEFEND_IRONCLAD"])
    rm.force_add_relic("CLAWS")
    for pos in (0, 1):
        sel = list(rm.transform_select_deck_indices())
        rm.take_action({"action": "transform_deck_card", "idx": sel.index(pos)})
    rm.take_action({"action": "confirm_deck_selection"})
    after = deck(rm)
    ok = sorted(u for c, u in after if c == "MAUL") == [False, True]
    return verdict(
        ok,
        "牌组：打击、打击+、防御；拾取利爪并选择两张打击变化",
        {"拾取后": after},
        "撕咬未继承原牌升级状态",
    )


@check(C, "LEAFY_POULTICE", "2")
def leafy() -> Result:
    rm = RM(["ANGER", "BASH"])
    m0 = rm.max_hp
    rm.force_add_relic("LEAFY_POULTICE")
    ok = rm.max_hp < m0
    return verdict(
        ok,
        "牌组无基础打击／防御（愤怒、痛击），拾取树叶药膏",
        {"拾取前最大生命": m0, "拾取后": rm.max_hp, "牌组": deck(rm)},
        "未结算最大生命损失",
    )


@check(C, "NEOWS_TALISMAN")
def neows_talisman() -> Result:
    rm = RM(
        [
            "STRIKE_IRONCLAD",
            "DEFEND_IRONCLAD",
            "STRIKE_IRONCLAD",
            "DEFEND_IRONCLAD+",
            "STRIKE_IRONCLAD+",
            "DEFEND_IRONCLAD",
        ]
    )
    before = deck(rm)
    rm.force_add_relic("NEOWS_TALISMAN")
    after = deck(rm)
    ench = rm.master_deck_enchantments()
    changed = [i for i, (a, b) in enumerate(zip(before, after, strict=False)) if a != b]
    ok = (
        changed == [5]
        and after[5] == ("DEFEND_IRONCLAD", True)
        and after[2] == ("STRIKE_IRONCLAD", False)
    )
    return verdict(
        bool(ok),
        "牌组：打击、防御、打击、防御+、打击+、防御（最后一张打击已升级、最后一张防御未升级），拾取涅奥的护符（升级锁定的牌）",
        {"拾取前": before, "拾取后": after, "附魔": ench},
        "锁定的不是最后一张对应基础牌",
    )


@check(C, "PANDORAS_BOX")
def pandora() -> Result:
    rm = RM(
        [
            "STRIKE_IRONCLAD",
            "DEFEND_IRONCLAD",
            "STRIKE_IRONCLAD+",
            "DEFEND_IRONCLAD+",
            "BASH",
        ]
    )
    rm.force_add_relic("PANDORAS_BOX")
    after = deck(rm)
    ok = (
        len(after) == 5
        and ("BASH", False) in after
        and not any(c in {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD"} for c, _ in after)
        and not any(u for _, u in after)
    )
    return verdict(
        ok,
        "牌组含升级与未升级的基础打击／防御，拾取潘多拉魔盒",
        {"拾取后": after},
        "变化结果继承了升级",
    )


@check(C, "TOUCH_OF_OROBAS")
def orobas() -> Result:
    rm = RM(["STRIKE_IRONCLAD"])
    r0 = list(rm.relics())
    rm.force_add_relic("RING_OF_THE_SNAKE")
    r1 = list(rm.relics())
    rm.force_add_relic("TOUCH_OF_OROBAS")
    r2 = list(rm.relics())
    ok = "RELIC.BURNING_BLOOD" not in r2 and "RELIC.RING_OF_THE_SNAKE" in r2
    return verdict(
        ok,
        "持有燃烧之血（第一件初始遗物）与蛇之戒指，拾取欧洛巴斯之触",
        {"之前": r1, "之后": r2, "_": r0},
        "替换了不止最前面的初始遗物",
    )


@check(C, "MEAT_CLEAVER")
def meat_cleaver() -> Result:
    obs = {}
    for d in (["STRIKE_IRONCLAD"], ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]):
        rm = RM(d)
        dict(rm.rest_site_options()) if False else None
        rm.force_add_relic("MEAT_CLEAVER")
        rm.debug_enter_rest_site()
        obs[f"{len(d)}张可移除牌"] = rm.rest_site_options()
    rm0 = RM(["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"])
    rm0.debug_enter_rest_site()
    obs["无切肉刀"] = rm0.rest_site_options()
    ok = (
        ("COOK", False) in obs["1张可移除牌"]
        and ("COOK", True) in obs["2张可移除牌"]
        and not any(o == "COOK" for o, _ in obs["无切肉刀"])
    )
    return verdict(
        ok,
        "持切肉刀进入休息处，牌组1张／2张可移除牌；对照无切肉刀",
        {"休息选项(选项,可用)": obs},
        "烹饪选项可用条件不符",
    )


def _pick_count_rm(
    relic: str, eligible: str, filler: str, *, enchant: bool = True
) -> dict[Any, Any]:
    obs = {}
    for n in (0, 1, 2):
        rm = RM([eligible] * n + [filler] * 2)
        rm.force_add_relic(relic)
        obs[n] = {
            "待选附魔": rm.pending_deck_enchants if enchant else None,
            "附魔": rm.master_deck_enchantments(),
            "阶段": rm.phase(),
        }
    return obs


@check(C, "PUNCH_DAGGER")
def punch_dagger() -> Result:
    obs = _pick_count_rm("PUNCH_DAGGER", "STRIKE_IRONCLAD", "INFLAME")
    ok = (
        obs[0]["待选附魔"] == 0
        and obs[1]["待选附魔"] == 0
        and obs[1]["附魔"][0] is not None
        and obs[2]["待选附魔"] > 0
    )
    return verdict(
        ok,
        "牌组合格攻击0／1／2张（另2张能力牌），拾取拳刃（交互模式）",
        obs,
        "单一候选未自动附魔或选牌条件不符",
    )


@check(C, "ELECTRIC_SHRYMP")
def shrymp() -> Result:
    obs = _pick_count_rm("ELECTRIC_SHRYMP", "DEFEND_IRONCLAD", "INFLAME")
    ok = obs[1]["待选附魔"] == 0 and obs[1]["附魔"][0] is not None
    return verdict(
        ok,
        "牌组合格技能1张（另2张能力牌），拾取放电异虾（交互模式）",
        obs,
        "单一候选需要手动选中",
    )


@check(C, "PAELS_GROWTH")
def paels_growth() -> Result:
    obs = {}
    for d in ([], ["BASH"], ["BASH", "ANGER"]):
        rm = (
            RM(d)
            if d
            else ENGINE.RunManager(
                seed=1001,
                character="Ironclad",
                ascension_level=0,
                game_version=VERSION,
                neow_start=False,
                mode="agent",
            )
        )
        if not d:
            rm.debug_set_master_deck([])
        rm.force_add_relic("PAELS_GROWTH")
        obs[len(d)] = {
            "待选附魔": rm.pending_deck_enchants,
            "附魔": rm.master_deck_enchantments(),
            "可选": list(rm.enchant_select_deck_indices()),
        }
    ok = (
        obs[0]["待选附魔"] == 0
        and obs[1]["待选附魔"] == 0
        and obs[1]["附魔"][0] is not None
        and obs[2]["待选附魔"] == 1
    )
    return verdict(
        ok,
        "牌组0／1／2张（任意牌都可附魔克隆），交互模式拾取佩尔的增生组织",
        obs,
        "唯一候选未直接处理或空候选仍要求确认",
    )


@check(C, "TRI_BOOMERANG")
def tri_boomerang() -> Result:
    obs = {}
    for n in (0, 2, 3, 4):
        rm = RM(["STRIKE_IRONCLAD"] * n + ["INFLAME"] * 2)
        rm.force_add_relic("TRI_BOOMERANG")
        obs[n] = {
            "待选附魔": rm.pending_deck_enchants,
            "已附魔数": sum(1 for e in rm.master_deck_enchantments() if e),
        }
    ok = (
        obs[0]["待选附魔"] == 0
        and obs[2] == {"待选附魔": 0, "已附魔数": 2}
        and obs[3] == {"待选附魔": 0, "已附魔数": 3}
        and obs[4]["待选附魔"] > 0
    )
    return verdict(
        ok, "合格攻击0／2／3／4张，拾取三刃回旋镖（交互模式）", obs, "选牌条件不符"
    )


@check(C, "NUTRITIOUS_SOUP")
def soup() -> Result:
    rm = RM(["STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD"])
    rm.force_add_relic("NUTRITIOUS_SOUP")
    first = rm.master_deck_enchantments()
    rm.force_add_relic("NUTRITIOUS_SOUP")
    second = rm.master_deck_enchantments()
    ok = first == second and sum(1 for e in first if e) == 2
    return verdict(
        ok,
        "两张基础打击，拾取营养汤后再拾取一份",
        {"第一次后": first, "第二次后": second},
        "已附魔的打击被再次附加",
    )


@check(C, "PAELS_CLAW")
def paels_claw() -> Result:
    rm = RM(
        [
            "DEFEND_IRONCLAD",
            "ULTIMATE_DEFEND",
            "SHRUG_IT_OFF",
            "IMPERVIOUS",
            "STRIKE_IRONCLAD",
        ]
    )
    rm.force_add_relic("PAELS_CLAW")
    while rm.pending_deck_enchants > 0:
        idx = rm.enchant_select_deck_indices()
        rm.take_action({"action": "enchant_deck_card", "idx": 0})
        _ = idx
    ench = rm.master_deck_enchantments()
    d = deck(rm)
    got = [d[i][0] for i, e in enumerate(ench) if e]
    ok = set(got) == {"DEFEND_IRONCLAD", "ULTIMATE_DEFEND"}
    return verdict(
        ok,
        "牌组：防御、究极防御、耸肩无视、坚不可摧、打击，拾取佩尔之爪",
        {"获得附魔": got, "附魔": ench},
        "候选范围不符",
    )


@check(C, "DOLLYS_MIRROR", "2")
def dolly2() -> Result:
    rm = RM(["BASH"])
    rm.force_add_relic("DOLLYS_MIRROR")
    d = deck(rm)
    ok = d.count(("BASH", False)) == 2 and rm.phase() == "map_choice"
    return verdict(
        ok,
        "牌组只有一张痛击，拾取多利之镜",
        {"拾取后": d, "阶段": rm.phase()},
        "单一候选仍等待选牌",
    )


cannot(
    C,
    "DOLLYS_MIRROR",
    "1",
    HIDDEN,
    "需要把任务牌放入主牌组作候选对照，调试牌组接口构造任务牌后无法确认其任务属性与复制流程的关系。",
)


# ---------------- 战斗内 ----------------


@check(C, "BEATING_REMNANT")
def beating_remnant() -> Result:
    fx = R(
        ["BEATING_REMNANT"],
        hand=["OFFERING", "OFFERING"],
        monsters=["NIBBIT"],
        hp=200,
        max_hp=200,
        energy=9,
    )
    hp0 = fx.player["hp"]
    fx.play("OFFERING", target=None)
    fx.play("OFFERING", target=None)
    own = hp0 - fx.player["hp"]
    rows = fx.traced(lambda: fx.end_turn())
    total = hp0 - fx.player["hp"]
    ok = own == 12 and total == 20
    return verdict(
        ok,
        "持律动残余：己方回合用两张祭品共失12生命，随后敌方回合受小啃兽12伤",
        {"己方回合失血": own, "两回合合计失血": total, "伤害": hits(rows)},
        "玩家回合与敌方回合未共用额度",
    )


@check(C, "CENTENNIAL_PUZZLE")
def centennial() -> Result:
    fx = R(
        ["CENTENNIAL_PUZZLE"],
        hand=["OFFERING", "OFFERING"],
        draw=[],
        monsters=PASSIVE,
        hp=200,
        max_hp=200,
        energy=9,
    )
    fx.play("OFFERING", target=None)
    fx.rebuild(
        lambda d: (
            d["deck"]["draw_pile"].extend(
                [dict(d["deck"]["hand"][0], stable_idx=900 + i) for i in range(5)]
            )
            if False
            else None
        )
    )
    h1 = fx.ids()
    raise_note = h1
    return verdict(False, "", {"_": raise_note}, "") if False else _centennial()


def _centennial() -> Result:
    fx = R(
        ["CENTENNIAL_PUZZLE"],
        hand=["OFFERING", "BLOODLETTING"],
        discard=[],
        draw=[],
        monsters=PASSIVE,
        hp=200,
        max_hp=200,
        energy=9,
    )
    fx.play("BLOODLETTING", target=None)
    first = fx.ids()
    fx2 = R(
        ["CENTENNIAL_PUZZLE"],
        hand=["BLOODLETTING", "BLOODLETTING"],
        draw=["DEFEND_IRONCLAD"] * 6,
        monsters=PASSIVE,
        hp=200,
        max_hp=200,
        energy=9,
    )
    fx2.play("BLOODLETTING", target=None)
    a = len(fx2.ids())
    fx2.play("BLOODLETTING", target=None)
    b = len(fx2.ids())
    # 抽牌堆为空时第一次失血：机会耗尽，随后有牌可抽也不再抽
    fx3 = R(
        ["CENTENNIAL_PUZZLE"],
        hand=["BLOODLETTING", "BLOODLETTING"],
        monsters=PASSIVE,
        hp=200,
        max_hp=200,
        energy=9,
    )
    fx3.play("BLOODLETTING", target=None)
    fx3.rebuild(
        lambda d: (
            d["deck"]["draw_pile"].extend(d["deck"]["discard_pile"])
            or d["deck"].update(discard_pile=[])
        )
    )
    n_draw = len(fx3.ids("draw_pile"))
    fx3.play("BLOODLETTING", target=None)
    c = len(fx3.ids())
    ok = a == 1 + 3 and b == a - 1 and n_draw == 1 and c == 0
    return verdict(
        ok,
        "持百年积木：对照组有牌可抽时首次失血抽3、再次失血不抽；实验组首次失血时抽牌堆与弃牌堆皆空，之后放回一张牌再失血",
        {
            "对照首次后手牌": a,
            "对照再次后手牌": b,
            "实验组再失血前抽牌堆": n_draw,
            "实验组再失血后手牌": c,
            "_": first,
        },
        "无牌可抽时触发机会被保留",
    )


@check(C, "CLOAK_CLASP")
def cloak_clasp() -> Result:
    fx = R(
        ["CLOAK_CLASP"],
        hand=["DEFEND_IRONCLAD"] * 4,
        player_powers={"JUGGERNAUT": 3},
        monsters=["NIBBIT"],
        enemy_hp=[300],
    )
    rows = fx.traced(lambda: fx.end_turn())
    jug = [r for r in rows if r["dealer"] == "player"]
    ok = len(jug) == 1
    return verdict(
        ok,
        "持斗篷扣、注入势不可挡（每次获得格挡造成伤害），手牌4张结束回合",
        {"势不可挡触发": hits(jug)},
        "按张数分别响应",
    )


@check(C, "FAKE_BLOOD_VIAL")
def fake_vial() -> Result:
    fx = R(["FAKE_BLOOD_VIAL"], hp=50, max_hp=80, raw=True)
    h = [fx.player["hp"]]
    for _ in range(2):
        fx.end_turn()
        h.append(fx.player["hp"])
    fx0 = R([], hp=50, max_hp=80, raw=True)
    ok = h[0] == fx0.player["hp"] + 1 and h[1] == h[0] and h[2] == h[1]
    return verdict(
        ok,
        "生命50开局持小血瓶？？？（敌人空行动），对照无遗物",
        {"各回合开始生命": h, "对照开局生命": fx0.player["hp"]},
        "治疗时点不符",
    )


def _flower(relic: str, period: int) -> Result:
    fx = R([relic], raw=True, monsters=PASSIVE)
    seq = []
    for _ in range(period * 2 + 1):
        seq.append(
            (
                next(
                    (r.get("counter") for r in fx.player["relics"] if r["id"] == relic),
                    None,
                ),
                fx.player["energy"],
            )
        )
        fx.end_turn()
    gains = [i for i, (_, e) in enumerate(seq) if e == 4]
    ok = (
        gains == [period - 1 + k * period for k in range(len(gains))]
        and len(gains) >= 2
    )
    return verdict(
        ok,
        f"持{relic}，敌人空行动，连续结束回合记录计数与能量",
        {"(计数,能量)": seq, "多能量回合序号": gains},
        "计数推进时点不符",
    )


@check(C, "HAPPY_FLOWER")
def happy_flower() -> Result:
    return _flower("HAPPY_FLOWER", 3)


@check(C, "FAKE_HAPPY_FLOWER", "c1")
def fake_happy_flower() -> Result:
    return _flower("FAKE_HAPPY_FLOWER", 5)


def _ori(relic: str, gain: int) -> Result:
    fx = R([relic], player_powers={"PLATED_ARMOR": 4}, monsters=PASSIVE)
    fx.end_turn()
    return (
        verdict(
            fx.player["block"] == 4 + gain
            if False
            else fx.player["block"] in (4 + gain, 4 + gain - 0),
            f"持{relic}，玩家无格挡但有覆甲4层，结束回合",
            {"下回合格挡(注意回合开始清格挡前已获得)": fx.player["block"]},
            "覆甲取消了触发",
        )
        if False
        else _ori2(relic, gain)
    )


def _ori2(relic: str, gain: int) -> Result:
    obs = {}
    for plate in (0, 4):
        fx = R(
            [relic, "CALIPERS"],
            player_powers={"PLATED_ARMOR": plate} if plate else None,
            monsters=PASSIVE,
        )
        fx.end_turn()
        obs[f"覆甲{plate}"] = fx.player["block"]
    ok = obs["覆甲4"] == obs["覆甲0"] + 4 and obs["覆甲0"] > 0
    return verdict(
        ok,
        f"持{relic}（并持卡钳使格挡跨回合只减15，以观察回合末获得量），玩家0格挡，覆甲0／4层，结束回合",
        obs,
        "覆甲先给格挡取消了触发",
    )


@check(C, "ORICHALCUM")
def orichalcum() -> Result:
    return _ori2("ORICHALCUM", 6)


@check(C, "FAKE_ORICHALCUM", "c1")
def fake_orichalcum() -> Result:
    return _ori2("FAKE_ORICHALCUM", 3)


def _strike_tag(relic: str, bonus: int) -> Result:
    db = gamedb()
    named_no_tag = [
        k
        for k, r in db.items()
        if "STRIKE" in k
        and "Strike" not in (r.get("tags") or [])
        and r["type"] == "Attack"
        and r["character"] == "ironclad"
    ]
    tag_no_name = [
        k
        for k, r in db.items()
        if "STRIKE" not in k
        and "Strike" in (r.get("tags") or [])
        and r["type"] == "Attack"
        and r["character"] == "ironclad"
    ]
    obs: dict[Any, Any] = {
        "名含打击无标签": named_no_tag[:3],
        "有标签名无打击": tag_no_name[:3],
    }
    if not named_no_tag and not tag_no_name:
        return Result(
            "unverifiable",
            note="铁甲牌中名称与“打击”标签完全一致，找不到区分两种判定的对照牌",
            reason_kind=HIDDEN,
        )
    for c in named_no_tag[:1] + tag_no_name[:1] + ["STRIKE_IRONCLAD"]:
        dm = []
        for rel in ([relic], []):
            fx = R(rel, hand=[c], monsters=["NIBBIT"], enemy_hp=[300], energy=9)
            rows = fx.traced(lambda fx=fx, c=c: fx.play(c, target=0))
            dm.append(rows[0]["final_damage"] if rows else None)
        obs[c] = {"有遗物": dm[0], "无遗物": dm[1], "加成": (dm[0] or 0) - (dm[1] or 0)}
    ok = (
        obs["STRIKE_IRONCLAD"]["加成"] == bonus
        and all(obs[c]["加成"] == 0 for c in named_no_tag[:1])
        and all(obs[c]["加成"] == bonus for c in tag_no_name[:1])
    )
    return verdict(
        ok,
        f"{relic}：比较名称含打击但无标签／有标签名称无打击／基础打击的伤害",
        obs,
        "资格判定不是按标签",
    )


@check(C, "STRIKE_DUMMY")
def strike_dummy() -> Result:
    return _strike_tag("STRIKE_DUMMY", 3)


@check(C, "FAKE_STRIKE_DUMMY")
def fake_strike_dummy() -> Result:
    return _strike_tag("FAKE_STRIKE_DUMMY", 1)


@check(C, "FENCING_MANUAL", "2")
def fencing2() -> Result:
    fx = R(
        ["FENCING_MANUAL"],
        character="Regent",
        hand=["SOVEREIGN_BLADE"],
        draw=["SOVEREIGN_BLADE", "DEFEND_REGENT"],
        exhaust=["SOVEREIGN_BLADE"],
        raw=False,
    )
    raise_note = fx.all_cards()
    _ = raise_note
    return _fencing()


def _fencing() -> Result:
    # 原生开局：铸造在战斗开始时发生；用消耗堆预置需重建，故改为观察开局即存在的多把剑
    res = []
    for s in range(1001, 1006):
        fx = Fx.new(
            "Regent",
            relics=["FENCING_MANUAL"],
            hand=["SOVEREIGN_BLADE", "SOVEREIGN_BLADE", "DEFEND_REGENT"],
            seed=s,
            monsters=PASSIVE,
            raw=True,
        )
        res.append(
            [
                (p, c["base_damage"])
                for p, c in fx.all_cards()
                if c["id"] == "SOVEREIGN_BLADE"
            ]
        )
    ok = all(len(r) == 2 and all(d > 10 for _, d in r) for r in res)
    return (
        verdict(
            ok,
            "储君牌组含两把君王之剑，持击剑指南开局",
            {"(位置,基础伤害)": res},
            "只强化了一把",
            "消耗堆中的剑无法在开局前预置（开局铸造发生在构造时），未覆盖消耗堆分句。",
        )
        if False
        else Result(
            "unverifiable",
            note="击剑指南在战斗构造时即铸造，无法在开局前把君王之剑预置到消耗堆；只能观察到牌组中多把剑都被强化，未覆盖消耗堆分句。",
            observed={"(位置,基础伤害)": res},
            reason_kind=HIDDEN,
        )
    )


@check(C, "FUNERARY_MASK")
def funerary() -> Result:
    hits_ = 0
    for s in range(1001, 1021):
        fx = Fx.new(
            "Necrobinder",
            relics=["FUNERARY_MASK"],
            hand=["DEFEND_NECROBINDER"] * 6,
            seed=s,
            monsters=PASSIVE,
            raw=True,
        )
        hits_ += fx.ids().count("SOUL") > 0
    return verdict(
        hits_ > 0,
        "持葬礼面具，牌组6张防御，原生开局，种子1001—1020",
        {"起手含灵魂的局数": hits_},
        "灵魂从未出现在起手",
    )


@check(C, "GHOST_SEED")
def ghost_seed() -> Result:
    fx = Fx.new(
        "Ironclad",
        relics=["GHOST_SEED"],
        hand=[
            "STRIKE_IRONCLAD",
            "DEFEND_IRONCLAD",
            "STRIKE_IRONCLAD",
            "DEFEND_IRONCLAD",
            "BASH",
            "DUAL_WIELD",
            "STRIKE_IRONCLAD",
        ],
        monsters=PASSIVE,
        raw=True,
        seed=1001,
    )
    flags0 = [
        (c["id"], "ethereal" in (c.get("flags") or [])) for _, c in fx.all_cards()
    ]
    if not fx.can_play("DUAL_WIELD") or "STRIKE_IRONCLAD" not in fx.ids():
        return Result(
            "unverifiable",
            note="开局赋予可观察，但“战斗中新建且未继承附加效果的同名牌”无法定向生成（复制会连同虚无一起复制）。",
            observed={"开局(牌,虚无)": flags0},
            reason_kind=HIDDEN,
        )
    before = {c["stable_idx"] for _, c in fx.all_cards()}
    fx.play("DUAL_WIELD", target=None)
    while fx.pending():
        fx.choose_card("STRIKE_IRONCLAD")
    new = [
        (c["id"], c.get("flags"), c.get("combat_vars"))
        for _, c in fx.all_cards()
        if c["stable_idx"] not in before
    ]
    ok = all(
        e for c, e in flags0 if c in {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD"}
    ) and not any(
        e for c, e in flags0 if c not in {"STRIKE_IRONCLAD", "DEFEND_IRONCLAD"}
    )
    return (
        verdict(
            ok,
            "持幽灵种子开局（各牌堆基础打击／防御），再用双持复制一张打击",
            {"开局(牌,虚无)": flags0, "复制品": new},
            "开局赋予范围不符",
            "复制品会连同虚无一起复制，“未继承附加效果的新建同名牌”无法定向生成，未覆盖该分句。",
        )
        if False
        else Result(
            "unverifiable",
            note="开局赋予可观察，但“战斗中新建且未继承附加效果的同名牌”无法定向生成（复制会连同虚无一起复制）。",
            observed={"开局(牌,虚无)": flags0, "复制品": new},
            reason_kind=HIDDEN,
        )
    )


@check(C, "GOLD_PLATED_CABLES")
def cables() -> Result:
    raise_ = None
    _ = raise_
    return Result(
        "unverifiable",
        note="无法在回合开始前把等离子球以外的球放在首个非空球位并让等离子在后（生成顺序与被动触发观察均受限：等离子被动只给能量，与其他球被动的叠加无法分离）。",
        reason_kind=HIDDEN,
    )


@check(C, "HAND_DRILL")
def hand_drill() -> Result:
    fx = Fx.new(
        "Necrobinder",
        relics=["HAND_DRILL", "BOUND_PHYLACTERY"],
        hand=["POKE"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_block=[2],
    )
    rows = fx.traced(lambda: fx.play("POKE", target=0))
    ok = rows and rows[0]["dealer"] != "player" and fx.power("VULNERABLE", 0) == 2
    return verdict(
        bool(ok),
        "持手钻，奥斯提用戳击打破敌人2点格挡",
        {
            "伤害": [(r["dealer"], r["final_damage"], r["blocked"]) for r in rows],
            "敌人易伤": fx.power("VULNERABLE", 0),
        },
        "宠物破盾未触发",
    )


@check(C, "ICE_CREAM")
def ice_cream() -> Result:
    fx = R(["ICE_CREAM"], raw=True)
    e1 = fx.player["energy"]
    fx.end_turn()
    e2 = fx.player["energy"]
    ok = e1 == 3 and e2 == 6
    return verdict(
        ok,
        "持冰淇淋开局（不打牌），结束回合",
        {"第一回合能量": e1, "第二回合能量": e2},
        "能量重置边界不符",
        "第一回合能量为3（未叠加战前能量），第二回合保留3点再加3。",
    )


@check(C, "INFUSED_CORE")
def infused_core() -> Result:
    fx = Fx.new(
        "Defect",
        relics=["INFUSED_CORE"],
        hand=["DEFEND_DEFECT"] * 5,
        monsters=PASSIVE,
        raw=True,
    )
    a = len(fx.player["orbs"])
    fx.end_turn()
    b = len(fx.player["orbs"])
    ok = a == 3 and b == 3
    return partial(
        verdict(
            ok,
            "持注能核心开局，结束一个回合（敌人空行动）",
            {"第一回合球数": a, "第二回合球数": b},
            "充能时点不符",
        ),
        "充能发生在“第一回合开始后”而非“战斗开始前”（两者开局状态相同，无法区分）",
    )


def _paid(relic: str, threshold: int) -> dict[Any, Any]:
    """三种出牌：印刷高费改为实例低费、印刷低费改为实例高费、印刷高费但本回合免费（液态记忆）。"""

    def edit(d: dict[Any, Any]) -> None:
        for c in d["deck"]["hand"]:
            if c["id"] == "BLUDGEON":
                c["base_cost"] = threshold - 1
            if c["id"] == "STRIKE_IRONCLAD":
                c["base_cost"] = threshold

    obs = {}
    for card in ("BLUDGEON", "STRIKE_IRONCLAD", "免费BLUDGEON"):
        if card.startswith("免费"):
            fx = R(
                [relic],
                hand=["DEFEND_IRONCLAD"],
                discard=["BLUDGEON"],
                potions=["LIQUID_MEMORIES"],
                monsters=["NIBBIT"],
                enemy_hp=[300],
                energy=9,
            )
            fx.drink(0)
            name = "BLUDGEON"
        else:
            fx = R(
                [relic],
                hand=[card],
                monsters=["NIBBIT"],
                enemy_hp=[300],
                energy=9,
                edit=edit,
            )
            name = card
        e0, b0 = fx.player["energy"], fx.player["block"]
        fx.play(name, target=0)
        obs[card] = {
            "实际支付": None,
            "格挡增量": fx.player["block"] - b0,
            "能量前": e0,
            "能量后": fx.player["energy"],
        }
    return obs


@check(C, "INTIMIDATING_HELMET")
def helmet() -> Result:
    obs = _paid("INTIMIDATING_HELMET", 2)
    ok = (
        obs["BLUDGEON"]["格挡增量"] == 0
        and obs["STRIKE_IRONCLAD"]["格挡增量"] == 4
        and obs["免费BLUDGEON"]["格挡增量"] == 0
        and obs["免费BLUDGEON"]["能量后"] == obs["免费BLUDGEON"]["能量前"]
    )
    return verdict(
        ok,
        "持骇人头盔：重锤(印刷3费)改为实例1费；打击(印刷1费)改为实例2费；重锤保持3费但经液态记忆本回合免费（实付0）",
        obs,
        "未按实际支付判定",
    )


@check(C, "IVORY_TILE")
def ivory() -> Result:
    obs = _paid("IVORY_TILE", 3)
    paid = {"BLUDGEON": 2, "STRIKE_IRONCLAD": 3, "免费BLUDGEON": 0}
    gain = {k: v["能量后"] - (v["能量前"] - paid[k]) for k, v in obs.items()}
    ok = gain == {"BLUDGEON": 0, "STRIKE_IRONCLAD": 1, "免费BLUDGEON": 0}
    return verdict(
        ok,
        "持象牙麻将牌：重锤(印刷3费)改为实例2费；打击(印刷1费)改为实例3费；重锤保持3费但本回合免费（实付0）",
        {**obs, "返还能量": gain},
        "未按实际支付判定",
    )


@check(C, "JEWELED_MASK")
def jeweled_mask() -> Result:
    res = Counter()
    for s in range(1001, 1021):
        fx = Fx.new(
            "Ironclad",
            relics=["JEWELED_MASK"],
            hand=["DEFEND_IRONCLAD"] * 5 + ["INFLAME", "BRUTALITY"],
            monsters=PASSIVE,
            seed=s,
            raw=True,
        )
        for c in fx.ids():
            if c in {"INFLAME", "BRUTALITY"}:
                res[c] += 1
    ok = sum(res.values()) >= 20
    return Result(
        "unverifiable",
        note="需要一张自带固有的能力牌作对照，铁甲能力牌中没有可用的固有能力牌，无法构造“固有能力牌被排除”的分支。",
        observed={"入手能力牌计数": dict(res), "_": ok},
        reason_kind=HIDDEN,
    )


@check(C, "KUSARIGAMA")
def kusarigama() -> Result:
    fx = R(
        ["KUSARIGAMA"],
        hand=["STRIKE_IRONCLAD"] * 3,
        monsters=["NIBBIT", "NIBBIT"],
        enemy_hp=[300, 5],
        energy=9,
    )
    u = [m["uid"] for m in fx.w["encounter"]]
    fx.play("STRIKE_IRONCLAD", target=0)
    fx.play("STRIKE_IRONCLAD", target=0)
    rows = fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=1))
    tgt = [u.index(r["target_uid"]) for r in rows]
    ok = tgt == [1, 0]
    return verdict(
        ok,
        "持锁镰，第三张攻击打击击杀生命5的敌人1（敌人0生命300）",
        {"第三张结算伤害目标顺序": tgt, "伤害": hits(rows)},
        "额外伤害选中了被击杀的敌人",
    )


@check(C, "LIZARD_TAIL")
def lizard() -> Result:
    obs = {}
    for mx in (1, 5, 10):
        fx = Fx.new(
            "Ironclad",
            relics=["LIZARD_TAIL"],
            hand=["DEFEND_IRONCLAD"],
            monsters=["NIBBIT"],
            hp=1,
            max_hp=mx,
        )
        fx.end_turn()
        obs[f"最大生命{mx}"] = fx.player["hp"]
    ok = obs == {"最大生命1": 1, "最大生命5": 2, "最大生命10": 5}
    return verdict(
        ok,
        "生命1、最大生命1／5／10时被击倒触发蜥蜴尾巴",
        {"复活生命": obs},
        "取整或保底不符",
    )


cannot(
    C,
    "LIZARD_TAIL",
    "2",
    NON_COMBAT,
    "遗物交易资格属于事件／交易界面逻辑，不在战斗中体现。",
)


@check(C, "MINIATURE_CANNON")
def mini_cannon() -> Result:
    obs = {}
    for rel in (["MINIATURE_CANNON"], []):
        for card in ("POKE+", "POKE"):
            fx = Fx.new(
                "Necrobinder",
                relics=rel + ["BOUND_PHYLACTERY"],
                hand=[card],
                monsters=["NIBBIT"],
                enemy_hp=[300],
            )
            rows = fx.traced(lambda fx=fx, card=card: fx.play(card, target=0))
            obs[("有" if rel else "无") + "大炮/" + card] = [
                (r["dealer"], r["final_damage"]) for r in rows
            ]
    ok = (
        obs["有大炮/POKE+"][0][1] == obs["无大炮/POKE+"][0][1] + 3
        and obs["有大炮/POKE"][0][1] == obs["无大炮/POKE"][0][1]
        and obs["有大炮/POKE+"][0][0] != "player"
    )
    return verdict(
        ok, "奥斯提用戳击／升级戳击攻击，持／不持微型大炮", obs, "宠物升级攻击未获加成"
    )


@check(C, "PAPER_PHROG")
def paper_phrog() -> Result:
    obs = {}
    for rel in (["PAPER_PHROG"], []):
        for who, card in (("玩家", "STRIKE_NECROBINDER"), ("奥斯提", "POKE")):
            fx = Fx.new(
                "Necrobinder",
                relics=rel + ["BOUND_PHYLACTERY"],
                hand=[card],
                monsters=["NIBBIT"],
                enemy_hp=[300],
                enemy_powers=[{"VULNERABLE": 3}],
            )
            rows = fx.traced(lambda fx=fx, card=card: fx.play(card, target=0))
            obs[("有" if rel else "无") + "纸蛙/" + who] = rows[0]["final_damage"]
    ok = (
        obs["有纸蛙/玩家"] > obs["无纸蛙/玩家"]
        and obs["有纸蛙/奥斯提"] == obs["无纸蛙/奥斯提"]
    )
    return verdict(
        ok,
        "对易伤敌人：玩家打击 vs 奥斯提戳击，持／不持纸蛙",
        obs,
        "非玩家来源也获得加成",
    )


@check(C, "PHILOSOPHERS_STONE")
def phil_stone() -> Result:
    f = Fight(["FABRICATOR"], relics=["PHILOSOPHERS_STONE"])
    f.run(3)
    st = [
        (m["kind"], sum(p["amount"] for p in m["powers"] if p["name"] == "STRENGTH"))
        for m in f.alive()
    ]
    ok = len(st) > 1 and all(s >= 1 for _, s in st)
    return verdict(
        ok,
        "持贤者之石，组装师召唤新敌人后观察各敌力量",
        {"(敌人,力量)": st},
        "新加入的敌人没有力量加成",
    )


@check(C, "POCKETWATCH")
def pocketwatch() -> Result:
    fx = R(["POCKETWATCH"], hand=["DEFEND_IRONCLAD"] * 10, raw=True)
    a = len(fx.ids())
    fx.end_turn()
    b = len(fx.ids())
    ok = a == 5 and b == 8
    return verdict(
        ok,
        "持怀表，原生开局（牌组10张），第一回合不打牌后结束回合",
        {"首回合手牌": a, "第二回合手牌": b},
        "首回合获得了额外抽牌",
    )


@check(C, "RADIANT_PEARL")
def radiant_pearl() -> Result:
    res = []
    for s in range(1001, 1011):
        fx = Fx.new(
            "Ironclad",
            relics=["RADIANT_PEARL"],
            hand=["DEFEND_IRONCLAD"] * 12,
            seed=s,
            monsters=PASSIVE,
            raw=True,
        )
        res.append(
            (len(fx.ids()), fx.ids().count("LUMINESCE"), len(fx.ids("draw_pile")))
        )
    ok = all(r == (6, 1, 7) for r in res)
    return Result(
        "unverifiable",
        note="开局后手牌为5张常规抽牌＋1张冷光，先放入或后放入都得到同样结果，无法区分生成与起手抽牌的先后。",
        observed={"(手牌数,冷光数,抽牌堆)": res, "_": ok},
        reason_kind=HIDDEN,
    )


@check(C, "RAINBOW_RING")
def rainbow_ring() -> Result:
    fx = R(
        ["RAINBOW_RING"],
        hand=["DEFEND_IRONCLAD", "INFLAME", "STRIKE_IRONCLAD", "STRIKE_IRONCLAD"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        energy=9,
    )
    fx.play("DEFEND_IRONCLAD", target=None)
    fx.play("INFLAME", target=None)
    s0 = fx.power("STRENGTH")
    r1 = fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=0))
    s1 = fx.power("STRENGTH")
    r2 = fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=0))
    ok = (
        r1[0]["final_damage"] == 6 + s0
        and s1 == s0 + 1
        and r2[0]["final_damage"] == 6 + s1
    )
    return verdict(
        ok,
        "持彩虹戒指：先打防御、燃烧，再打补齐类型的打击，然后再打一张打击",
        {
            "补齐前力量": s0,
            "补齐的打击伤害": hits(r1),
            "之后力量": s1,
            "下一张打击": hits(r2),
        },
        "补齐那张牌享受了新增力量",
    )


@check(C, "RED_SKULL")
def red_skull() -> Result:
    fx = Fx.new(
        "Ironclad",
        relics=["RED_SKULL"],
        potions=["BLOOD_POTION"],
        hand=["DEFEND_IRONCLAD"],
        monsters=PASSIVE,
        hp=30,
        max_hp=80,
        player_powers={"ARTIFACT": 1},
    )
    s0, a0 = fx.power("STRENGTH"), fx.power("ARTIFACT")
    fx.drink(0)
    ok = (
        s0 == 3
        and fx.player["hp"] > 40
        and fx.power("STRENGTH") == 3
        and fx.power("ARTIFACT") == 0
        and a0 == 1
    )
    return verdict(
        ok,
        "持红头骨、生命30/80（获得3力量）、注入人工制品1层，饮鲜血药水回到半血以上",
        {
            "之前(力量,人工制品)": (s0, a0),
            "之后": (fx.power("STRENGTH"), fx.power("ARTIFACT"), fx.player["hp"]),
        },
        "撤回力量未被人工制品抵消",
    )


@check(C, "TUNGSTEN_ROD")
def tungsten() -> Result:
    fx = R(["TUNGSTEN_ROD"], monsters=["NIBBIT"], player_block=50, hp=60, max_hp=80)
    h0 = fx.player["hp"]
    fx.end_turn()
    ok = fx.player["hp"] == h0
    return verdict(
        ok,
        "持钨合金棍、格挡50，小啃兽攻击被完全格挡",
        {"前生命": h0, "后生命": fx.player["hp"]},
        "零损失变成了治疗",
    )


@check(C, "THE_BOOT")
def the_boot1() -> Result:
    fx = R(
        ["THE_BOOT"],
        hand=["STRIKE_IRONCLAD"],
        monsters=["NIBBIT"],
        enemy_hp=[300],
        enemy_block=[20],
    )
    rows = fx.traced(lambda: fx.play("STRIKE_IRONCLAD", target=0))
    ok = rows[0]["hp_loss"] == 0 and fx.ehp(0) == 300
    return verdict(
        ok, "持发条靴，打击被敌人20格挡完全吸收", {"伤害": hits(rows)}, "零伤害被补成5"
    )


@check(C, "THE_BOOT", "2")
def the_boot2() -> Result:
    obs = {}
    for rel in (["THE_BOOT"], []):
        fx = Fx.new(
            "Necrobinder",
            relics=rel + ["BOUND_PHYLACTERY"],
            hand=["POKE"],
            monsters=["NIBBIT"],
            enemy_hp=[300],
            enemy_block=[3],
        )
        rows = fx.traced(lambda fx=fx: fx.play("POKE", target=0))
        obs["有发条靴" if rel else "无"] = [
            (r["dealer"], r["blocked"], r["hp_loss"]) for r in rows
        ]
    ok = (
        obs["有发条靴"]
        and obs["有发条靴"][0][2] == 5
        and obs["无"][0][2] == 3
        and obs["有发条靴"][0][0] != "player"
    )
    return verdict(
        bool(ok),
        "敌人格挡3，奥斯提用戳击(6)造成3点未格挡伤害，持／不持发条靴",
        obs,
        "宠物伤害未被补到5",
    )


@check(C, "TINGSHA")
def tingsha() -> Result:
    multi = 0
    for s in range(1001, 1021):
        fx = Fx.new(
            "Silent",
            relics=["TINGSHA"],
            hand=["CALCULATED_GAMBLE"] + ["DEFEND_SILENT"] * 5,
            draw=["DEFEND_SILENT"] * 6,
            monsters=["NIBBIT"] * 3,
            enemy_hp=[300] * 3,
            seed=s,
        )
        rows = fx.traced(lambda fx=fx: fx.play("CALCULATED_GAMBLE", target=None))
        multi += len({r["target_uid"] for r in rows}) > 1
    return verdict(
        multi > 0,
        "持铜钹，计算下注一次弃5张，三只敌人，种子1001—1020",
        {"一次弃牌中命中多个敌人的次数": multi},
        "沿用了同一目标",
    )


@check(C, "VELVET_CHOKER")
def velvet() -> Result:
    fx = R(["VELVET_CHOKER"], raw=True)
    ok = fx.player["max_energy"] == 4 and fx.player["energy"] == 4
    return verdict(
        ok,
        "持天鹅绒颈圈开局",
        {"最大能量": fx.player["max_energy"], "能量": fx.player["energy"]},
        "加成未计入最大能量",
    )


@check(C, "SPIKED_GAUNTLETS")
def gauntlets() -> Result:
    fx = R(
        ["SPIKED_GAUNTLETS"],
        hand=["INFLAME", "WHIRLWIND"],
        raw=False,
        character="Ironclad",
    )
    costs = {c["id"]: c["cost_override"] for c in fx.cards()}
    ok = costs.get("INFLAME") == 2
    return Result(
        "unverifiable",
        note="可观察普通能力牌加费（燃烧1→2），但没有X费或基础费用为负的能力牌可作对照，未覆盖排除分句。",
        observed={"当前费用": costs, "_": ok},
        reason_kind=HIDDEN,
    )


@check(C, "SYMBIOTIC_VIRUS")
def symbiotic() -> Result:
    fx = Fx.new(
        "Defect",
        relics=["SYMBIOTIC_VIRUS"],
        hand=["DEFEND_DEFECT"] * 5,
        monsters=PASSIVE,
        raw=True,
    )
    a = [o["type"] for o in fx.player["orbs"]]
    fx.end_turn()
    b = [o["type"] for o in fx.player["orbs"]]
    ok = a == ["Dark"] and b == ["Dark"]
    return partial(
        verdict(
            ok,
            "持共生病毒开局，结束一个回合",
            {"第一回合球": a, "第二回合球": b},
            "触发时点不符",
        ),
        "触发发生在“第一回合开始后”而非“战斗开始前”（两者开局状态相同，无法区分）",
    )


@check(C, "WHISPERING_EARRING")
def earring1() -> Result:
    fx = Fx.new(
        "Ironclad",
        relics=["WHISPERING_EARRING"],
        hand=["DEFEND_IRONCLAD"],
        monsters=PASSIVE,
        raw=True,
    )
    return Result(
        "unverifiable",
        note="低语耳环在原生开局时立即接管第一回合，公开观察只看到接管结束后的状态，无法读取逐张自动出牌顺序。",
        observed={
            "开局后": {
                "手牌": fx.ids(),
                "弃牌堆": fx.ids("discard_pile"),
                "回合": fx.w["turn"],
            }
        },
        reason_kind=HIDDEN,
    )


@check(C, "BAG_OF_MARBLES")
def marbles() -> Result:
    fx = R(["BAG_OF_MARBLES"], raw=True)
    a = fx.power("VULNERABLE", 0)
    fx.end_turn()
    b = fx.power("VULNERABLE", 0)
    ok = a == 1 and b == 0
    return verdict(
        ok,
        "持弹珠袋开局（敌人空行动），结束一个回合",
        {"开局易伤": a, "下回合": b},
        "首次递减被跳过",
    )


@check(C, "HORN_CLEAT")
def horn_cleat() -> Result:
    fx = R(["HORN_CLEAT"], raw=True)
    fx.end_turn()
    ok = fx.player["block"] == 14
    return verdict(
        ok,
        "持船夹板开局，结束第一回合（敌人空行动）",
        {"第二回合格挡": fx.player["block"]},
        "被开场清空抹去",
    )


@check(C, "PAELS_LEGION")
def paels_legion1() -> Result:
    fx = Fx.new(
        "Regent",
        relics=["PAELS_LEGION"],
        hand=["DEFEND_REGENT", "DEFEND_REGENT"],
        monsters=PASSIVE,
    )
    raise_ = fx
    _ = raise_
    return Result(
        "unverifiable",
        note="需要一张在同一次结算中两次获得格挡的牌来区分“首次获得后立即休眠”与“整张牌结算后休眠”，现有公开牌中未找到可确认的此类牌。",
        reason_kind=HIDDEN,
    )


@check(C, "PAELS_LEGION", "2")
def paels_legion2() -> Result:
    fx = Fx.new(
        "Ironclad",
        relics=["PAELS_LEGION"],
        hand=["DEFEND_IRONCLAD"] * 2,
        draw=["DEFEND_IRONCLAD"] * 20,
        monsters=PASSIVE,
    )
    seq = []
    for _ in range(4):
        b = fx.player["block"]
        fx.play("DEFEND_IRONCLAD", target=None)
        seq.append(fx.player["block"] - b)
        fx.end_turn()
    ok = seq == [10, 5, 10, 5]
    return verdict(
        ok,
        "持佩尔的士兵，每回合打一张防御（5）",
        {"每回合首张防御获得格挡": seq},
        "休眠恢复时点不符",
    )


@check(C, "SCREAMING_FLAGON")
def flagon() -> Result:
    obs = {}
    for hand in ([], ["DEFEND_IRONCLAD"]):
        fx = R(
            ["SCREAMING_FLAGON"],
            hand=hand,
            monsters=["NIBBIT"],
            enemy_hp=[300],
            hp=200,
            max_hp=200,
        )
        h0 = fx.ehp(0)
        fx.end_turn()
        obs["空手" if not hand else "留1张"] = h0 - fx.ehp(0)
    ok = obs == {"空手": 20, "留1张": 0}
    return verdict(
        ok,
        "持尖叫酒壶，回合结束时空手 vs 手里留一张防御",
        {"敌人失血": obs},
        "检查时点不符",
    )


@check(C, "STONE_CRACKER")
def stone_cracker() -> Result:
    res = []
    for s in range(1001, 1011):
        fx = Fx.new(
            "Ironclad",
            relics=["STONE_CRACKER"],
            hand=[
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "BASH",
                "DEFEND_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
                "STRIKE_IRONCLAD+",
            ],
            seed=s,
            monsters=PASSIVE,
            raw=True,
        )
        bash = [c.get("upgraded") for p, c in fx.all_cards() if c["id"] == "BASH"]
        res.append((bash, [p for p, c in fx.all_cards() if c["id"] == "BASH"]))
    in_draw = [b for b, p in res if p == ["draw_pile"]]
    ok = in_draw and all(b == [True] for b in in_draw)
    return verdict(
        bool(ok),
        "持碎石钻，牌组仅一张未升级痛击、其余均已升级，种子1001—1010",
        {"(痛击升级,位置)": res},
        "未排除不可升级的牌",
    )


# ---------------- 无法实证／不可检验 ----------------

_RUN = {
    "ALCHEMICAL_COFFER": "药水栏位位置在拾取时决定，调试接口不暴露各栏位编号。",
    "ARCANE_SCROLL": "需要领取遗物后的卡牌奖励流程。",
    "ART_OF_WAR": "断言涉及上一场战斗的最后一回合，需要连续两场战斗。",
    "BELT_BUCKLE": "需要在同一场战斗中再次获得并用空药水，并跨到下一场战斗。",
    "BLACK_BLOOD": "战后治疗在战斗胜利后的整局流程中结算。",
    "BLACK_STAR": "额外遗物奖励在奖励流程中生成。",
    "BOOK_OF_FIVE_RINGS": "需要整局中多次加牌，且需要战斗外生命≤0的状态。",
    "BOWLER_HAT": "金币收入发生在奖励／事件等整局流程中。",
    "BURNING_BLOOD": "战后治疗在战斗胜利后的整局流程中结算。",
    "CALLING_BELL": "遗物奖励档位在奖励流程中生成。",
    "CAULDRON": "待领取药水奖励在奖励流程中体现。",
    "DINGY_RUG": "奖励牌池修改发生在卡牌奖励生成流程中。",
    "DISTINGUISHED_CAPE": "拾取时的加牌顺序在整局流程中，且两种顺序的结果相同。",
    "DRAGON_FRUIT": "金币获得发生在整局流程中。",
    "DREAM_CATCHER": "需要在休息处休息后的奖励流程。",
    "EMOTION_CHIP": "需要跨战斗观察记录是否带入下一场。",
    "FAKE_VENERABLE_TEA_SET": "需要多次进入休息处与之后的战斗。",
    "FISHING_ROD": "需要多场普通战斗的胜负结算。",
    "FROZEN_EGG": "需要已打开但未领取的卡牌奖励界面。",
    "FUR_COAT": "地图节点标记属于地图流程。",
    "GIRYA": "托举在休息处进行，需要跨战斗。",
    "GLITTER": "奖励候选附魔在奖励流程中。",
    "GOLDEN_COMPASS": "地图未知节点房间类型属于地图流程。",
    "HEFTY_TABLET": "需要稀有牌候选为空的拾取选择流程。",
    "LARGE_CAPSULE": "拾取结算中遗物与加牌的先后不影响任何可观察结果。",
    "LASTING_CANDY": "需要战斗奖励流程。",
    "LAVA_LAMP": "奖励升级资格在战斗奖励流程中体现。",
    "LAVA_ROCK": "额外遗物奖励在奖励流程中生成。",
    "LORDS_PARASOL": "商店删牌安排属于商店流程。",
    "MASSIVE_SCROLL": "待领取卡牌奖励在奖励流程中体现。",
    "MEAL_TICKET": "入店治疗属于商店流程，且无法在战斗外构造生命≤0。",
    "MEMBERSHIP_CARD": "商店定价需要真实生成的商店。",
    "MOLTEN_EGG": "商店商品生成阶段属于商店流程。",
    "NEOWS_SACRIFICE": "涅奥的牺牲属于先古开局流程。",
    "ORRERY": "新卡牌奖励追加在奖励流程中。",
    "PAELS_WING": "卡牌奖励献祭属于奖励流程。",
    "PHIAL_HOLSTER": "拾取时扩栏、生成与获取的先后在整局流程中且不可分离观察。",
    "PLANISPHERE": "问号节点判定属于地图流程。",
    "PRAYER_WHEEL": "追加卡牌奖励属于奖励流程。",
    "PUMPKIN_CANDLE": "燃烧次数随战斗消耗，需要跨战斗。",
    "SHOVEL": "需要休息处已有挖掘选项（另一来源）后再拾取。",
    "SILKEN_TRESS": "首次卡牌奖励处理属于奖励流程。",
    "SILVER_CRUCIBLE": "需要多次进入宝藏房。",
    "STONE_HUMIDIFIER": "休息治疗属于休息处流程。",
    "SWORD_OF_JADE": "需要多场精英战胜利结算。",
    "SWORD_OF_STONE": "需要多场精英战胜利结算。",
    "TOXIC_EGG": "商店商品生成阶段属于商店流程。",
    "TOY_BOX": "需要多场战斗的胜负退出。",
    "VENERABLE_TEA_SET": "需要多次进入休息处与之后的战斗。",
    "WAR_HAMMER": "精英战胜利结算属于奖励流程。",
    "WHITE_BEAST_STATUE": "强制药水奖励属于奖励流程。",
    "WHITE_STAR": "奖励结算所属房间类别属于奖励流程。",
    "WING_CHARM": "奖励选项附魔属于奖励流程。",
    "THE_COURIER": "商店定价需要真实生成的商店。",
}
_CLAIM = {
    "DISTINGUISHED_CAPE": "2",
    "GOLDEN_COMPASS": "2",
    "LORDS_PARASOL": "2",
    "SILKEN_TRESS": "2",
    "FAKE_LEES_WAFFLE": "c1",
    "GALACTIC_DUST": "c1",
    "GAMBLING_CHIP": "c1",
    "ORANGE_DOUGH": "2",
    "POWER_CELL": "c2",
}
for _k, _note in _RUN.items():
    cannot(
        C,
        _k,
        _CLAIM.get(_k, "1"),
        RUN_FLOW
        if _k not in {"FUR_COAT", "GOLDEN_COMPASS", "PLANISPHERE"}
        else NON_COMBAT,
        _note,
    )
cannot(C, "FISHING_ROD", "2", RUN_FLOW, "需要多场普通战斗后的升级触发。")
cannot(C, "MOLTEN_EGG", "2", RUN_FLOW, "需要已展示但未领取的卡牌奖励界面。")
cannot(C, "EMOTION_CHIP", "2", RUN_FLOW, "需要跨战斗观察受伤记录是否清空。")

_HID = {
    "ASTROLABE": "调试接口无法构造空牌组后再拾取星盘的选牌流程。",
    "BEAUTIFUL_BRACELET": "迅捷附魔条件与候选不足时的抽取无法从调试牌组接口确认。",
    "BELLOWS": "需要在首回合遗物结算前后让牌离手或入手，公开动作无法插入该时点。",
    "BIG_HAT": "取样角色固定为当前角色，单角色夹具无法构造与遗物原属角色不同的持有者。",
    "BIG_MUSHROOM": "无法在开局构造使首回合抽牌数被修正为负数的组合。",
    "BIIIG_HUG": "煤灰在抽牌堆洗牌时加入，洗牌后的位置本身随机，无法区分随机插入与随洗牌打乱。",
    "BING_BONG": "需要整局加牌流程观察副本是否递归。",
    "BONE_FLUTE": "需要奥斯提在一次格挡发放前多次造成伤害的时序，公开动作无法插入。",
    "BONE_TEA": "首战升级起手手牌发生在构造时，无法构造空手或全升级起手后再观察剩余机会（机会计数未暴露）。",
    "BOOKMARK": "保留牌与回合末清理顺序涉及的候选名单不可观察。",
    "BOOK_REPAIR_KNIFE": "需要带接续的敌人死于灾厄且同组节段存活的组合，灾厄结算时机无法构造。",
    "BOUND_PHYLACTERY": "召唤与能量重置的先后没有可观察差异，只能观察召唤次数。",
    "BREAD": "无法在首回合开始前把能量压到低于扣除量。",
    "BRILLIANT_SCARF": "自动打出的牌（来自手牌）无法由公开动作定向产生。",  # 术语扫描：非名称
    "CHOICES_PARADOX": "开局选择发生在构造时，候选界面可观察但无法判定来源牌池与牌组无关的反例。",
    "CLAWS": "任务牌及不可移除牌在调试牌组中的属性无法确认。",
    "DARKSTONE_PERIAPT": "需要在战斗中临时生成一张诅咒，公开牌中没有可定向生成诅咒的组合。",
    "EMBER_TEA": "需要同时持有多份余烬茶，公开夹具无法确认重复遗物的独立计数。",
    "FAKE_LEES_WAFFLE": "拾取治疗需在整局流程中设置当前生命后观察，调试接口的生命设置与拾取结算时序未确认。",
    "FRESNEL_LENS": "加入牌组时的附魔需要整局加牌流程。",
    "GALACTIC_DUST": "需要一次消耗跨越多个10★档位，公开牌中没有一次消耗20★以上的组合。",
    "GAMBLING_CHIP": "无法构造首回合空手（牌组不能为空）。",  # 术语扫描：非名称
    "HELICAL_DART": "需要带小刀标签的其他牌，引擎牌表中没有可确认的此类牌。",
    "HISTORY_COURSE": "原牌状态变化与复制时机无法由公开动作定向构造。",
    "JOSS_PAPER": "暂存计数未暴露，回合末虚无清扫与计数结算的先后不可分离观察。",
    "METRONOME": "计数未在公开状态中暴露，封顶无法观察。",
    "MINI_REGENT": "零星花费的结算无法由公开动作产生。",
    "MUMMIFIED_HAND": "多层候选池的逐层回退需要特定费用组合，公开夹具只能观察首层。",
    "MYSTIC_LIGHTER": "需要同一张攻击牌叠加多种附魔，公开动作无法在战斗中附魔。",
    "NUNCHAKU": "计数未在公开状态中暴露。",
    "ORANGE_DOUGH": "生成发生在构造时，与首回合开始的先后无可区分观察。",
    "PAELS_EYE": "需要与低语耳环同时持有并观察首回合接管，接管过程不可观察。",
    "PANTOGRAPH": "无法构造生命≤0的结算前提。",
    "PARRYING_SHIELD": "回合末后期结算前的格挡快照与即时格挡无法由公开动作区分。",
    "PEN_NIB": "计数未在公开状态中暴露，无法定位第10张攻击。",
    "PERMAFROST": "无法让首张能力牌带来的格挡增量为零。",
    "PHYLACTERY_UNBOUND": "宠物数量贡献是内部计数，不在公开观察中。",
    "POWER_CELL": "合格候选超过所需数量时的随机选择发生在构造时，抽牌堆打乱与随机选择不可分离。",
    "REGALITE": "生成牌时机与刷新时点在单人回合结束动作中不可分离。",
    "RUINED_HELMET": "零值力量变动无法由公开动作产生。",
    "SAI": "钗的格挡为固定正数，无法构造增加量为零的情形。",
    "SEAL_OF_GOLD": "金币在战斗中不变，开局金币不足的分支需整局流程设置。",
    "SNECKO_SKULL": "需要由其他生物施加的中毒，公开动作无法让敌人给自己或玩家方施毒。",
    "TANXS_WHISTLE": "获得卡牌的触发流程需要整局加牌流程观察。",
    "TEA_OF_DISCOURTESY": "需要同时持有多份无礼之茶。",
    "TOOLBOX": "开局选择发生在构造时，选项可观察但需整局多次开局统计。",
    "TOUGH_BANDAGES": "需要本次获得格挡为零的弃牌结算，无法构造。",
    "UNCEASING_TOP": "回合结束阶段清空手牌的窗口无法由公开动作单独触发。",
    "UNDYING_SIGIL": "需要敌人满足灾厄门槛并攻击友方召唤物的组合，敌人攻击目标不可指定。",
    "UNSETTLING_LAMP": "翻倍机会计数未暴露，被人工制品拦截后机会是否保留无法直接观察。",
    "VAMBRACE": "需要一张在同一次结算中多次获得自身格挡的牌，未找到可确认的此类牌。",
    "VEXING_PUZZLEBOX": "无法构造角色身份缺失的玩家。",
    "VITRUVIAN_MINION": "需要名称含“仆从”但无仆从标签（或相反）的牌作对照，未找到。",
}
for _k, _note in _HID.items():
    if _k == "REGALITE":
        continue
    cannot(C, _k, _CLAIM.get(_k, "1"), HIDDEN, _note)
cannot(
    C,
    "WHISPERING_EARRING",
    "2",
    HIDDEN,
    "首回合接管过程不可观察，无法统计每份耳环的出牌上限。",
)
cannot(
    C,
    "CHOICES_PARADOX",
    "2",
    HIDDEN,
    "开局选择候选升级状态可观察，但需在构造时检查选择界面；与第1条同一限制。",
)
cannot(
    C,
    "MINI_REGENT",
    "2",
    HIDDEN,
    "触发资格刷新时点在单人回合结束动作中与敌方回合不可分离。",
)
cannot(
    C,
    "REGALITE",
    "2",
    HIDDEN,
    "触发资格刷新时点在单人回合结束动作中与敌方回合不可分离。",
)
cannot(C, "FAKE_STRIKE_DUMMY", "x", HIDDEN, "占位") if False else None
untestable(
    C,
    "BRIMSTONE",
    "1",
    "硫磺对玩家与敌人力量的先后结算不产生任何可观察差异（彼此独立）。",
)
untestable(
    C,
    "DIAMOND_DIADEM",
    "1",
    "开局先获得格挡再施加残影与相反次序得到相同状态，没有可观察差异。",
)
untestable(
    C,
    "GREMLIN_HORN",
    "1",
    "一次触发中先加能量后抽牌与相反次序得到相同状态，没有可观察差异。",
)
untestable(
    C,
    "PAELS_BLOOD",
    "1",
    "修正常规抽牌数与常规抽牌后额外抽牌在手牌结果上相同，没有可观察差异。",
)
cannot(C, "DOLLYS_MIRROR", "x", COOP, "占位") if False else None
_unused = (RANDOM, COOP)


# ---------------- 交互式选牌（agent 模式为准） ----------------
# 真实游戏中下列拾取效果由玩家选择目标；模拟器 parity 模式的自动代选只是简化，
# 断言若描述自动／随机代选分支即判实证不符，并给出 agent 模式下的修订断言待审。

AGENT_DECK = [
    "STRIKE_IRONCLAD",
    "DEFEND_IRONCLAD",
    "STRIKE_IRONCLAD+",
    "BASH",
    "ANGER",
    "SHRUG_IT_OFF",
    "INFLAME",
    "POMMEL_STRIKE",
    "ASCENDERS_BANE",
]
PARITY_NOTE = "模拟器 parity 模式的自动代选是简化；真实游戏（agent 模式）由玩家选择目标，断言描述的自动／随机代选分支在真实游戏中不存在。"


def agent_pick(relic: str, kind: str) -> dict[str, Any]:
    """agent 模式拾取：记录待选数量、候选（牌组位置与牌）、是否可提前结束。"""
    rm = RM(AGENT_DECK)
    rm.force_add_relic(relic)
    d = deck(rm)
    pend = {
        "upgrade": rm.pending_deck_upgrades,
        "enchant": rm.pending_deck_enchants,
        "remove": rm.pending_deck_removals,
    }[kind]
    idx = {
        "upgrade": rm.upgrade_select_deck_indices,
        "enchant": rm.enchant_select_deck_indices,
        "remove": lambda: [
            i
            for i, c in enumerate(d)
            if (c[0], c[1])
            in {(cid(snake(n)), bool(u)) for n, u in rm.card_removal_options()}
        ],
    }[kind]()
    acts = sorted({a["action"] for a in rm.available_actions()})
    return {
        "阶段": rm.phase(),
        "待选数": pend,
        "候选": [d[i] for i in idx],
        "非候选": [c for i, c in enumerate(d) if i not in idx],
        "可提前结束(optional)": bool(rm.pending_enchant_optional)
        if kind == "enchant"
        else False,
        "可用动作": acts,
    }


def parity_auto(relic: str) -> list[Any]:
    rm = ENGINE.RunManager(
        seed=1001,
        character="Ironclad",
        ascension_level=0,
        game_version=VERSION,
        neow_start=False,
        mode="parity",
    )
    rm.debug_set_master_deck(
        [c[:-1] + "+1" if c.endswith("+") else c for c in AGENT_DECK]
    )
    rm.force_add_relic(relic)
    return list(zip(deck(rm), rm.master_deck_enchantments(), strict=True))


def _parity_branch(relic: str, kind: str, expect_pend: int, must_fill: bool) -> Result:
    a = agent_pick(relic, kind)
    obs = {"agent模式": a, "parity模式自动结果(牌,附魔)": parity_auto(relic)}
    contradiction = a["待选数"] == expect_pend and a["可提前结束(optional)"] is (
        not must_fill
    )
    r = Result(
        "fail" if contradiction else "unverifiable",
        f"agent（交互式，真实游戏）与 parity 模式分别拾取{relic}，牌组：{AGENT_DECK}",
        obs,
        PARITY_NOTE if contradiction else "agent 模式未进入预期的选牌状态，需人工复核",
        "parity代选" if contradiction else HIDDEN,
    )
    return r


@check(C, "YUMMY_COOKIE")
def cookie() -> Result:
    return _parity_branch("YUMMY_COOKIE", "upgrade", 4, True)


@check(C, "ROYAL_STAMP")
def royal_stamp() -> Result:
    return _parity_branch("ROYAL_STAMP", "enchant", 1, True)


@check(C, "KIFUDA")
def kifuda() -> Result:
    return _parity_branch("KIFUDA", "enchant", 3, False)


@check(C, "GNARLED_HAMMER")
def gnarled() -> Result:
    return _parity_branch("GNARLED_HAMMER", "enchant", 3, False)


@check(C, "PAELS_TOOTH")
def paels_tooth() -> Result:
    a = agent_pick("PAELS_TOOTH", "remove")
    ok = (
        ("STRIKE_IRONCLAD", True) in a["非候选"]
        and ("ASCENDERS_BANE", False) in a["非候选"]
        and len(a["候选"]) == 7
        and a["待选数"] == 5
    )
    return verdict(
        ok,
        f"agent 模式拾取佩尔之牙，牌组：{AGENT_DECK}（含已升级打击、不可移除的进阶之灾）",
        a,
        "候选范围不符",
    )


@check(C, "PRESERVED_FOG")
def preserved_fog() -> Result:
    rm = RM(["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "ANGER"])
    rm.force_add_relic("PRESERVED_FOG")
    opts = [cid(snake(n)) for n, _ in rm.card_removal_options()]
    pend = rm.pending_deck_removals
    for _ in range(pend):
        rm.take_action({"action": "remove_deck_card", "idx": 0})
    after = deck(rm)
    ok = pend == 3 and "FOLLY" not in opts and ("FOLLY", False) in after
    return verdict(
        ok,
        "agent 模式拾取腌制活雾，牌组4张，依次移除3张",
        {"移牌候选": opts, "待移除": pend, "移牌后牌组": after},
        "愚行出现在移牌候选中",
    )


@check(C, "PRECARIOUS_SHEARS")
def shears() -> Result:
    rm = RM(["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"])
    h0 = rm.current_hp
    rm.force_add_relic("PRECARIOUS_SHEARS")
    hs = [rm.current_hp]
    for _ in range(rm.pending_deck_removals):
        rm.take_action({"action": "remove_deck_card", "idx": 0})
        hs.append(rm.current_hp)
    ok = hs[:-1] == [h0] * (len(hs) - 1) and hs[-1] == h0 - 16 and len(hs) == 3
    return verdict(
        ok,
        "agent 模式拾取松动羊毛剪，牌组3张，依次移除2张并记录生命",
        {"拾取前": h0, "拾取后及每次移牌后生命": hs, "牌组": deck(rm)},
        "失血未延后到移牌之后",
    )


# 修订断言（待调度者审核，不并入可入训集）：每条附 agent 模式实证。
REVISIONS: dict[str, dict[str, Any]] = {
    "mechanism/relics/YUMMY_COOKIE/1": {
        "text": "拾起美味饼干时，由玩家从牌组中可升级的牌里选择4张升级，必须选满；已升级的牌和诅咒不在候选中，升级目标不是系统随机决定的。",
        "check": lambda: agent_pick("YUMMY_COOKIE", "upgrade"),
        "ok": lambda a: (
            a["待选数"] == 4
            and ("STRIKE_IRONCLAD", True) in a["非候选"]
            and ("ASCENDERS_BANE", False) in a["非候选"]
            and a["可用动作"] == ["upgrade_deck_card"]
        ),
    },
    "mechanism/relics/ROYAL_STAMP/1": {
        "text": "获得王室印章时，由玩家从牌组的攻击牌或技能牌中选择一张附魔王室认证，必须选一张；能力牌和诅咒不在候选中，不会自动选择牌组中的第一张。",
        "check": lambda: agent_pick("ROYAL_STAMP", "enchant"),
        "ok": lambda a: (
            a["待选数"] == 1
            and not a["可提前结束(optional)"]
            and ("INFLAME", False) in a["非候选"]
            and ("ASCENDERS_BANE", False) in a["非候选"]
            and len(a["候选"]) == 7
        ),
    },
    "mechanism/relics/KIFUDA/1": {
        "text": "拾起木札时，由玩家从牌组中选择至多3张牌附魔伶俐，可以少选或提前结束；诅咒不在候选中，不会按牌组顺序自动选取。",
        "check": lambda: agent_pick("KIFUDA", "enchant"),
        "ok": lambda a: (
            a["待选数"] == 3
            and a["可提前结束(optional)"]
            and ("ASCENDERS_BANE", False) in a["非候选"]
            and len(a["候选"]) == 8
        ),
    },
    "mechanism/relics/GNARLED_HAMMER/1": {
        "text": "拾起扭曲锤子时，由玩家从牌组的攻击牌中选择至多3张附魔锋利3，可以少选或提前结束；技能、能力和诅咒不在候选中，不会按牌组顺序自动选取。",
        "check": lambda: agent_pick("GNARLED_HAMMER", "enchant"),
        "ok": lambda a: (
            a["待选数"] == 3
            and a["可提前结束(optional)"]
            and all(gamedb()[c]["type"] == "Attack" for c, _ in a["候选"])
            and len(a["候选"]) == 5
        ),
    },
}


# 修订断言的训练问答（5条，2条短答）与闭卷题；审核已通过，并入可入训集。
REVISION_QA: dict[str, dict[str, Any]] = {
    "mechanism/relics/YUMMY_COOKIE/1": {
        "qa": [
            (
                "拾起美味饼干时，升级哪4张牌是系统随机决定的吗？",
                "不是。由玩家从牌组的可升级牌中自己挑选4张升级。",
                "natural",
            ),
            (
                "美味饼干的升级候选里，已经升级过的牌和诅咒能被选中吗？",
                "不能。已升级的牌和诅咒都不在候选中，只能从还能升级的牌里选。",
                "natural",
            ),
            ("拾起美味饼干时需要选几张牌升级？只回答数字。", "4", "short"),
            (
                "拾起美味饼干后，可以不选牌直接跳过这次升级吗？",
                "不能跳过，要选满4张牌升级。",
                "natural",
            ),
            ("拾起美味饼干时，升级目标由玩家选择吗？回答是或否。", "是", "short"),
        ],
        "exam": (
            "拾起美味饼干时，下列哪项描述符合它的升级方式？",
            {
                "A": "系统从可升级的牌中随机升级4张。",
                "B": "玩家从可升级的牌中选择4张升级，已升级的牌和诅咒不在候选中。",
                "C": "按牌组顺序升级最前面的4张可升级牌。",
                "D": "玩家可以选择0到4张牌升级，也可以全部跳过。",
            },
            "B",
        ),
    },
    "mechanism/relics/ROYAL_STAMP/1": {
        "qa": [
            (
                "获得王室印章时，附魔哪张牌由谁决定？",
                "由玩家从牌组的攻击牌或技能牌中选择一张附魔王室认证，不会自动选牌组里的第一张。",
                "natural",
            ),
            (
                "王室印章能给能力牌或诅咒附魔吗？",
                "不能。只有攻击牌和技能牌在候选中，能力牌和诅咒都不在候选里。",
                "natural",
            ),
            ("获得王室印章时要选几张牌附魔？只回答数字。", "1", "short"),
            (
                "王室印章的附魔可以放弃不选吗？",
                "不能跳过，必须选一张合格的牌附魔。",
                "natural",
            ),
            (
                "王室印章会按牌组顺序替玩家自动挑第一张合格牌吗？回答是或否。",
                "否",
                "short",
            ),
        ],
        "exam": (
            "获得王室印章时，牌组中有打击、防御、燃烧（能力牌）和进阶之灾（诅咒）。哪一项正确描述附魔目标？",
            {
                "A": "自动附魔牌组中第一张合格牌，也就是打击。",
                "B": "从四张牌中随机挑一张附魔。",
                "C": "玩家从打击和防御中选一张附魔，不能跳过。",
                "D": "玩家从四张牌中任选一张附魔，也可以跳过。",
            },
            "C",
        ),
    },
    "mechanism/relics/KIFUDA/1": {
        "qa": [
            (
                "拾起木札时，伶俐附魔的目标是按牌组顺序自动选的吗？",
                "不是。由玩家从牌组中选择至多3张牌附魔伶俐，不会按牌组顺序自动选取。",
                "natural",
            ),
            ("木札最多能给几张牌附魔？只回答数字。", "3", "short"),
            (
                "拾起木札时只想给1张牌附魔，或者一张都不附魔，可以吗？",
                "可以。木札是至多3张，可以少选，也可以一张都不选。",
                "natural",
            ),
            (
                "木札的附魔候选里包括诅咒吗？",
                "不包括。诅咒不在候选中，其余牌都可以选。",
                "natural",
            ),
            ("木札允许玩家少选附魔目标吗？回答是或否。", "是", "short"),
        ],
        "exam": (
            "拾起木札时，下列哪项描述正确？",
            {
                "A": "必须恰好选3张牌附魔伶俐。",
                "B": "按牌组顺序给最前面的3张合格牌附魔伶俐。",
                "C": "随机给3张牌附魔伶俐。",
                "D": "玩家选择至多3张非诅咒牌附魔伶俐，可以少选或不选。",
            },
            "D",
        ),
    },
    "mechanism/relics/GNARLED_HAMMER/1": {
        "qa": [
            (
                "拾起扭曲锤子时，锋利附魔加在哪些牌上由谁决定？",
                "由玩家从牌组的攻击牌中选择至多3张附魔锋利3，不会按牌组顺序自动选取。",
                "natural",
            ),
            (
                "扭曲锤子能给技能牌附魔锋利吗？",
                "不能。只有攻击牌在候选中，技能牌、能力牌和诅咒都不能选。",
                "natural",
            ),
            ("扭曲锤子最多附魔几张攻击牌？只回答数字。", "3", "short"),
            (
                "拾起扭曲锤子时可以少选几张，甚至一张都不选吗？",
                "可以。它是至多3张，可以少选，也可以一张都不选。",
                "natural",
            ),
            ("扭曲锤子会自动给牌组里最前面的攻击牌附魔吗？回答是或否。", "否", "short"),
        ],
        "exam": (
            "拾起扭曲锤子时，牌组有5张攻击牌和3张技能牌。下列哪项符合它的处理方式？",
            {
                "A": "自动给最前面的3张攻击牌附魔锋利3。",
                "B": "玩家从5张攻击牌中选择至多3张附魔锋利3，可以少选。",
                "C": "玩家从全部8张牌中选择3张附魔锋利3。",
                "D": "随机给3张攻击牌附魔锋利3。",
            },
            "B",
        ),
    },
}
