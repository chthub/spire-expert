"""机制知识第二批：默认18敌人样例，full=True生成116敌人教材。

只生成普通中文问答；输出格式指令由集成器添加。不写产物、不启动GPU。
"""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from itertools import pairwise
from typing import Any

from datagen.knowledge.batch2 import monster_qa as _qa
from datagen.knowledge.batch2 import monster_specs as _specs
from datagen.knowledge.batch2 import monster_support as s

Record = dict[str, Any]

# 明确写出生产状态机的语义，再以真实SpireEnv轨迹复核，避免用随机轨迹伪造唯一转移。
SPECS = _specs.SPECS

def move_name(ident: str, move: str) -> str:
    """招式按命名规则取名（terminology.move_label）：有标题用标题，无标题写意图与效果。"""
    from datagen.knowledge.batch2.monster_text import move_name as _move_name

    return _move_name(ident, move)


@lru_cache(maxsize=1)
def labels() -> dict[str, str]:
    result = {}
    for kind in ("powers", "cards"):
        for row in json.loads((s.ROOT / f"gamedb/{s.VERSION}/{kind}.json").read_text()):
            result[row["id"]] = row["name"]["zhs"]
    return result


def name_list(values: dict[str, int]) -> str:
    result = []
    for ident, count in values.items():
        name = labels().get(ident)
        if not name or re.search(r"[A-Za-z]", name):
            raise ValueError(f"缺少已审阅中文名：{ident}")
        result.append(f"{name}{count}层")
    return "、".join(result) or "无"


question_variants = _qa.question_variants


add_qa = _qa.add_qa


mcq = _qa.mcq


def validate_trace(ident: str, record: Record) -> None:
    moves = [step["before"]["enemies"][0]["move"] for step in record["steps"]]
    spec = SPECS[ident]
    if "sequence" in spec:
        assert moves[:8] == spec["sequence"], (ident, record["ascension"], moves)
    elif ident == "LEAF_SLIME_S":
        assert set(moves) <= {"BUTT", "GOOP"}
        assert all(a != b or a == "BUTT" for a, b in pairwise(moves))
    elif ident == "TWIG_SLIME_M":
        assert moves[0] == "STICKY_SHOT"
        assert all(not (a == b == "STICKY_SHOT") for a, b in pairwise(moves))
        assert set(moves) <= {"CLUMP_SHOT", "STICKY_SHOT"}
    elif ident == "FLYCONID":
        assert moves[0] in {"FRAIL_SPORES", "SMASH"}
        assert all(a != b or a == "VULNERABLE_SPORES" for a, b in pairwise(moves))
        for i, move in enumerate(moves[1:], 1):
            history = moves[:i]
            weights = {
                m: int(history[-1] != m and (not cd or m not in history[-cd:]))
                for m, cd in (
                    ("VULNERABLE_SPORES", 3),
                    ("FRAIL_SPORES", 2),
                    ("SMASH", 0),
                )
            }
            if not any(weights.values()):
                assert move == "VULNERABLE_SPORES", "零权重时回退首分支"
            else:
                assert weights[move] or move == "VULNERABLE_SPORES", (
                    "仅首分支允许随机零边界回退"
                )


def calculation(
    ident: str, ascension: int, seed: int, strength: int, block: int
) -> Record:
    env = s.fixture(ident, ascension, seed)
    # 只走公开合法动作，找到自然可达的攻击，绝不强行设置AI状态。
    for _ in range(8):
        if any(i["kind"] == "Attack" for i in s.wire(env)["encounter"][0]["intents"]):
            break
        s.end_turn(env)
    before = s.wire(env)
    power_list = [
        p for p in before["encounter"][0]["powers"] if p["name"] != "STRENGTH"
    ]
    power_list.append({"name": "STRENGTH", "amount": strength, "counter": 0})
    s.patch(
        env,
        enemy={"powers": power_list},
        player={"block": block, "powers": []},
        empty_deck=True,
    )
    opening = s.snapshot(env)
    attacks = [i for i in opening["enemies"][0]["intents"] if i["kind"] == "Attack"]
    assert len(attacks) == 1
    hit = attacks[0]
    expected = max(0, (hit["amount"] + strength) * hit.get("times", 1) - block)
    s.end_turn(env)
    closing = s.snapshot(env)
    actual = opening["player_hp"] - closing["player_hp"]
    assert actual == expected, (ident, hit, actual, expected)
    return {
        "kind": "engine_execution",
        "version": s.VERSION,
        "seed": seed,
        "ascension": ascension,
        "monsters": ident,
        "setup": {
            "enemy_strength": strength,
            "player_block": block,
            "empty_all_piles": True,
            "player_powers": [],
        },
        "before": opening,
        "after": closing,
        "expected": expected,
        "observed": actual,
        "base_damage": hit["amount"],
        "hits": hit.get("times", 1),
    }


def special_cases(
    ident: str, ascension: int = 0, *, exam: bool = False
) -> list[Record]:
    """生命阈值、苏醒和多敌人站位均通过SpireEnv的真实动作触发。"""
    cases = []
    seed = 30 if exam else 20

    def make(ids: str | list[str] = ident, **kwargs: Any) -> Any:
        return s.fixture(ids, ascension, seed, **kwargs)

    if ident == "NIBBIT":
        for count in (4,) if exam else (2, 3):
            env = make([ident] * count)
            before = s.snapshot(env)
            s.end_turn(env)
            after = s.snapshot(env)
            moves = [e["move"] for e in before["enemies"]]
            assert moves == ["SLICE"] + ["HISS"] * (count - 1)
            cases.append(
                {
                    "kind": "position",
                    "count": count,
                    "before": before,
                    "after": after,
                    "question": f"同场有{count}只小啃兽，刚开战且都存活。按从前到后的顺序，首回合各做什么？",
                    "answer": "、".join(move_name(ident, m) for m in moves) + "。",
                }
            )
    if ident == "CEREMONIAL_BEAST":
        threshold = 150 if ascension < 9 else 160
        for hp in (
            (threshold + 4,) if exam else (threshold + 7, threshold + 6, threshold + 5)
        ):
            env = make(deck=["ANGER"] * 5)
            s.end_turn(env)  # 跺地真正施加横冲直撞后再设置题面生命。
            assert s.powers(s.wire(env)["encounter"][0])["PLOW"] == threshold
            s.patch(env, enemy={"hp": hp, "block": 0})
            before = s.snapshot(env)
            s.play(env)
            after_hit = s.snapshot(env)
            triggered = hp - 6 <= threshold
            assert after_hit["enemies"][0]["move"] == ("STUN" if triggered else "PLOW")
            if triggered:
                assert "PLOW" not in after_hit["enemies"][0]["powers"]
                assert "STRENGTH" not in after_hit["enemies"][0]["powers"]
            steps = []
            for _ in range(4):
                steps.append(s.snapshot(env))
                s.end_turn(env)
            if triggered:
                assert [w["enemies"][0]["move"] for w in steps] == [
                    "STUN",
                    "BEAST_CRY",
                    "STOMP",
                    "CRUSH",
                ]
            answer = (
                "立即转为眩晕，失去横冲直撞与力量，之后依次野兽咆哮、踩踏、碾碎。"
                if triggered
                else "继续横冲直撞，尚未触发眩晕。"
            )
            cases.append(
                {
                    "kind": "hp_threshold",
                    "seed": 20,
                    "version": s.VERSION,
                    "before": before,
                    "after_hit": after_hit,
                    "steps": steps,
                    "after": s.snapshot(env),
                    "question": f"仪式兽已使用跺地、正准备横冲直撞，生命为{hp}、无格挡。用未升级愤怒造成6点实际生命损失后，会如何变招？",
                    "answer": answer,
                }
            )
    if ident == "FROG_KNIGHT":
        for maximum, hp in (
            ((203, 100),) if exam else ((200, 100), (200, 99), (201, 100), (201, 99))
        ):
            env = make()
            s.patch(env, enemy={"hp": hp, "max_hp": maximum})
            before = s.snapshot(env)
            for _ in range(3):
                s.end_turn(env)
            after = s.snapshot(env)
            charge = hp < maximum // 2
            assert after["enemies"][0]["move"] == (
                "BEETLE_CHARGE" if charge else "TONGUE_LASH"
            )
            if charge:
                s.end_turn(env)
                for _ in range(3):
                    s.end_turn(env)
                assert s.snapshot(env)["enemies"][0]["move"] == "TONGUE_LASH", (
                    "甲虫冲锋整场只一次"
                )
            cases.append(
                {
                    "kind": "hp_threshold",
                    "seed": 20,
                    "version": s.VERSION,
                    "before": before,
                    "after": after,
                    "once_checked": charge,
                    "question": f"青蛙骑士最大生命{maximum}、当前生命{hp}，本场没用过甲虫冲锋，当前正在为了女王。接下来是哪招？",
                    "answer": (
                        "甲虫冲锋，本场最多触发一次。"
                        if charge
                        else "吐舌，尚未满足甲虫冲锋的生命条件。"
                    ),
                }
            )
    if ident == "PHROG_PARASITE":
        env = make(deck=["ANGER"] * 5)
        hp = 2 if exam else 1
        s.patch(env, enemy={"hp": hp, "block": 0})
        before = s.snapshot(env)
        s.play(env)
        after = s.snapshot(env)
        alive = [e for e in after["enemies"] if e["hp"] > 0]
        assert len(alive) == 4 and all(e["kind"] == "Wriggler" for e in alive)
        assert all(e["intents"][0]["kind"] == "Stun" for e in alive)
        cases.append(
            {
                "kind": "death_summons",
                "before": before,
                "after": after,
                "question": f"异蛙寄生虫仍有初始寄生、只剩{hp}生命且无格挡，用6伤害的愤怒击杀后，战斗会立即结束吗？",
                "answer": "不会。生成4只扭动虫，它们刚出现时意图为眩晕；必须继续处理这些敌人。",
            }
        )
    if ident in {"LAGAVULIN_MATRIARCH", "SLUMBERING_BEETLE"}:
        for block in (4,) if exam else (6, 5):
            env = make(deck=["ANGER"] * 5)
            s.patch(env, enemy={"block": block})
            before = s.snapshot(env)
            s.play(env)
            after = s.snapshot(env)
            power = "ASLEEP" if ident == "LAGAVULIN_MATRIARCH" else "SLUMBER"
            expected = (
                (0 if block < 6 else 3)
                if power == "ASLEEP"
                else (2 if block < 6 else 3)
            )
            assert after["enemies"][0]["powers"].get(power, 0) == expected
            name = s.database()[ident]["name"]["zhs"]
            answer = (
                "仍然沉睡，沉睡层数不变。"
                if block == 6
                else "立即改为苏醒，移除沉睡与覆甲，空过一次再斩击。"
                if power == "ASLEEP"
                else "熟睡从3层减为2层，仍然打鼾，还不会立即出击。"
            )
            cases.append(
                {
                    "kind": "wake_damage",
                    "seed": 20,
                    "version": s.VERSION,
                    "before": before,
                    "after": after,
                    "question": f"{name}刚开战，格挡为{block}。用未升级愤怒攻击，基础伤害6、无其他增减益，睡眠状态如何变化？",
                    "answer": answer,
                }
            )
    if ident == "SLUMBERING_BEETLE" and not exam:
        env = make(deck=["ANGER"] * 5)
        s.patch(env, enemy={"block": 0})
        before = s.snapshot(env)
        for _ in range(3):
            s.play(env)
        after = s.snapshot(env)
        assert after["enemies"][0]["move"] == "WAKE_UP_MOVE"
        hp_before = after["player_hp"]
        s.end_turn(env)
        awake = s.snapshot(env)
        assert awake["player_hp"] == hp_before
        assert awake["enemies"][0]["move"] == "ROLL_OUT_MOVE"
        assert "PLATING" not in awake["enemies"][0]["powers"]
        cases.append(
            {
                "kind": "wake_damage",
                "before": before,
                "after": after,
                "awake": awake,
                "question": "熟睡甲虫有3层熟睡、无格挡，在同一个玩家回合被三次愤怒分别打出生命损失，接下来立刻出击吗？",
                "answer": "先进入苏醒的眩晕回合，这次不攻击并移除覆甲，下一次敌方行动才出击。",
            }
        )
    for case in cases:
        case.update(seed=seed, ascension=ascension, version=s.VERSION)
    return cases


def _observed_moves(records: list[Record]) -> dict[str, Record]:
    result = {}
    for record in records:
        for step in record["steps"]:
            result.setdefault(step["before"]["enemies"][0]["move"], step)
    return result


action_numbers = _qa.action_numbers


action_detail = _qa.action_detail


def _numeric_summary(ident: str, traces: list[Record]) -> str:
    from datagen.knowledge.batch2.monster_text import number_table

    return number_table(ident)


def _entity(ident: str, index: int) -> Record:
    spec = SPECS[ident]
    name = s.database()[ident]["name"]["zhs"]
    traces = [s.trace(ident, a) for a in range(11)]
    for r in traces:
        validate_trace(ident, r)
        low, high = s.hp_bounds(ident, r["ascension"])
        assert low <= r["opening"]["enemies"][0]["hp"] <= high
    random_traces = []
    if spec.get("random"):
        random_traces = [
            s.trace(ident, a, seed, 12) for a in (0, 9) for seed in range(21, 29)
        ]
        for r in random_traces:
            validate_trace(ident, r)
    specials = special_cases(ident)
    special_audits = [case for a in range(1, 11) for case in special_cases(ident, a)]
    heldout_specials = special_cases(ident, 9, exam=True)
    sources = s.source_bundle(ident, spec["module"], spec.get("extra", ()))
    from datagen.knowledge.batch2 import monster_text

    numeric = _numeric_summary(ident, traces)
    qa: list[Record] = []
    exams: list[Record] = []
    add_qa(qa, f"{name}的行动顺序和变招条件是什么？", spec["rule"], "transitions")
    add_qa(
        qa,
        f"{name}各招式有什么效果，需要注意哪些隐藏机制？",
        spec["effects"] + "\n" + monster_text.natural_numbers(ident),
        "effects",
    )
    if not spec.get("random"):
        for n in () if len(specials) >= 3 else (3,) if specials else (3, 6):
            step = traces[0]["steps"][n - 1]
            move = move_name(ident, step["before"]["enemies"][0]["move"])
            add_qa(
                qa,
                f"进阶0的{name}从开战起始终没有被攻击，玩家不出牌、仅结束回合。第{n}次敌方行动是哪招？",
                f"第{n}次是{move}。" + action_detail(step) + spec["rule"],
                f"turn_{n}",
                action_numbers=action_numbers(step),
                ascension=0,
                enemy_turn=n,
            )
        chosen = traces[0]["steps"][3]
        previous = move_name(ident, chosen["before"]["enemies"][0]["move"])
        following = move_name(ident, chosen["after"]["enemies"][0]["move"])
        following_step = traces[0]["steps"][4]
        assert chosen["after"] == following_step["before"], (
            "下一次意图必须对应下一次真实行动"
        )
        # 给出完整前情，避免生命周期状态或历史计数造成歧义。
        if len(specials) < 3:
            add_qa(
                qa,
                f"进阶0的{name}开战后没受攻击，玩家一直空过。当前是第4次敌方行动，意图为{previous}；执行后下次意图是什么？",
                f"下一次是{following}。" + action_detail(following_step),
                "next_intent",
                action_numbers=action_numbers(following_step),
                ascension=0,
                enemy_turn=5,
            )
        exam_n = 5
        exam_move = move_name(
            ident, traces[9]["steps"][exam_n - 1]["before"]["enemies"][0]["move"]
        )
        exams.append(
            mcq(
                f"进阶9，玩家不出牌且从未攻击它。{name}第5回合做什么？",
                exam_move,
                [move_name(ident, m) for m in _observed_moves(traces)],
                index,
                ident=ident,
            )
        )
    else:
        add_qa(
            qa,
            f"只知道{name}的名称和回合数，能否唯一确定下一步？随机分支概率怎样计算？",
            spec["rule"],
            "random_branches",
        )
        opening = {
            "LEAF_SLIME_S": "冲撞和黏液各有1/2概率。",
            "TWIG_SLIME_M": "必定黏糊射击。",
            "FLYCONID": "脆弱孢子和猛砸各有1/2概率。",
        }[ident]
        add_qa(qa, f"刚进入战斗，{name}第一回合可能选择什么？", opening, "opener")
        transition = {
            "LEAF_SLIME_S": (
                "刚使用黏液后，下一次行动是什么？",
                "必定冲撞，不能连续黏液。",
            ),
            "TWIG_SLIME_M": (
                "第一回合使用黏糊射击后，第二回合选择什么？",
                "戳刺扑击。",
            ),
            "FLYCONID": (
                "开场四次行动依次为猛砸、易伤孢子、脆弱孢子、猛砸，第五次是什么？",
                "易伤孢子。此时三个分支的正常选择条件都不满足，按行动表顺序选易伤孢子，即使它仍在冷却期内。",
            ),
        }[ident]
        add_qa(qa, name + transition[0], transition[1], "random_next_given_history")
        distractors = {
            "LEAF_SLIME_S": ["必定冲撞。", "必定黏液。", "冲撞概率2/3，黏液概率1/3。"],
            "TWIG_SLIME_M": [
                "必定戳刺扑击。",
                "戳刺扑击和黏糊射击各有1/2概率。",
                "黏糊射击概率1/3，戳刺扑击概率2/3。",
            ],
            "FLYCONID": [
                "易伤孢子和猛砸各有1/2概率。",
                "三种招式各有1/3概率。",
                "必定脆弱孢子。",
            ],
        }[ident]
        exams.append(
            mcq(
                f"{name}开场可能用哪些招式？请选择完整的一组。",
                opening,
                distractors,
                index,
                ident=ident,
            )
        )
    hp0 = s.hp_bounds(ident, 0)
    hp8 = s.hp_bounds(ident, 8)
    add_qa(
        qa,
        f"{name}的生命范围在进阶7升到进阶8时怎样变化？",
        f"进阶0—7为{hp0[0]}—{hp0[1]}，进阶8—10为{hp8[0]}—{hp8[1]}。",
        "hp_ascension",
    )
    exams.append(
        {"question": f"进阶10的{name}，初始生命的上界是多少？", "answer": hp8[1]}
    )
    calcs = []
    for split, a, seed, strength, block in (
        ("train", 0, 24, 2, 3),
        ("train", 8, 25, 4, 6),
        ("train", 9, 26, 1, 2),
        ("exam", 10, 29, 3, 5),
    ):
        c = calculation(ident, a, seed, strength, block)
        calcs.append(c)
        move = move_name(ident, c["before"]["enemies"][0]["move"])
        question = f"进阶{a}的{name}将使用{move}，当前力量恰为{strength}。玩家有{block}点格挡、无状态、所有牌堆为空。只结算这次攻击会损失多少生命？"
        if split == "train":
            add_qa(
                qa,
                question,
                f"损失{c['observed']}点生命。每段基础伤害{c['base_damage']}，先逐段加力量，共{c['hits']}段，再由格挡吸收。",
                f"calculation_{a}",
                group_id="attack_damage",
                answer_value=c["observed"],
                parameters={"ascension": a, "strength": strength, "block": block},
            )
        else:
            exams.append(
                {
                    "question": f"敌方是进阶{a}的{name}，即将{move}。敌方力量{strength}，我方只有{block}格挡且没有任何状态或牌；这次总共扣多少生命？",
                    "answer": c["observed"],
                    "group_id": "attack_damage",
                    "seed": seed,
                }
            )
    for j, case in enumerate(specials):
        add_qa(qa, case["question"], case["answer"], f"special_{j}")
    if heldout_specials:
        case = heldout_specials[-1]
        question = {
            "NIBBIT": "四只小啃兽同时登场且均存活，首轮从前到后的行动组合是什么？",
            "PHROG_PARASITE": "进阶9异蛙寄生虫仍有初始寄生，剩2生命、无格挡。用愤怒击杀它后，这场战斗会立即结束吗？",
            "FROG_KNIGHT": "进阶9青蛙骑士从未冲锋，最大生命203、剩余100；为了女王结算后，会亮出哪种意图？",
            "CEREMONIAL_BEAST": "进阶9仪式兽已有横冲直撞能力，现有164生命、无格挡；受到6点穿透伤害后，原本的攻击意图会怎样改变？",
            "LAGAVULIN_MATRIARCH": "进阶9乐加维林族母在开场沉睡时有4格挡，挨一次6伤害的愤怒，接下来会保持沉睡还是开始苏醒？",
            "SLUMBERING_BEETLE": "进阶9熟睡甲虫仍有最初的3层熟睡、4格挡，承受一次6伤害愤怒后，熟睡和意图如何变化？",
        }[ident]
        exams.append(
            mcq(
                question,
                case["answer"],
                [c["answer"] for c in specials if c["answer"] != case["answer"]]
                + [
                    "不经过苏醒或眩晕，立即使用攻击招式。",
                    "继续保持原有意图和全部能力。",
                    "下回合只获得格挡，不攻击也不改变力量。",
                ],
                index + 1,
                ident=ident,
            )
        )
    innate = "每次敌方回合结束，自身力量＋1。" if ident == "BYRDONIS" else ""
    document = f"# {name}\n{spec['role']} · v0.111.0\n\n{spec['rule']}\n{spec['effects']}{innate}\n\n{numeric}\n\n"
    document += monster_text.source_text(sources)
    return {
        "category": "monsters",
        "entity_id": ident,
        "name": name,
        "document": document,
        "qa": qa,
        "exams": exams,
        "evidence": sources
        + traces
        + random_traces
        + specials
        + special_audits
        + heldout_specials
        + calcs,
        "audit": {
            "version": s.VERSION,
            "ascensions_checked": list(range(11)),
            "trace_count": len(traces) + len(random_traces),
            "turns_per_primary_trace": 8,
            "special_cases": len(specials)
            + len(special_audits)
            + len(heldout_specials),
            "calculation_cases": len(calcs),
            "special_ascensions_checked": list(range(11)) if specials else [],
            "fixture_seeds": sorted(
                {
                    r["seed"]
                    for r in traces
                    + random_traces
                    + calcs
                    + specials
                    + heldout_specials
                }
            ),
            "random_probability_basis": "源码权重与重复/冷却筛选；执行仅印证分支，不用有限频率估计精确概率",
            "random_boundary_note": "公共选择器不跳过零权重分支、采用remainder<=0；随机数零边界可能返回零权重首分支。全部权重为零也返回首分支。叶小首分支冲撞、枝中首分支戳刺扑击、飞蝇菌子常规首分支易伤孢子。少见边界例外据源码保留，不声称有限样本已观测到。"
            if spec.get("random")
            else None,
            "hp_bounds": {str(a): list(s.hp_bounds(ident, a)) for a in range(11)},
            "limitations": "仅覆盖已列的自然路径、生命阈值和站位夹具；未声称穷举全部状态组合。",
        },
    }


def generate(full: bool = False) -> dict[str, Any]:
    """默认18敌人样例；full=True生成116敌人教材，不写产物。"""
    if full:
        from datagen.knowledge.batch2.monster_full import generate_full

        return generate_full(_entity)
    from datagen.knowledge.batch2.monster_full import assemble

    inventory, scan = s.scan_inventory()
    entities = [assemble(ident, i, _entity(ident, i)) for i, ident in enumerate(SPECS)]
    pending = []
    for r in scan:
        if r["entity_id"] in SPECS or r["test_fixture"]:
            continue
        if not r["spawned"]:
            reason_category = "engine_interface_cannot_simulate"
            reason = "当前引擎接口无法完成独立三回合夹具：" + r["reason"]
        elif r["entity_id"] not in s.database():
            reason_category = "fixture_not_implemented"
            reason = "可创建并执行；真实事件敌人尚无数据库条目，未编写完整中文行为与进阶知识夹具。"
        else:
            reason_category = "fixture_not_implemented"
            reason = "独立创建与前三回合推演通过；本轮18实体样例之外，尚未编写完整行为条件、效果和进阶复核夹具。"
        pending.append(
            {
                "entity_id": r["entity_id"],
                "name": r["name"],
                "reason": reason,
                "reason_category": reason_category,
                "status": "not_sampled" if r["spawned"] else "blocked",
                "engine_probe": copy.deepcopy(r),
            }
        )
    return {
        "entities": entities,
        "inventory": inventory,
        "pending": pending,
        "inventory_audit": {
            "version": s.VERSION,
            "seed": 20,
            "basis": "生产枚举121项全部冒烟；知识清单排除5种测试模板，含数据库遗漏的真实事件敌人，共116种",
            "test_fixtures_excluded": sorted(s.TEST_FIXTURES),
            "results": scan,
            "spawned": sum(r["spawned"] for r in scan),
            "cannot_simulate": [r["entity_id"] for r in scan if not r["spawned"]],
        },
    }
