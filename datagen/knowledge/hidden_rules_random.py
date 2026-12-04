"""随机效果知识增量：uv run python -m datagen.knowledge.hidden_rules_random。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path
from typing import Any

from datagen.knowledge import hidden_rules_transform as transform
from datagen.knowledge import hidden_rules_v1 as base
from datagen.knowledge import merged_v5 as v5
from datagen.knowledge import terminology
from eval.knowledge_exam import grade_question
from sim.env import SpireEnv

Record = dict[str, Any]
PREFIX = {
    "qa.jsonl": "51558b06b6e3a2130a418f18cdb1f29bc80a6e4d1d8274f26274d7285014c6ae",
    "exam.jsonl": "13e9ebb33556d1af9cd9d4bcdc7825d3634d639ff60ee1a08d9cfa84453d8f30",
}
SEEDS = {"train": 62101, "exam": 62201}
PROBE_SEED = 63000
RARITIES = ("Common", "Uncommon", "Rare")
POOLS = {"ironclad", "silent", "defect", "regent", "necrobinder"}
PICKS = ("DISCOVERY", "SPLASH", "QUASAR", "ATTACK_POTION", "SKILL_POTION", "POWER_POTION", "COLORLESS_POTION")
SPAWNS = ("JACKPOT", "JACK_OF_ALL_TRADES", "MANIFEST_AUTHORITY", "HELLO_WORLD", "SPECTRUM_SHIFT", "STOKE", "OROBIC_ACID", "CALL_OF_THE_VOID")


def cn(cid: str) -> str:
    result = terminology.official_name(cid)
    assert result, cid
    return result


def card(cid: str) -> Record:
    return v5.gamedb("cards")[transform.by_engine_id()[base.canonical_id(cid)]]


def card_id(cid: str) -> str:
    return card(cid)["id"]


def make_run(seed: int, *, ascension: int = 0, character: str = "Ironclad", neow_start: bool = False, slots: bool = False):
    return SpireEnv().reset(seed, ascension=ascension, character=character, neow_start=neow_start,
                           mode="agent", interactive_potion_swap=slots).rm


def begin_neow(seed: int, relic: str, asc: int = 0, character: str = "Ironclad", shift: int = 0):
    run: Any = make_run(seed, ascension=asc, character=character, neow_start=True)
    run.debug_set_neow_offers(relic, "NEW_LEAF", "GOLDEN_PEARL")
    if shift:
        run.dump_card_reward(shift, "Monster")
        run.debug_set_rng_counters(run.run_seed, {"rewards": 200})
    return run


def choose_neow(run):
    assert run.take_action({"action": "event_choice", "idx": 0}) == "advanced"
    return run


def odds_check(hits: int, n: int, p: float, *, slack: float = 5.5) -> None:
    assert n > 0
    assert abs(hits - n * p) <= slack * math.sqrt(n * p * (1 - p)), (hits, n, p)


def verify_neow(n: int) -> Record:
    rows = {}
    watched = "defect"
    potion_rarity = base.db_rarities("potions")
    for asc in (0, 7):
        coffer: Counter[str] = Counter()
        kaleido: Counter[str] = Counter()
        for seed in range(PROBE_SEED, PROBE_SEED + n):
            r = begin_neow(seed, "LOST_COFFER", asc)
            current = r.card_rarity_offset
            choose_neow(r)
            ids = r.card_reward_option_ids()
            assert len(set(ids)) == 3 and all(card(x)["character"] == "ironclad" for x in ids)
            assert not any(r.card_reward_option_upgraded()) and r.card_rarity_offset == current
            rarities = [card(x)["rarity"] for x in ids]
            coffer.update(rarities)
            coffer["有稀有"] += "Rare" in rarities
            assert len(r.potions()) == 1
            coffer["药水" + potion_rarity[base.canonical_id(r.potions()[0])]] += 1
            r = choose_neow(begin_neow(seed, "KALEIDOSCOPE", asc))
            screens = []
            color_combos = []
            first_ids = set()
            for i in range(2):
                ids = r.card_reward_option_ids()
                tiers = [card(x)["rarity"] for x in ids]
                colors = [card(x)["character"] for x in ids]
                assert len(colors) == len(set(colors)) == 3 and set(colors) <= POOLS - {"ironclad"}
                assert not any(r.card_reward_option_upgraded())
                kaleido.update(tiers)
                color_combos.append(tuple(sorted(colors)))
                screens.append((watched in colors, any(c == watched and t == "Rare" for c, t in zip(colors, tiers, strict=True)), "Rare" in tiers))
                if i == 0:
                    first_ids = set(ids)
                    assert r.take_action({"action": "pick_card_reward", "idx": None}) == "advanced"
                else:
                    kaleido["跨屏同牌"] += bool(first_ids & set(ids))
            for column, label in enumerate(("指定色", "指定色稀有", "任意稀有")):
                kaleido[label + "屏数"] += sum(s[column] for s in screens)
                kaleido[label + "至少一屏"] += any(s[column] for s in screens)
            kaleido["同三色组合"] += color_combos[0] == color_combos[1]
        p = 0.0149 if asc >= 7 else 0.03
        for stats, count in ((coffer, n * 3), (kaleido, n * 6)):
            for tier, expected in zip(RARITIES, (1 - 0.37 - p, 0.37, p), strict=True):
                odds_check(stats[tier], count, expected)
        for tier, expected in zip(RARITIES, (0.65, 0.25, 0.10), strict=True):
            odds_check(coffer["药水" + tier], n, expected)
        odds_check(coffer["有稀有"], n, 1 - (1 - p)**3)
        odds_check(kaleido["指定色屏数"], n * 2, 0.75)
        odds_check(kaleido["同三色组合"], n, 0.25)
        odds_check(kaleido["指定色至少一屏"], n, 15 / 16)
        odds_check(kaleido["指定色稀有至少一屏"], n, 1 - (1 - .75 * p)**2)
        odds_check(kaleido["任意稀有至少一屏"], n, 1 - (1 - p)**6)
        assert kaleido["跨屏同牌"] > 0
        rows[str(asc)] = {"runs_per_relic": n, "coffer": dict(coffer), "kaleido": dict(kaleido)}
    # 用真实战斗牌奖励改变修正；对齐奖励游标后，失物盒输出必须不变。
    paired = 0
    for seed in range(PROBE_SEED, PROBE_SEED + 32):
        a, b = begin_neow(seed, "LOST_COFFER"), begin_neow(seed, "LOST_COFFER", shift=11)
        a.debug_set_rng_counters(a.run_seed, {"rewards": 200})
        if a.card_rarity_offset != b.card_rarity_offset:
            before = b.card_rarity_offset
            choose_neow(a)
            choose_neow(b)
            assert a.card_reward_option_ids() == b.card_reward_option_ids() and a.potions() == b.potions()
            assert b.card_rarity_offset == before
            paired += 1
    assert paired > 0
    rows["pity_control"] = paired
    return rows


def verify_other_ancients(n: int) -> Record:
    scrolls: Counter[str] = Counter()
    relics: Counter[str] = Counter()
    rng_n = range(PROBE_SEED, PROBE_SEED + n)
    relic_db = base.db_rarities("relics")
    for seed in rng_n:
        r = choose_neow(begin_neow(seed, "SCROLL_BOXES", character="Defect"))
        packs = r.card_reward_bundles()
        assert len(packs) == 2
        rare_packs = 0
        normal_ids = []
        flags = []
        for pack in packs:
            claw_rush = [card_id(x) for x in pack] == ["CLAW"] * 3
            flags.append(claw_rush)
            if claw_rush:
                rare_packs += 1
            else:
                assert sorted(card(x)["rarity"] for x in pack) == ["Common", "Common", "Uncommon"]
                assert all(card(x)["character"] == "defect" for x in pack)
                normal_ids += list(pack)
        assert len(normal_ids) == len(set(normal_ids))
        scrolls["三爪套"] += rare_packs
        scrolls["至少一套三爪"] += rare_packs > 0
        scrolls["第一套三爪"] += flags[0]
        scrolls["第二套三爪"] += flags[1]
        r = choose_neow(begin_neow(seed, "SMALL_CAPSULE"))
        others = [x for x in r.relics() if base.canonical_id(x) not in {"burningblood", "smallcapsule"}]
        assert len(others) == 1
        relics[relic_db[base.canonical_id(others[0])]] += 1
    d = 1 - .99**2
    odds_check(scrolls["至少一套三爪"], n, d)
    for slot in ("第一套三爪", "第二套三爪"):
        odds_check(scrolls[slot], n, .01)
    for tier, p in zip(RARITIES, (.50, .33, .17), strict=True):
        odds_check(relics[tier], n, p)
    bag_runs = min(n, 200)
    for seed in range(PROBE_SEED, PROBE_SEED + bag_runs):
        r = make_run(seed)
        ids = [item["id"] for item in r.dump_relic_reward(12) + r.dump_relic_reward(12)]
        assert len(ids) == len(set(ids)) == 24
        assert all(relic_db[base.canonical_id(cid)] in RARITIES for cid in ids)
    scroll_ids = set()
    glass_colors: Counter[str] = Counter()
    for seed in range(PROBE_SEED, PROBE_SEED + min(n, 200)):
        r: Any = make_run(seed)
        r.debug_open_boss_relic(["ArcaneScroll"])
        before = len(r.master_deck())
        r.take_action(r.available_actions()[0])
        assert len(r.master_deck()) == before + 1
        cid, upgraded = r.master_deck_detailed()[-1]
        assert card(cid)["character"] == "ironclad" and card(cid)["rarity"] == "Rare" and not upgraded
        scroll_ids.add(cid)
        r.debug_open_boss_relic(["SeaGlass"])
        r.take_action(r.available_actions()[0])
        options = r.card_grant_options()
        assert len(options) == len(set(options)) == 15 and not any(up for _, up in options)
        assert Counter(card(cid)["rarity"] for cid, _ in options) == dict.fromkeys(RARITIES, 5)
        colors = {card(cid)["character"] for cid, _ in options}
        assert len(colors) == 1 and colors <= POOLS - {"ironclad"} and r.pending_card_grant_min == 0
        glass_colors.update(colors)
    assert len(glass_colors) == 4
    return {"runs": n, "scroll_boxes": dict(scrolls), "small_capsule": dict(relics),
            "regular_bag": {"runs": bag_runs, "per_run": 24}, "sea_glass_colors": dict(glass_colors),
            "arcane": {"runs": min(n, 200), "distinct": len(scroll_ids)}}


def combat(seed: int, deck: list[str], *, character: str = "Ironclad", potion: str | None = None,
           relic: str | None = None, enemies: int = 1):
    import sts2_rs as native

    api: Any = native
    return api.build_scenario_state(seed=seed, character=character, deck=deck, hp=180, max_hp=180,
                                    relics=[relic] if relic else [], potions=[potion] if potion else [],
                                    encounter="SHRINKER_BEETLE_WEAK", monsters=["SHRINKER_BEETLE"] * enemies,
                                    game_version=base.VERSION)


def snapshot(cs) -> Record:
    import sts2_rs as native

    api: Any = native
    return api.state_to_dict(cs)


def rebuild(value: Record):
    import sts2_rs as native

    api: Any = native
    return api.state_from_dict(value)


def play(cs, cid: str):
    hand = snapshot(cs)["deck"]["hand"]
    idx = next(i for i, row in enumerate(hand) if card_id(row["id"]) == cid)
    return cs.apply_step(next(a for a in cs.legal_actions() if a["action"] == "play" and a["card_index"] == idx))


def drink(cs):
    return cs.apply_step(next(a for a in cs.legal_actions() if a["action"] == "drink_potion"))


def end(cs):
    cs.apply_step({"action": "end_turn"})


def generated(cs) -> list[Record]:
    return [c for c in snapshot(cs)["deck"]["hand"] if c.get("combat_vars", {}).get("generated_in_combat", 0)]


def inspect_effect(seed: int, effect: str, upgrade: bool) -> list[Record]:
    potion = effect if effect.endswith("_POTION") or effect in {"COSMIC_CONCOCTION", "OROBIC_ACID"} else None
    if potion:
        cs = combat(seed, ["BASH"], potion=potion)
        drink(cs)
    else:
        owner = {"HELLO_WORLD": "Defect", "MANIFEST_AUTHORITY": "Regent", "SPECTRUM_SHIFT": "Regent", "CALL_OF_THE_VOID": "Necrobinder", "QUASAR": "Regent"}.get(effect, "Ironclad")
        spec = effect + ("+1" if upgrade else "")
        double = effect in {"HELLO_WORLD", "SPECTRUM_SHIFT", "CALL_OF_THE_VOID"}
        # 第一次效果以两层能力运行，另给足能量，避免原生费用盖过池检验。
        cs = combat(seed, [spec] * 2 if double else [spec, "BASH", "ARMAMENTS"], character=owner)
        if double or effect == "QUASAR":
            raw = snapshot(cs)
            raw["player"].update(energy=10, stars=10 if owner == "Regent" else 0)
            cs = rebuild(raw)
        play(cs, effect)
        if double:
            play(cs, effect)
            end(cs)
    pending = cs.pending_choice()
    return pending["cards"] if pending else generated(cs)


def verify_generation(n: int) -> Record:
    rows = {}
    for effect in (*PICKS, *SPAWNS):
        track: Counter[str] = Counter()
        sample_ids: Counter[str] = Counter()
        for i in range(n):
            can_upgrade = effect in {"QUASAR", "SPLASH", "DISCOVERY", "JACKPOT", "JACK_OF_ALL_TRADES", "MANIFEST_AUTHORITY", "STOKE", "HELLO_WORLD"}
            upgrade = can_upgrade and bool(i % 2)
            result = inspect_effect(PROBE_SEED + i, effect, upgrade)
            ids = [card_id(c["id"]) for c in result]
            wanted = (2 if upgrade else 1) if effect == "JACK_OF_ALL_TRADES" else 1 if effect == "MANIFEST_AUTHORITY" else 2 if effect in {"HELLO_WORLD", "SPECTRUM_SHIFT", "STOKE", "CALL_OF_THE_VOID"} else 3
            assert len(ids) == wanted, (effect, upgrade, ids)
            dup = len(ids) > len(set(ids))
            track["同批重名"] += dup
            track["同批同色"] += len({card(cid)["character"] for cid in ids}) < len(ids)
            if effect not in {"JACKPOT", "STOKE", "CALL_OF_THE_VOID"}:
                assert not dup, (effect, ids)
            if effect == "OROBIC_ACID":
                assert {card(cid)["type"] for cid in ids} == {"Attack", "Skill", "Power"}
            for row, cid in zip(result, ids, strict=True):
                spec = card(cid)
                tier, color = spec["rarity"], spec["character"]
                track[tier] += 1
                track["升级"] += row["upgraded"]
                assert tier in RARITIES
                if effect == "SPLASH":
                    assert color in POOLS - {"ironclad"} and spec["type"] == "Attack"
                elif effect in {"QUASAR", "COLORLESS_POTION", "MANIFEST_AUTHORITY", "SPECTRUM_SHIFT", "JACK_OF_ALL_TRADES"}:
                    assert color == "colorless"
                else:
                    assert color == {"HELLO_WORLD": "defect", "CALL_OF_THE_VOID": "necrobinder"}.get(effect, "ironclad"), (effect, cid, color)
                if effect == "JACK_OF_ALL_TRADES":
                    assert cid != effect
                if effect in {"ATTACK_POTION", "SKILL_POTION", "POWER_POTION"}:
                    assert spec["type"].upper() == effect.split("_")[0]
                if effect == "JACKPOT":
                    assert spec["cost"] == 0 and not spec["x_cost"]
                if effect == "HELLO_WORLD":
                    assert tier == "Common"
                assert cid not in {"FEED", "NIGHTMARE", "ALCHEMIZE", "HAND_OF_GREED", "ROYALTIES"}
                if effect in {"JACKPOT", "MANIFEST_AUTHORITY", "SPLASH", "QUASAR", "STOKE"}:
                    assert row["upgraded"] == upgrade, (effect, row)
                sample_ids[cid] += 1
        if effect in {"JACKPOT", "STOKE", "CALL_OF_THE_VOID"} and n >= 640:
            assert track["同批重名"] > 0, effect
        if effect in {"DISCOVERY", "SPLASH", "HELLO_WORLD", "ATTACK_POTION", "SKILL_POTION", "POWER_POTION", "COLORLESS_POTION", "JACKPOT"} and n >= 640:
            for count in sample_ids.values():
                odds_check(count, sample_ids.total(), 1 / len(sample_ids))
        if effect == "SPLASH":
            assert track["同批同色"] > 0
        rows[effect] = {"effect": cn(effect), "uses": n, "counts": dict(track), "seen": sorted(sample_ids), "per_card": dict(sorted(sample_ids.items()))}
    return rows


def verify_ancient_slots(n: int) -> Record:
    act2 = {"PaelsWing", "PaelsGrowth", "PaelsClaw", "PaelsTooth"}
    orobas = {"ElectricShrymp", "GlassEye", "SeaGlass", "PrismaticGem"}
    tez = {"VeryHotCocoa", "YummyCookie", "NutritiousSoup"}
    vakuu = {"BloodSoakedRose", "WhisperingEarring", "Fiddle"}
    nonu = {"BeautifulBracelet", "BlessedAntler", "BrilliantScarf", "DelicateFrond", "DiamondDiadem", "FurCoat", "Glitter", "JewelryBox", "LoomingFruit", "SignetRing"}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for i in range(n):
        seed = PROBE_SEED + i
        fight = base.win_fixture(seed)
        for act in (1, 2):
            r: Any = make_run(seed)
            if act == 2:
                r.debug_place_on_map(2, 3, 0, [], 0, 0)
            r.debug_set_room_type("boss")
            base.resolve_fixture(r, fight, "boss")
            r.take_action({"action": "pick_card_reward", "idx": None})
            o = r.boss_relic_options()
            if len(o) >= 2 and o[1] in act2:
                assert o[0] in {"PaelsFlesh", "PaelsHorn", "PaelsTears"} and o[2] in {"PaelsEye", "PaelsBlood", "PaelsLegion"}
                counts["佩尔（两项资格均满足）"][o[1]] += 1
            elif o[0] in orobas:
                assert o[1] in {"AlchemicalCoffer", "Driftwood", "RadiantPearl", "SandCastle"}
                counts["欧洛巴斯"][o[0]] += 1
            elif o[0] in tez:
                assert o[1] in {"BiiigHug", "Storybook", "ToastyMittens"} and o[2] in {"GoldenCompass", "PumpkinCandle", "ToyBox", "SealOfGold"}
                counts["特兹卡塔拉"][o[0]] += 1
                counts["特兹卡塔拉第二槽"][o[1]] += 1
                counts["特兹卡塔拉第三槽"][o[2]] += 1
            elif o[0] in vakuu:
                assert o[1] in {"PreservedFog", "SereTalon", "DistinguishedCape"} and o[2] in {"ChoicesParadox", "MusicBox", "LordsParasol", "JeweledMask"}
                for j in range(3):
                    counts[f"瓦库第{j + 1}槽"][o[j]] += 1
            elif o[0] in nonu:
                assert len(set(o)) == 3 and set(o) <= nonu
                counts["诺奴佩普"]["局数"] += 1
                counts["诺奴佩普"]["华美手镯"] += "BeautifulBracelet" in o
            elif o[0] in {"Astrolabe", "BlackStar", "CallingBell", "EmptyCage", "PandorasBox", "RunicPyramid", "SneckoEye", "Ectoplasm", "Sozu", "PhilosophersStone", "VelvetChoker"}:
                assert len(set(o)) == 3 and "DustyTome" not in o[:2]
                counts["达弗"]["局数"] += 1
                counts["达弗"]["尘封魔典"] += o[-1] == "DustyTome"
    for label, c in counts.items():
        for k, hits in c.items():
            if k == "局数":
                continue
            p = {"佩尔（两项资格均满足）": (1 if k == "PaelsGrowth" else 2) / 7,
                 "欧洛巴斯": {"PrismaticGem": 1/9, "SeaGlass": 2/9}.get(k, 1/3),
                 "达弗": .5, "诺奴佩普": .3}.get(label, .25 if label in {"特兹卡塔拉第三槽", "瓦库第3槽"} else 1/3)
            odds_check(hits, c.get("局数") or c.total(), p)
    assert len(counts) == 10, counts
    return {"bosses": 2 * n, "counts": {label: dict(c) for label, c in counts.items()}}


def verify_targets(n: int) -> Record:
    hits: Counter[str] = Counter()
    for i in range(n):
        seed = PROBE_SEED + i
        up = bool(i % 2)
        cs = combat(seed, ["SWORD_BOOMERANG" + ("+1" if up else "")], enemies=3)
        snap = snapshot(cs)
        before = [c["hp"] for c in snap["encounter"]]
        play(cs, "SWORD_BOOMERANG")
        after = [c["hp"] for c in snapshot(cs)["encounter"]]
        delta = [(a - b) // 3 for a, b in zip(before, after, strict=True)]
        assert sum(delta) == 3 + up
        hits[f"飞剑回旋镖{int(up)}命中指定"] += delta[0] > 0
        hits[f"飞剑回旋镖{int(up)}重复段"] += max(delta) > 1
        # 两只敌人各1生命，一只高生命：四段每次重取存活目标，至少两段落在高生命者。
        cs = combat(seed, ["SWORD_BOOMERANG+1"], enemies=3)
        raw = snapshot(cs)
        for creature in raw["encounter"][:2]:
            creature["hp"] = 1
        before_hp = raw["encounter"][2]["hp"]
        cs = rebuild(raw)
        play(cs, "SWORD_BOOMERANG")
        live = snapshot(cs)["encounter"][-1]
        assert live["hp"] <= before_hp - 6
        hits["死亡缩分母后高生命至少中两段"] += 1
        for cid in ("CINDER", "TRUE_GRIT"):
            cs = combat(seed, [cid, "BASH", "BASH", "ARMAMENTS"])
            play(cs, cid)
            picked = [card_id(c["id"]) for c in snapshot(cs)["deck"]["exhaust_pile"]]
            assert len(picked) == 1 and picked[0] in {"BASH", "ARMAMENTS"}
            hits[cn(cid) + "消耗痛击"] += picked[0] == "BASH"
        cs = combat(seed, ["TRUE_GRIT+1", "BASH", "ARMAMENTS"])
        play(cs, "TRUE_GRIT")
        assert cs.pending_choice()
        hits["坚毅升级改自选"] += 1
        cs = combat(seed, ["REAP", "SACRIFICE", "FADE", "BASH"], relic="BOOKMARK", character="Necrobinder")
        before_cost = {card_id(c["id"]): c["cost_override"] for c in snapshot(cs)["deck"]["hand"]}
        end(cs)
        after_cost = {card_id(c["id"]): c["cost_override"] for c in snapshot(cs)["deck"]["hand"]}
        reduced = [cid for cid, cost in before_cost.items() if after_cost[cid] < cost]
        assert len(reduced) == 1 and reduced[0] in {"REAP", "SACRIFICE"}
        hits["书签命中收割"] += reduced[0] == "REAP"
    for up in (0, 1):
        odds_check(hits[f"飞剑回旋镖{up}命中指定"], (n + (1 - up)) // 2, 1 - (2/3)**(3 + up))
    for cid in ("余烬", "坚毅"):
        odds_check(hits[cid + "消耗痛击"], n, 2/3)
    odds_check(hits["书签命中收割"], n, .5)
    return {"runs": n, "counts": dict(hits)}


def verify_potions(n: int) -> Record:
    potion_rarity = base.db_rarities("potions")
    restricted = {"FRUIT_JUICE", "REGEN_POTION", "FAIRY_IN_A_BOTTLE"}
    banned = {base.canonical_id(x) for x in restricted}
    r_rows = {}
    effects = ("ALCHEMIZE", "ENTROPIC_BREW", "DELICATE_FROND", "ALCHEMICAL_COFFER")
    for effect in effects:
        counts: Counter[str] = Counter()
        for idx in range(n):
            seed = PROBE_SEED + idx
            if effect == "ALCHEMICAL_COFFER":
                r: Any = make_run(seed)
                r.debug_open_boss_relic(["AlchemicalCoffer"])
                r.take_action(r.available_actions()[0])
                current = r.potions()
                wanted = 4
                assert r.max_potion_slots() == 7
            else:
                cs = combat(seed, ["ALCHEMIZE"], potion=effect if effect == "ENTROPIC_BREW" else None,
                            relic=effect if effect == "DELICATE_FROND" else None)
                if effect == "ALCHEMIZE":
                    play(cs, effect)
                elif effect == "ENTROPIC_BREW":
                    drink(cs)
                current = snapshot(cs)["player"]["potions"]
                wanted = 1 if effect == "ALCHEMIZE" else 3
            assert len(current) == wanted
            for item in current:
                cid = base.canonical_id(item)
                counts[potion_rarity[cid]] += 1
                counts["禁战斗生成品"] += cid in banned
            counts["同次同名"] += len(set(current)) < wanted
        for rarity, p in zip(RARITIES, (.65, .25, .10), strict=True):
            odds_check(counts[rarity], sum(counts[t] for t in RARITIES), p)
        if effect == "ALCHEMIZE":
            assert counts["禁战斗生成品"] == 0
        else:
            assert counts["禁战斗生成品"] > 0
        assert bool(counts["同次同名"]) == (effect in {"ENTROPIC_BREW", "DELICATE_FROND"})
        r_rows[cn(effect)] = {"uses": n, "counts": dict(counts)}
    return r_rows


def verify_description(n: int) -> Record:
    details: Counter[str] = Counter()
    for i in range(n):
        seed = PROBE_SEED + i
        # 第一回合免费，到第二回合恢复；固有优先级另用升级的能力牌验证。
        cs = combat(seed, ["DEMON_FORM", "CORRUPTION", "BASH", "ANGER", "ARMAMENTS", "DEFEND_IRONCLAD"], relic="JEWELED_MASK")
        hand = snapshot(cs)["deck"]["hand"]
        free = [c for c in hand if card_id(c["id"]) in {"DEMON_FORM", "CORRUPTION"} and c["cost_override"] == 0]
        assert len(free) == 1
        free_id = card_id(free[0]["id"])
        end(cs)
        all_remaining = [c for pile in snapshot(cs)["deck"].values() for c in pile]
        assert next(c for c in all_remaining if card_id(c["id"]) == free_id)["cost_override"] > 0
        details["宝石面具次回合恢复费用"] += 1
        cs = combat(seed, ["DEMON_FORM", "AFTERIMAGE+1", "BASH"], relic="JEWELED_MASK")
        abilities = {card_id(row["id"]): row["cost_override"] for row in snapshot(cs)["deck"]["hand"]}
        assert abilities["DEMON_FORM"] == 0 and abilities["AFTERIMAGE"] > 0
        details["宝石面具非固有优先"] += 1
        # 有能力与可打出的状态牌时，能力属于优先池；带重放者被排除。
        for replay in (False, True):
            cs = combat(seed, ["HIDDEN_GEM" + ("+1" if i % 2 else ""), "INFLAME", "FRANTIC_ESCAPE"])
            raw = snapshot(cs)
            hand = raw["deck"]["hand"]
            raw["deck"]["hand"] = [c for c in hand if card_id(c["id"]) == "HIDDEN_GEM"]
            raw["deck"]["draw_pile"] = [c for c in hand if card_id(c["id"]) != "HIDDEN_GEM"]
            if replay:
                next(c for c in raw["deck"]["draw_pile"] if card_id(c["id"]) == "INFLAME")["base_replay_count"] = 1
            cs = rebuild(raw)
            play(cs, "HIDDEN_GEM")
            values = {card_id(c["id"]): c.get("base_replay_count", 0) for c in snapshot(cs)["deck"]["draw_pile"]}
            assert values == ({"INFLAME": 1, "FRANTIC_ESCAPE": 2 + i % 2} if replay else {"INFLAME": 2 + i % 2, "FRANTIC_ESCAPE": 0}), values
            details["未掘宝石已重放时回退" if replay else "未掘宝石能力优先于状态"] += 1
    return {"runs": n, "counts": dict(details)}


def verify_jackpot_stars(n: int) -> Record:
    rows = {}
    for owner in ("Ironclad", "Regent"):
        counts: Counter[str] = Counter()
        seen = set()
        denied = set()
        for i in range(n):
            cs = combat(PROBE_SEED + i, ["JACKPOT" + ("+1" if i % 2 else "")], character=owner)
            play(cs, "JACKPOT")
            hand = snapshot(cs)["deck"]["hand"]
            legal = {a["card_index"] for a in cs.legal_actions() if a["action"] == "play"}
            assert len(hand) == 3
            for idx, gen in enumerate(hand):
                spec = card(gen["id"])
                assert spec["character"] == owner.lower() and spec["cost"] == 0 and not spec["x_cost"]
                assert bool(i % 2) == gen["upgraded"]
                seen.add(spec["id"])
                if spec["star_cost"] and spec["star_cost"] > 0:
                    assert owner == "Regent" and idx not in legal
                    denied.add(spec["id"])
                    counts["要辉星且零辉星时不可打"] += 1
                else:
                    assert idx in legal
                    counts["无需辉星可打出"] += 1
            counts["同次生成的牌并非都可立即打出"] += len(legal) != 3
        assert bool(denied) == (owner == "Regent")
        rows[owner] = {"uses": n, "counts": dict(counts), "seen": sorted(seen), "star_cards": sorted(denied)}
    return rows


def verify(n: int = 1600) -> Record:
    return {
        "neow": verify_neow(n), "other_ancients": verify_other_ancients(n), "ancient_slots": verify_ancient_slots(n),
        "generation": verify_generation(min(640, n)), "targets": verify_targets(min(480, n)),
        "potions": verify_potions(min(640, n)), "description": verify_description(min(96, n)),
        "jackpot_stars": verify_jackpot_stars(min(480, n)), "seed_start": PROBE_SEED,
    }


SOURCES = {
    "coffer": ("LostCoffer.cs:16–22", "CardRarityOdds.cs:120–134", "cards/spec_index.rs:1243–1350"),
    "kaleido": ("Kaleidoscope.cs:22–49", "CardFactory.cs:214–260", "cards/spec_index.rs:1416–1470"),
    "ancient": ("Pael.cs:157–179", "Orobas.cs:186–212", "Tezcatara.cs:188–198", "Vakuu.cs:150–163", "Nonupeipe.cs:140–149", "Darv.cs:147–173", "boss_ancient_offers.rs:140–392"),
    "scrolls": ("ScrollBoxes.cs:63–106", "ArcaneScroll.cs:17–27", "SeaGlass.cs:68–91", "relics/shop_event.rs:3002–3025,4549–4574"),
    "generation": ("CardFactory.cs:119–161", "Discovery.cs:24–44", "Splash.cs:23–52", "HelloWorldPower.cs:20–30", "cards/colorless/helpers.rs:521–545"),
    "stars": ("Jackpot.cs:29–45", "cards/colorless/jackpot.rs:47–151"),
    "targets": ("AttackCommand.cs:313–339,597–624", "SwordBoomerang.cs:13–35", "Cinder.cs:29–45", "TrueGrit.cs:27–50", "Bookmark.cs:19–32", "sts2-core/src/lib.rs:5621", "relic_effects/bookmark.rs:27"),
    "potions": ("PotionFactory.cs:45–96", "Alchemize.cs:20–31", "EntropicBrew.cs:19–33", "DelicateFrond.cs:13–24", "AlchemicalCoffer.cs:18–32", "potions/all.rs:410–447,521–610"),
    "relics": ("SmallCapsule.cs:14–20", "RelicFactory.cs:45–93", "RelicGrabBag.cs:129–177,218–241", "runstate.rs:171–187,2637–2639"),
    "description": ("HiddenGem.cs:27–63", "JeweledMask.cs:17–36", "cards/colorless/hidden_gem.rs:15–99", "relics/shop_event.rs:1866–1914"),
}


def facts():
    return [
        ("coffer", "三张牌按什么方式抽，药水如何提供", "牌按基础率逐张判档，不读写保底；另外必给一瓶药水", "只给牌或药水之一", "牌读保底且重置它，药水另掷掉落", "牌一律普通，药水不一定有", "LOSE"),
        ("kaleido", "每屏怎么抽取候选", "先从四个他色中无放回选三色，每色各给一张", "从四个他色的合池随便取三张", "保证包含本角色一张", "固定用同一个其他角色的池", "KALEIDOSCOPE"),
        ("kaleido", "两屏如何处理上一屏出现过的颜色或牌", "第二屏独立重新选色，同色同牌均可跨屏重复", "第二屏排除第一屏出现过的所有颜色", "第二屏严格复制第一屏颜色", "只允许同色不同牌，从不跨屏同牌", "KALEIDOSCOPE"),
        ("scrolls", "正常的套装按稀有度如何搭配", "每套两张普通、一张罕见，正常套装之间按牌名去重", "每套一张普通、一张罕见、一张稀有", "每套三张稀有", "每张先按保底抽稀有度", "SCROLL_BOXES"),
        ("scrolls", "在铁甲战士手上如何生成牌", "从铁甲战士稀有牌档等概率取一张", "必给无色牌", "三档按战斗基础率掷", "从所有角色的稀有合池取一张", "ARCANE_SCROLL"),
        ("scrolls", "故障机器人至少在一套中见到三张爪击的概率是多少", "1.99%", "1%", "2%", "0.01%", "SCROLL_BOXES"),
        ("scrolls", "选中遗物后如何展示候选牌", "一个已选定的他色，普通／罕见／稀有各五张，均未升级", "每档掷骰，可能全是普通", "每个他色各五张", "先给五张无色牌", "SEA_GLASS"),
        ("ancient", "第一槽同时具备海玻璃与棱彩宝石的资格时，二者上屏概率分别是多少", "约2/9、1/9", "1/3、1/3", "1/4、1/4", "约1/9、2/9", "欧洛巴斯"),
        ("ancient", "第二槽两个额外候选均满足资格时，如何分配权重", "四项权重为2、2、2、1", "四项均为1", "四项权重为1、2、3、4", "只有一项能上屏", "佩尔"),
        ("ancient", "有符合资格的基础打击时，三槽候选数分别是多少", "3、3、4", "3、3、3", "4、3、3", "2、4、3", "特兹卡塔拉"),
        ("ancient", "在通常的三槽中，每槽各出一项。池大小分别是多少", "3、3、4", "3、3、3", "4、3、3", "2、4、3", "瓦库"),
        ("ancient", "符合华美手镯的附魔资格时，怎样在十项中出菜单", "从十项中均匀无放回抽三项", "固定给华美手镯再抽两项", "有放回抽三项", "华美手镯不会出现", "诺奴佩普"),
        ("ancient", "尘封魔典在什么时候加入菜单", "抽到从组结果中取两项的分支时作为第三项", "每次固定在第一项", "若取三个分组结果则额外成为第四项", "任何菜单都不会出现", "达弗"),
        ("generation", "打出后怎么生成三张候选", "从合格的本角色牌种中等概率无放回抽取", "先掷取基础稀有率再选牌", "取已在主牌组里的三张", "从无色池有放回抽取", "DISCOVERY"),
        ("generation", "生成牌的稀有度和同批重复规则是什么", "只从可生成的本角色普通牌中抽，同一批不重复", "先走卡牌奖励保底", "只能是无色普通牌", "每次只能生成本角色稀有牌", "HELLO_WORLD"),
        ("generation", "升级后生成两张牌，如何处理同名及来源牌", "无色池去掉自己，两张按牌种不重复", "可以生成自己且两张同名", "改为抽本角色牌", "先抽稀有度且只生成一张", "JACK_OF_ALL_TRADES"),
        ("generation", "升级如何改变化牌结果", "候选还是三张合格无色牌，候选升级", "升级后由无色改本色", "升级后固定选择稀有牌", "升级后可以同批重名", "QUASAR"),
        ("generation", "两层能力同一回合生效时，如何处理无色牌", "同一批等抽两张合格无色牌，不重复", "从本角色池抽两张", "两层各先掷保底", "同一批可以抽同名", "SPECTRUM_SHIFT"),
        ("generation", "升级版生成什么", "一张升级的合格无色牌", "三张随机本角色牌", "必给一张未升级稀有牌", "生成一张已有手牌副本", "MANIFEST_AUTHORITY"),
        ("generation", "叠了两层，同一回合触发两次时，如何生成牌", "每层从本角色合格池抽一张，同回合可同名", "两张来自无色池", "只抽原本带虚无的牌", "按牌名去重", "CALL_OF_THE_VOID"),
        ("generation", "一次加两张随机牌时，可不可以重复", "两张来自合格本角色池，可重名", "从无色池抽两张", "只能抽不同色", "同一批按牌种去重", "STOKE"),
        ("generation", "生成三张牌按牌型怎么分", "本角色攻击、技能、能力各一张", "三张均为攻击", "三个角色各一张攻击", "从无色池抽三张", "OROBIC_ACID"),
        ("relics", "按普通奖励遗物袋连续抽取且库存充足时，怎么处理前次已抽出的遗物", "从袋里取走，不放回", "抽后放回，下一次仍有同名遗物", "全体遗物按名字重抽", "把上次判中的整档移除", "小型扭蛋"),
        ("stars", "筛选费用时看什么，辉星费用怎样处理", "看印刷能量是否为0且非X，生成后仍要付原有辉星费用", "只看当前手牌的临时费用", "能量为0时辉星费用也归0", "只从任何角色的零费攻击里抽", "JACKPOT"),
        ("targets", "每一段选择目标时怎样处理前几段的命中对象", "每段从当时可命中敌人重新抽，存活的目标可重复", "所有段必须打不同敌人", "只抽第一次，之后全锁定", "已经死亡的目标仍占抽签名额", "SWORD_BOOMERANG"),
        ("targets", "如果有两张同名牌和一张不同牌，随机消耗按什么抽", "按手牌实例等概率抽，每张副本单独占一份", "先随机选一个名字，各名字等概率", "优先消耗升级牌", "总消耗手牌最左边一张", "CINDER"),
        ("targets", "升级后怎么选要消耗的牌", "由玩家自选", "仍按手牌实例随机", "随机选两个不同牌名", "总是选费用最高者", "TRUE_GRIT"),
        ("targets", "回合结束时的减费在什么范围内抽", "保留下来的、局部能量费用为正且非X的手牌", "整副主牌组", "所有手牌，包括会弃掉的牌", "一律只选零耗牌", "BOOKMARK"),
        ("potions", "常规工厂的普通、罕见、稀有药水概率是多少", "65%／25%／10%", "60%／37%／3%", "50%／33%／17%", "三档各三分之一", "ALCHEMIZE"),
        ("potions", "补空槽用哪种池，同批是否可能出现同名", "战斗外药水池，逐槽抽一瓶，可以同名", "战斗内药水池，逐槽去重", "只抽稀有药水", "不管空槽数，总抽一瓶", "ENTROPIC_BREW"),
        ("potions", "取得后怎样生成药水", "增加四格，战斗外药水池同批四瓶不重名", "只增加一格，给两瓶", "四瓶以战斗内池逐槽有放回生成", "只加槽不给药水", "ALCHEMICAL_COFFER"),
        ("relics", "有充足合格库存时，普通、罕见、稀有遗物的基础判档是多少", "50%／33%／17%", "65%／25%／10%", "60%／37%／3%", "三档各三分之一", "SMALL_CAPSULE"),
        ("description", "抽中的能力牌免费能持续多久", "仅第一回合免费", "整场战斗免费", "永久免费", "只降低一费", "JEWELED_MASK"),
        ("description", "合格能力牌和可打出的状态牌同时在抽牌堆时，哪张进入优先池", "合格能力牌，和合格攻击／技能同一优先层", "只有攻击进入优先层", "状态牌优先", "按所有抽牌堆卡牌等抽，无优先级", "HIDDEN_GEM"),
    ]


def p_need(p: Q, attempts: int) -> Q:
    return 1 - (1 - p)**attempts


def p_two_hit_kill(n: int, fragile: int, hits_needed: int) -> Q:
    # 其余敌人各需一击；未打够指定敌人时，它和存活的脆弱敌人一直可选。
    if hits_needed == 0:
        return Q(1)
    if n < hits_needed:
        return Q(0)
    hit = p_two_hit_kill(n - 1, fragile, hits_needed - 1)
    miss = p_two_hit_kill(n - 1, fragile - 1, hits_needed) if fragile else Q(0)
    return (hit + fragile * miss) / (1 + fragile)


def pct(p: Q) -> float:
    return float(round(100 * p, 4))


def base_rare(asc: int) -> Q:
    return Q(149, 10000) if asc >= 7 else Q(3, 100)


def cases(proof: Record):
    # 先古部分从已核实的基础判档和复合事件推导，局面不含实际随机结果。
    for asc in (0, 2, 4, 6, 7, 8, 9, 10):
        for effect, n in (("失物盒", 3), ("万花筒", 6)):
            value = pct(p_need(base_rare(asc), n))
            topic = "coffer" if n == 3 else "kaleido"
            yield topic, "rare_count", (asc, n), (
                f"进阶{asc}开局选择{effect}。档位均不缺候选，无改写，整次奖励的全部{n}张候选中至少有一张稀有的概率为多少百分比？",
                f"无额外修正且各档候选充足，进阶{asc}的{effect}一共亮出{n}张牌。见到任意稀有牌的概率是百分之几？"), value
        for r in (5, 8, 11, 14, 17, 20):
            for screens in (1, 2):
                value = pct(p_need(Q(3, 4) * base_rare(asc) / r, screens))
                yield "kaleido", "named_rare", (asc, r, screens), (
                    f"进阶{asc}全解锁；万花筒某个其他角色的稀有池有{r}张合格牌，各档充足。只看前{screens}屏，目标是该角色一张指定稀有牌。它至少出现一次的概率为多少百分比？",
                    f"万花筒开局进阶{asc}，已解锁全部角色。一张指定的他色稀有牌在其{r}张稀有候选中。求前{screens}屏至少见到该牌一次的概率（百分数）。"), value
    for owner, color in ((a, b) for a in transform.CHARACTERS.values() for b in transform.CHARACTERS.values() if a != b):
        for screens in (1, 2):
            for want in (False, True):
                state = (owner, color, screens)
                proposition = f"每屏都有{color}色的概率" if want else f"至少一屏有{color}色的概率"
                value = pct(Q(3, 4)**screens if want else p_need(Q(3, 4), screens))
                yield "kaleido", "color", state, (
                    f"你是{owner}，角色全解锁，先只看万花筒前{screens}屏。{proposition}是多少百分比？",
                    f"全解锁的{owner}选择万花筒，只计前{screens}屏：{proposition}为百分之几？"), value
    for n in range(2, 8):
        for enemies in range(2, 9):
            value = pct(p_need(Q(1, enemies), n))
            lead = f"一个与飞剑回旋镖相同方式选目标的{n}段效果，当前{enemies}个敌人一直存活且可命中。"
            yield "targets", "multi_hit", (n, enemies), (
                lead + "指定的一名敌人至少中一段的概率是多少百分比？",
                f"参照飞剑回旋镖，每段随机取目标。现有{n}段、{enemies}名一直可命中的敌人，算某一指定敌人至少中一次的概率（百分数）。"), value
    for fragile in range(1, 6):
        for n in (3, 4):
            for need in (2, 3):
                value = pct(p_two_hit_kill(n, fragile, need))
                yield "targets", "death", (n, fragile, need), (
                    f"飞剑回旋镖打{n}段。指定敌人被打{need}段才死，另外{fragile}个敌人都是一段即死；死亡后立即移出目标池，开打时全部可命中。击杀指定敌人的概率是多少百分比？",
                    f"随机{n}段，每段按飞剑回旋镖选目标。旁边有{fragile}名一击就死的敌人，指定敌人要中{need}次才死。求杀掉指定敌人的概率（百分数）。"), value
    for total in range(7, 11):
        for marked in range(1, 5):
            value = pct(Q(marked, total))
            yield "targets", "exhaust", (total, marked), (
                f"打完余烬等待结算随机消耗时，手牌有{total}张，其中{marked}张是痛击。随机消耗一张痛击的概率是多少百分比？",
                f"余烬开始选要消耗的牌。剩下{total}个手牌实例，{marked}个同名痛击。求消耗的是痛击的概率（百分数）。"), value
    for n in range(5, 16):
        for k in (1, 2, 3):
            if k >= n:
                continue
            value = pct(Q(math.comb(n - k, 3), math.comb(n, 3)) if n - k >= 3 else Q(0))
            value = round(100 - value, 4)
            yield "generation", "distinct", (n, k), (
                f"像发现一样直接按牌种等概率抽3张不重复。假设合格牌池{n}张，其中{k}张能解决当前威胁，至少看到一张有用牌的概率是多少百分比？",
                f"一次发现型三选一：池中{n}个不同候选，{k}个是你要的，不考虑牌序。三张至少命中一个的概率为百分之几？"), value
    for stars in range(4):
        for cid in proof["jackpot_stars"]["Regent"]["star_cards"]:
            cost = card(cid)["star_cost"]
            label = cn(cid)
            yield "stars", "can_play", (stars, cid), (
                f"储君打出大奖后，手上新生成的{label}需要{cost}辉星；你当前有{stars}辉星，无其他限制或减费。能立即打出它吗？",
                f"刚结算大奖的储君剩{stars}辉星。生成的{label}能量为0、需{cost}辉星。判断：无需先补充辉星即可打出。"), stars >= cost
    for cid in proof["jackpot_stars"]["Regent"]["star_cards"]:
        for stars in (0, 1, 2, 3):
            cost = card(cid)["star_cost"]
            label = cn(cid)
            if stars >= cost:
                continue
            for claim in (False, True):
                conclusion = "储君在该场景更可能有无法立即打出的生成牌" if claim else "两名角色都保证三张生成牌立即可打"
                yield "stars", "decision", (cid, stars), (
                    f"同一张大奖：比较铁甲战士与{stars}辉星的储君。两边手牌空间充足，无其他出牌限制；铁甲战士的合格牌都能支付，储君可能生成要{cost}辉星的{label}。若只看能否马上用新牌，{conclusion}。成立吗？",
                    f"铁甲战士与储君都结算大奖，储君结算后仅{stars}辉星，可能出需{cost}辉星的{label}。两边无其他出牌限制。判断：{conclusion}。"), claim
    yield from generation_cases(proof)
    for effect in ("混沌药水", "娇嫩蕨草", "炼金箱"):
        for label in ("果汁", "再生药水", "瓶中精灵"):
            for claim in (True, False):
                statement = f"可能生成{label}" if claim else f"会因{label}不能由战斗内生成池抽到而将它排除"
                yield "potions", "compare_pool", (effect, label), (
                    f"当前有足够空间，没有遗物阻止获得药水。{effect}{statement}。对吗？",
                    f"{effect}产生随机药水时，判断：{statement}。"), claim
    for effect in ("混沌药水", "娇嫩蕨草", "炼金箱"):
        for slots in (2, 3, 4, 5, 6):
            yield "potions", "duplicates", (effect, slots), (
                f"战斗外牌池充足，{effect}结算前有{slots}个空槽。一次补充中能出现两瓶同名药水吗？",
                f"假定你取得{effect}这次生成的所有药水，有至少{slots}个空位。判断：同一效果可发出两瓶同名药水。"), effect != "炼金箱"
    for turn in range(1, 8):
        for cost in (1, 2, 3):
            yield "description", "mask", (turn, cost), (
                f"一张原本{cost}费的能力牌首回合被宝石面具抽中。没有其他费用变化。若第{turn}回合拿到这张牌，面具的免费效果仍生效吗？",
                f"宝石面具令一张基础{cost}费的能力牌开局免费。判断：无其他修正时，第{turn}回合这张牌仍因面具免费。"), turn == 1
    for power in ("燃烧", "恶魔形态", "黑暗之拥"):
        for flagged in (False, True):
            status = "已有重放" if flagged else "没有重放"
            yield "description", "gem", (power, flagged), (
                f"未掘宝石要结算，抽牌堆只有可打出的狂乱逃离和{status}的{power}。没有其他效果。本次能选中狂乱逃离吗？",
                f"抽牌堆中只有可打出的状态牌狂乱逃离和{power}（{status}）。判断：未掘宝石可以给状态牌加重放。"), flagged


def generation_cases(proof: Record):
    common = {"CLAW", "TURBO", "BALL_LIGHTNING", "USURP", "CHARGE_BATTERY"}
    examples = common | {"ANGER", "ARMAMENTS", "DARK_EMBRACE", "BASH", "FEED", "BATTLE_TRANCE", "OFFERING", "JUGGERNAUT", "WHIRLWIND", "MEMENTO_MORI", "DASH", "HYPERBEAM", "INFERNO", "BIAS_COGNITION", "FINESSE", "SPLASH", "JACK_OF_ALL_TRADES", "ALCHEMIZE", "HAND_OF_GREED", "ROYALTIES", "STRIKE_DEFECT", "CALL_OF_THE_VOID", "REAP", "BEAT_DOWN", "JACKPOT"}
    owners = {"HELLO_WORLD": "故障机器人", "QUASAR": "储君", "MANIFEST_AUTHORITY": "储君", "SPECTRUM_SHIFT": "储君", "CALL_OF_THE_VOID": "亡灵契约师"}
    for effect, evidence in proof["generation"].items():
        observed = set(evidence["seen"])
        positive = examples & observed
        owner = owners.get(effect, "铁甲战士")
        for cid in sorted(examples & v5.gamedb("cards").keys()):
            spec = card(cid)
            color = spec["character"]
            wanted = transform.pool(cid)  # 常规角色牌的牌池即其角色归属。
            excluded = spec["rarity"] not in RARITIES or cid in {"FEED", "ALCHEMIZE", "HAND_OF_GREED", "ROYALTIES"}
            if effect == "SPLASH":
                excluded |= color not in POOLS - {"ironclad"} or spec["type"] != "Attack"
            elif effect in {"QUASAR", "COLORLESS_POTION", "MANIFEST_AUTHORITY", "SPECTRUM_SHIFT", "JACK_OF_ALL_TRADES"}:
                excluded |= color != "colorless" or (effect == "JACK_OF_ALL_TRADES" and cid == effect)
            else:
                excluded |= transform.POOL_NAMES.get(wanted) != owner
                if effect == "HELLO_WORLD":
                    excluded |= spec["rarity"] != "Common"
                if effect == "JACKPOT":
                    excluded |= spec["cost"] != 0 or spec["x_cost"]
                if effect in {"ATTACK_POTION", "SKILL_POTION", "POWER_POTION"}:
                    excluded |= spec["type"].upper() != effect.split("_")[0]
            assert not (excluded and cid in observed), (effect, cid)
            if cid not in positive and not excluded:
                continue
            yield "generation", "possible_" + effect.lower(), (effect, cid), (
                f"你是{owner}，在单人战斗中启动{cn(effect)}的随机造牌效果。它可能提供{cn(cid)}吗？",
                f"{owner}在全解锁单人对局触发{cn(effect)}。判断：{cn(cid)}有资格出现在这次的随机结果里。"), not excluded
    for owner, color in ((a, b) for a in transform.CHARACTERS.values() for b in transform.CHARACTERS.values() if a != b):
        for effect in ("万花筒单屏", "一次飞溅"):
            yield "generation", "color_model", (owner, color), (
                f"你是{owner}，五个角色全解锁。{effect}的三张候选里，可能有两张不同的{color}牌吗？",
                f"{owner}的牌库全解锁。在{effect}看到的三张牌中，判断：可以同时出现两张来自{color}的不同牌。"), effect == "一次飞溅"


def records(proof: Record) -> tuple[list[Record], list[Record], list[tuple[Record, str]]]:
    rows: dict[str, list[Record]] = {"train": [], "exam": []}
    refs = []

    def add(topic: str, family: str, split: str, question: str, answer, form: str, wrong=(), scene=None):
        sid = f"{base.NAME}/random/{topic}/{family}/{split}/{base.digest(question)}"
        qtype = {"choice": "rule", "calc": "calculation", "yes_no": "application"}[form]
        meta: Record = {"category": "hidden_rules", "rule_group": "random", "rule_kind": {"choice": "recall", "calc": "calc", "yes_no": "judge"}[form],
                        "random_topic": topic, "origin": "hidden_rules_random", "source_class": "base", "entity_id": None, "character": None, "question_type": qtype,
                        "template_id": f"random/{topic}/{family}/{split}", "answer_sources": [{"kind": "rule_reference", "path": x} for x in SOURCES[topic]] + [{"kind": "rule_reference", "path": "log/随机效果概率排查.md"}]}
        if scene is not None:
            meta.update(scenario_key=scene, seed=SEEDS[split])
        choices = None
        if form == "choice":
            choices, answer = v5.choices_for(answer, list(wrong), sid)
        item = v5.exam_record(sid, question, answer, form, meta, category="hidden_rules", entity=None, qtype=qtype, choices=choices)
        row = v5.protocol_row(sid, item["question"], answer, form, meta, choices=choices)
        rows[split].append(row if split == "train" else item)
        refs.append((item, row["completion"][0]["content"]))

    for topic, question, real, *rest in facts():
        *wrong, name = rest
        effect = "失物盒" if name == "LOSE" else cn(name) if name.isascii() else name
        add(topic, "recall", "train", f"关于{effect}，{question}？", real, "choice", wrong)
        add(topic, "recall", "exam", f"哪项正确描述{effect}？考查：{question}。", real, "choice", wrong)
    buckets: dict[tuple[str, str, str, bool | None], list[tuple[str, str, bool | float]]] = defaultdict(list)
    for topic, family, state, questions, value in cases(proof):
        scene = base.digest(("random", topic, family, state))
        split = "exam" if int(scene, 16) % 4 == 0 else "train"
        is_boolean = type(value) is bool
        buckets[topic, family, split, value if is_boolean else None].append((scene, questions[split == "exam"], value))
    for (topic, family, split, value), bucket in sorted(buckets.items()):
        rng = random.Random(f"{SEEDS[split]}:{topic}:{family}:{value}")
        if value is None:
            n = min(len(bucket), 16 if split == "train" else 6)
        else:
            partner = buckets.get((topic, family, split, not value), [])
            n = min(len(bucket), len(partner), 6 if split == "train" else 3)
        for scene, question, answer in rng.sample(bucket, n):
            if value is None:
                question += " 四舍五入到小数点后四位，只填数值。"
            add(topic, family, split, question, answer, "calc" if value is None else "yes_no", scene=scene)
    for split, split_rows in rows.items():
        random.Random(SEEDS[split]).shuffle(split_rows)
    return rows["train"], rows["exam"], refs


def build(out: Path, proof: Record) -> Record:
    prior = json.loads((base.OUT / "build_report.json").read_text())
    original_train, original_exam, original_refs = base.make_records()
    appendix_train, appendix_exam, appendix_refs = transform.records()
    train, exam = original_train + appendix_train, original_exam + appendix_exam
    data: dict[str, bytes] = {}
    for filename, rows in (("qa.jsonl", train), ("exam.jsonl", exam)):
        data[filename] = encode(rows)
        assert hashlib.sha256(data[filename]).hexdigest() == PREFIX[filename], filename
        existing = base.OUT / filename
        assert not existing.exists() or existing.read_bytes().startswith(data[filename]), filename
    new_train, new_exam, refs = records(proof)
    train += new_train
    exam += new_exam
    # 扩展独立检查种子；复用旧门禁时不把扩展种子误当成旧分组。
    exam_for_validation = [row if row["metadata"].get("seed") not in {transform.SEEDS["exam"], SEEDS["exam"]} else
                           {**row, "metadata": {**row["metadata"], "seed": base.HOLDOUT.start}} for row in exam]
    all_refs = original_refs + appendix_refs + refs
    audit = base.validate(train, exam_for_validation, all_refs)
    assert all(grade_question(answer, item)["correct"] for item, answer in refs)
    matrix = Counter((str(split), str(r["metadata"]["random_topic"]), str(r["metadata"]["rule_kind"])) for split, rows in (("train", new_train), ("exam", new_exam)) for r in rows)
    audit.update(qa_rows=len(train), exam_rows=len(exam), added_rows={"train": len(new_train), "exam": len(new_exam)},
                 added_distribution={"/".join(k): v for k, v in sorted(matrix.items())},
                 strict_passed=len(all_refs), prior_seven_sha256=PREFIX,
                 distribution=base.summarize(train, exam), verification={**prior.get("verification", {}), "random": proof})
    out.mkdir(parents=True, exist_ok=True)
    audit["sha256"] = {}
    for fname, extra in (("qa.jsonl", new_train), ("exam.jsonl", new_exam)):
        content = data[fname] + encode(extra)
        (out / fname).write_bytes(content)
        audit["sha256"][fname] = hashlib.sha256(content).hexdigest()
    (out / "build_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return {k: audit[k] for k in ("qa_rows", "exam_rows", "added_rows", "added_distribution", "strict_passed", "checks", "sha256")}


def encode(rows: list[Record]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=base.OUT)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    proof = verify()
    if args.probe_only:
        print(json.dumps(proof, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(build(args.out, proof), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
