"""随机效果知识增量：公开规则、模拟器实例和历史前缀。"""
import hashlib
import json
from collections import Counter
from fractions import Fraction as Q

from datagen.knowledge import hidden_rules_random as rnd
from eval.knowledge_exam import grade_question


def test_random_probability_formulas():
    assert rnd.pct(rnd.p_need(rnd.base_rare(6), 3)) == 8.7327
    assert rnd.pct(rnd.p_need(rnd.base_rare(7), 3)) == 4.4037
    assert rnd.p_need(Q(3, 4), 2) == Q(15, 16)
    assert rnd.p_two_hit_kill(3, 1, 2) == Q(1)
    assert rnd.p_two_hit_kill(3, 2, 2) == Q(7, 18)
    assert rnd.p_two_hit_kill(4, 2, 2) == Q(1)


def test_random_native_hello_world_and_jackpot():
    results = [rnd.inspect_effect(rnd.PROBE_SEED + i, "HELLO_WORLD", bool(i % 2)) for i in range(12)]
    assert all(len({r["id"] for r in batch}) == len(batch) == 2 for batch in results)
    assert all(rnd.card(r["id"])["rarity"] == "Common" for batch in results for r in batch)
    cs = rnd.combat(rnd.PROBE_SEED + 19, ["JACKPOT", "BASH"], character="Regent")
    rnd.play(cs, "JACKPOT")
    hand = rnd.snapshot(cs)["deck"]["hand"]
    index = next(i for i, row in enumerate(hand) if rnd.card_id(row["id"]) == "QUASAR")
    assert not any(a.get("card_index") == index for a in cs.legal_actions() if a["action"] == "play")
    raw = rnd.snapshot(cs)
    raw["player"]["stars"] = 2
    cs = rnd.rebuild(raw)
    rnd.play(cs, "QUASAR")
    assert rnd.snapshot(cs)["player"].get("stars", 0) == 0
    assert len(cs.pending_choice()["cards"]) == 3


def test_random_artifacts_preserve_prior_rows_and_grade():
    output = rnd.base.OUT
    report = json.loads((output / "build_report.json").read_text())
    train, exam, refs = rnd.records(report["verification"]["random"])
    assert len(train) == report["added_rows"]["train"]
    assert len(exam) == report["added_rows"]["exam"]
    assert not any(report["checks"].values())
    scene_sets = []
    for file, old_total, added, split in (("qa.jsonl", 1016, train, "train"), ("exam.jsonl", 430, exam, "exam")):
        full = (output / file).read_bytes()
        raw_rows = full.splitlines(keepends=True)
        assert hashlib.sha256(b"".join(raw_rows[:old_total])).hexdigest() == rnd.PREFIX[file]
        assert hashlib.sha256(full).hexdigest() == report["sha256"][file]
        assert raw_rows[old_total:] == rnd.encode(added).splitlines(keepends=True)
        scenes = [r["metadata"] for r in added if "scenario_key" in r["metadata"]]
        assert {m["seed"] for m in scenes} == {rnd.SEEDS[split]}
        scene_sets.append({m["scenario_key"] for m in scenes})
    assert not scene_sets[0] & scene_sets[1]
    balance = Counter()
    for item, answer in refs:
        scores = grade_question(answer, item)
        assert scores["correct"], item["id"]
        if item["metadata"]["rule_kind"] == "judge":
            balance[item["metadata"]["template_id"]] += 1 if item["answer"] else -1
        elif item["metadata"]["rule_kind"] == "calc":
            float(answer.splitlines()[-1])
    assert not any(balance.values())
