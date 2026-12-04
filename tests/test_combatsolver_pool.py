"""真 CombatSolver 常驻进程池与评估入口：参数、缓存、结果口径；宿主已构建且有入场数据时跑一场常驻对新进程的一致性。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.combatsolver_bridge.spec import COMMON_ARGS, harness_env, harness_path
from scripts.combatsolver_eval import (
    PURPOSES,
    REPRODUCIBLE_BUDGET_MS,
    TIERS,
    ResultCache,
    cache_key,
    summarize,
    tier_args,
)

ENTRIES = Path("log/combatsolver_duel_20261117/entries")


def test_purposes_cover_rooms_and_known_tiers() -> None:
    for plan in PURPOSES.values():
        assert set(plan) == {"boss", "elite", "monster"}
        assert set(plan.values()) <= set(TIERS)
    # 普通战快档、精英中档；首领按用途
    assert PURPOSES["compare"] == {"boss": "medium", "elite": "medium", "monster": "fast"}
    assert PURPOSES["ceiling"]["boss"] == "veryhigh" and PURPOSES["rough"]["boss"] == "fast"


def test_tier_args_reproducible_budget_and_common_flags() -> None:
    args = tier_args("fast")
    assert args[args.index("--budget-ms") + 1] == str(REPRODUCIBLE_BUDGET_MS)
    assert args[args.index("--beam") + 1] == "20" and args[args.index("--nodes") + 1] == "20000"
    assert all(flag in args for flag in COMMON_ARGS)
    assert args[-2:] == ["--potion-policy", "Disabled"]
    assert "--dop" not in args  # 并行度由池统一给


def test_harness_env_gc_switch() -> None:
    assert harness_env()["DOTNET_gcServer"] == "0"
    env = harness_env(dop=4, gc_server=True)
    assert env["DOTNET_gcServer"] == "1" and env["DOTNET_GCHeapCount"] == "4"


def test_cache_key_depends_on_spec_args_dop() -> None:
    spec = {"hp": 50, "deck": [{"id": "STRIKE"}]}
    base = cache_key(spec, tier_args("fast"), 1, None)
    assert base == cache_key(json.loads(json.dumps(spec)), tier_args("fast"), 1, "v0.50.1")
    assert base != cache_key(spec, tier_args("medium"), 1, None)
    assert base != cache_key(spec, tier_args("fast"), 4, None)
    assert base != cache_key(dict(spec, hp=49), tier_args("fast"), 1, None)


def test_result_cache_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    cache = ResultCache(path)
    cache.put("k", {"loss": 3, "won": True})
    again = ResultCache(path)
    assert again.get("k") == {"loss": 3, "won": True, "cache_key": "k"}
    assert again.get("other") is None


def test_summarize_win_death_and_error() -> None:
    win = summarize({"exit": 0, "wall": 1.0, "metrics": {"onlyDeathRoutes": False, "combatEndedTurn": 5,
                                                          "finalHp": 40, "projectedBattleHpLost": 12}}, 52)
    assert win["status"] == "ok" and win["won"] and win["loss"] == 12
    dead = summarize({"exit": 0, "wall": 1.0, "metrics": {"onlyDeathRoutes": True, "combatEndedTurn": None,
                                                           "finalHp": 0, "projectedBattleHpLost": 9}}, 52)
    assert dead["dead"] and dead["loss"] == 52
    error = summarize({"exit": 1, "wall": 1.0, "tail": "boom"}, 52)
    assert error["status"] == "error" and "boom" in error["error"]


def _first_monster() -> dict | None:
    for path in sorted(ENTRIES.glob("A/*/seed-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["room_type"] == "monster" and row.get("ours"):
                return row
    return None


@pytest.mark.skipif(not harness_path().exists() or not ENTRIES.exists(), reason="需要已构建的离线宿主与入场数据")
def test_resident_matches_fresh_process(tmp_path: Path) -> None:
    from scripts.combatsolver_bridge.pool import HarnessPool
    from scripts.combatsolver_bridge.spec import run_harness
    from scripts.combatsolver_duel import pre_combat_hp, turn_one_choices

    row = _first_monster()
    assert row is not None
    spec = dict(row["spec"], rng_post=row["sim_turn1"]["rng"], hp=pre_combat_hp(row),
                turn1_choices=turn_one_choices(row))
    args = tier_args("fast")
    fresh = run_harness(spec, tmp_path / "fresh", [*args, "--dop", "1"], gc_server=True)
    with HarnessPool(1, dop=1, workdir=tmp_path / "pool") as pool:
        first = pool.run(spec, args)
        # 换一档再换回来：常驻进程按场重设预算
        pool.run(spec, tier_args("medium"))
        second = pool.run(spec, args)
        probe = pool.run(spec, [], milestone="M1")
    for res in (first, second):
        assert res["exit"] == 0
        for key in ("totalExpanded", "projectedBattleHpLost", "combatEndedTurn", "finalHp"):
            assert res["metrics"][key] == fresh["metrics"][key]
        assert res["plan"] == fresh["plan"]
    assert probe["exit"] == 0 and "turn1" in probe and not probe.get("metrics")


def test_mad_science_members_decode() -> None:
    from scripts.combatsolver_bridge.spec import mad_science_members

    # 模拟器打包：类型 << 4 | 附加效果；Power=2、Improvement=9 → 41
    assert mad_science_members(41) == {"TinkerTimeType": "Power", "TinkerTimeRider": "Improvement"}
    assert mad_science_members(0) == {"TinkerTimeType": "Attack", "TinkerTimeRider": "None"}
    assert mad_science_members((1 << 4) | 4) == {"TinkerTimeType": "Skill", "TinkerTimeRider": "Energized"}


def test_card_entries_carry_mad_science_variant() -> None:
    from scripts.combatsolver_bridge.spec import card_entries

    class FakeRm:
        def master_deck_detailed(self):
            return [("StrikeIronclad", False), ("MadScience", True)]

        def master_deck_enchantments(self):
            return [None, None]

    raw = {"deck": {"hand": [{"id": "STRIKE_IRONCLAD", "stable_idx": 0}],
                    "draw_pile": [{"id": "MAD_SCIENCE", "stable_idx": 1, "combat_vars": {"generic": 39}}]}}
    deck = card_entries(FakeRm(), raw)
    assert deck[1]["id"] == "MAD_SCIENCE"
    assert deck[1]["members"] == {"TinkerTimeType": "Power", "TinkerTimeRider": "Expertise"}
    assert "members" not in deck[0]


def _entry(predicate) -> dict | None:
    for path in sorted(ENTRIES.glob("*/*/seed-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("ours") and predicate(row):
                return row
    return None


@pytest.mark.skipif(not harness_path().exists() or not ENTRIES.exists(), reason="需要已构建的离线宿主与入场数据")
def test_imbued_and_mad_science_fights_build_and_solve(tmp_path: Path) -> None:
    """注能附魔（第一回合自动打出，原先离线段错误）建局到第一回合；带疯狂科学实例状态的战斗快档求解不报回放失败。"""
    from scripts.combatsolver_bridge.pool import HarnessPool
    from scripts.combatsolver_duel import pre_combat_hp, turn_one_choices

    def spec_of(row: dict) -> dict:
        return dict(row["spec"], rng_post=row["sim_turn1"]["rng"], hp=pre_combat_hp(row),
                    turn1_choices=turn_one_choices(row))

    imbued = _entry(lambda r: any(c.get("enchantment") == "IMBUED" for c in r["spec"]["deck"]))
    mad = _entry(lambda r: r["room_type"] == "monster" and any(c["id"] == "MAD_SCIENCE" for c in r["spec"]["deck"]))
    assert imbued is not None and mad is not None
    mad_spec = spec_of(mad)
    for card in mad_spec["deck"]:
        if card["id"] == "MAD_SCIENCE":
            card["members"] = {"TinkerTimeType": "Skill", "TinkerTimeRider": "Energized"}
    with HarnessPool(1, dop=1, workdir=tmp_path / "pool") as pool:
        built = pool.run(spec_of(imbued), [], milestone="M1")
        solved = pool.run(mad_spec, tier_args("fast"))
    assert built["exit"] == 0 and "turn1" in built
    assert solved["exit"] == 0 and solved["metrics"], solved.get("tail")
