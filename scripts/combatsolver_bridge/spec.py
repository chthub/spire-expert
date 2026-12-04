"""模拟器入场状态 → 真 CombatSolver 离线宿主的建局规格，以及调用宿主的薄封装。

上帝视角诊断专用（NOSL）：规格含真实随机数游标，结果只用于战斗上限诊断与模拟器对拍，
不进入模型输入、训练标签或正式评测。
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DOTNET = Path(os.environ.get("STS2_CS_DOTNET", str(ROOT / "third_party/dotnet/dotnet")))
WORKTREES = {"v0.50.1": "CombatSolver_v0501", "44ce10c4": "CombatSolver_pre0113"}


def harness_path(rev: str | None = None) -> Path:
    if os.environ.get("STS2_CS_HARNESS"):
        return Path(os.environ["STS2_CS_HARNESS"])
    rev = rev or os.environ.get("CS_REV", "v0.50.1")
    return ROOT / "third_party" / WORKTREES[rev] / ".local/tool-build/OfflineSearchHarness/bin/Release/net9.0/OfflineSearchHarness.dll"


USER_ARGS = ["--profile", "Custom", "--beam", "135", "--nodes", "50000", "--card-branches", "72",
             "--pile-branches", "18", "--hand-branches", "24", "--budget-ms", "300000"]
MEDIUM_ARGS = ["--profile", "Medium", "--budget-ms", "120000"]
# 极高预设：Beam 135、节点 50 万、出牌分支 72、堆选择 42、手牌选择 54、300 秒（用户实测“几十连胜”时的设置）
VERYHIGH_ARGS = ["--profile", "VeryHigh", "--budget-ms", "300000"]
COMMON_ARGS = ["--search-mode", "Coordinator", "--use-portfolio", "--production-budget", "--stop-at-zero-loss"]
COMBAT_STREAMS = ("combat_card_generation", "combat_card_selection", "combat_energy_costs", "combat_orbs",
                  "combat_potion_generation", "combat_targets")
CHARACTER_IDS = {"Ironclad": "IRONCLAD", "Silent": "SILENT", "Defect": "DEFECT", "Regent": "REGENT",
                 "Necrobinder": "NECROBINDER"}
ROOM = {"monster": "Monster", "elite": "Elite", "boss": "Boss", "event": "Monster"}


def snake(name: str) -> str:
    import re

    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).upper()


TINKER_TYPES = {0: "Attack", 1: "Skill", 2: "Power"}
TINKER_RIDERS = ("None", "Sapping", "Violence", "Choking", "Energized", "Wisdom", "Chaos", "Expertise", "Curious",
                 "Improvement")


def mad_science_members(generic: int) -> dict[str, str]:
    """模拟器把疯狂科学的（类型, 附加效果）打包在 generic 里：类型 << 4 | 附加效果；换成游戏 MadScience 的两个存档属性。"""
    rider = generic & 0xF
    return {"TinkerTimeType": TINKER_TYPES.get(generic >> 4, "Attack"),
            "TinkerTimeRider": TINKER_RIDERS[rider] if rider < len(TINKER_RIDERS) else "None"}


def card_entries(rm: Any, raw: dict[str, Any]) -> list[dict[str, Any]]:
    """主牌组（原顺序）；引擎内部名换成游戏 Id.Entry（以第一回合各牌堆里出现的 id 为准）。"""
    detailed = rm.master_deck_detailed()
    enchants = rm.master_deck_enchantments()
    present = {c["id"] for pile in raw["deck"].values() if isinstance(pile, list) for c in pile if isinstance(c, dict)}
    # 疯狂科学的打造时间类型与附加效果只在战斗内牌的 combat_vars.generic 里（主牌组接口不给）；按实例序号对应主牌组顺序
    in_combat = sorted((c for pile in raw["deck"].values() if isinstance(pile, list) for c in pile
                        if isinstance(c, dict) and c.get("id") == "MAD_SCIENCE"), key=lambda c: c.get("stable_idx", 0))
    mad_science = iter([int((c.get("combat_vars") or {}).get("generic", 0)) for c in in_combat] + [0] * 64)
    out = []
    for (card, upgraded), enchant in zip(detailed, enchants):
        game_id = snake(card)
        if game_id not in present:
            for candidate in (game_id.removesuffix("_CARD"), game_id.replace("_", "")):
                if candidate in present:
                    game_id = candidate
                    break
        item: dict[str, Any] = {"id": game_id, "engine_id": card, "upgrades": int(upgraded)}
        if game_id == "MAD_SCIENCE":
            item["members"] = mad_science_members(next(mad_science))
        if enchant:
            item["enchantment"], item["enchantment_amount"] = enchant[0], int(enchant[1])
        out.append(item)
    return out


def make_spec(env: Any, pre_counters: dict[str, int], combat_streams: dict[str, int], raw: dict[str, Any],
              *, floor_offset: int = -1) -> dict[str, Any]:
    """env 处于新战斗的玩家第一回合；pre_counters 为入场前一步的整局随机流游标。"""
    rm = env.rm
    room = rm.current_room() or {}
    counters = dict(pre_counters)
    counters.update(combat_streams)
    counters.pop("run_manager", None)
    full = rm.full_map() or {}
    second = full.get("second_boss")
    coord = room.get("map_coord")
    is_second = bool(second and coord and (second.get("col"), second.get("row")) == tuple(coord))
    player = raw["player"]
    return {
        "character": CHARACTER_IDS[env.character], "ascension": int(rm.ascension_level),
        "act_index": int(rm.act_index) - 1, "room_type": ROOM[room.get("room_type", "monster")],
        "encounter": env.combat_state().encounter_id, "second_boss": is_second,
        "deck": card_entries(rm, raw),
        "relics": [{k: v for k, v in r.items()} for r in player.get("relics", [])],
        "potions": [p.get("id") if isinstance(p, dict) else p for p in player.get("potions", []) if p],
        "potion_slots": int(player.get("potion_slots") or 0) or None,
        "hp": int(player["hp"]), "max_hp": int(player["max_hp"]), "gold": int(player.get("gold") or 0),
        "floor_before_enter": int(raw["total_floor"]) + floor_offset,
        "rng": {"run_seed": int(rm.run_seed), "counters": counters},
    }


def sim_turn1(raw: dict[str, Any]) -> dict[str, Any]:
    """模拟器第一回合的可比摘要（与宿主 Dump 对齐的字段）。"""
    deck = raw["deck"]

    def pile(name: str) -> list[tuple[str, int]]:
        return [(c["id"], int(c.get("upgraded") or 0)) for c in deck.get(name, [])]

    return {
        "hp": raw["player"]["hp"], "max_hp": raw["player"]["max_hp"], "energy": raw["player"].get("energy"),
        "block": raw["player"].get("block"),
        "hand": pile("hand"), "draw": pile("draw_pile"), "discard": pile("discard_pile"),
        "exhaust": pile("exhaust_pile"),
        "enemies": [{"kind": e["kind"], "hp": e["hp"], "max_hp": e["max_hp"], "block": e.get("block", 0),
                     "move": e.get("move_state"),
                     "powers": sorted((p.get("id") or p.get("name") or p.get("kind"), p.get("amount")) for p in e.get("powers", []))}
                    for e in raw["encounter"]],
        "player_powers": sorted((p.get("id") or p.get("name") or p.get("kind"), p.get("amount")) for p in raw["player"].get("powers", [])),
        "rng": {k: v for k, v in raw["rng"]["counters"].items()},
    }


def harness_env(*, dop: int = 1, gc_server: bool = False) -> dict[str, str]:
    """宿主进程环境。gc_server=True 用服务器 GC、堆数＝并行度（搜索快约 36%，结果不变）；默认沿用工作站 GC。"""
    env = dict(os.environ, DOTNET_ROOT=str(DOTNET.parent), DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1",
               DOTNET_gcServer="1" if gc_server else "0",
               DOTNET_GCHeapHardLimit=os.environ.get("BRIDGE_HEAP_LIMIT", "0x300000000"))
    if gc_server:
        env["DOTNET_GCHeapCount"] = str(max(1, dop))
    return env


def run_harness(spec: dict[str, Any], out_dir: Path, args: list[str], *, timeout: float = 1800,
                dump: bool = True, milestone: str | None = None, rev: str | None = None,
                extra_env: dict[str, str] | None = None, gc_server: bool = False) -> dict[str, Any]:
    """一个宿主进程：按规格建局（可选只到 M1），返回 dump 与 result。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    dop = int(args[args.index("--dop") + 1]) if "--dop" in args else 1
    env = harness_env(dop=dop, gc_server=gc_server)
    env["SPIRE_BRIDGE_SPEC"] = str(spec_path)
    env.update(extra_env or {})
    if dump:
        env["SPIRE_BRIDGE_DUMP"] = str(out_dir / "turn1.json")
    command = [str(DOTNET), str(harness_path(rev)), "--label", out_dir.name, "--out", str(out_dir), *args]
    if milestone:
        command += ["--milestone", milestone]
    started = time.monotonic()
    try:
        proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout, check=False)
        code, tail = proc.returncode, (proc.stdout[-3000:] + proc.stderr[-3000:])
    except subprocess.TimeoutExpired:
        code, tail = -9, "timeout"
    result: dict[str, Any] = {"exit": code, "wall": time.monotonic() - started}
    if code != 0:
        result["tail"] = tail
    return collect_outputs(out_dir, result)


def collect_outputs(out_dir: Path, result: dict[str, Any]) -> dict[str, Any]:
    """读宿主落盘的第一回合导出与 harness-result.json，并入 result。"""
    if (out_dir / "pimc-result.json").exists():
        result["pimc"] = json.loads((out_dir / "pimc-result.json").read_text(encoding="utf-8"))
    if (out_dir / "turn1.json").exists():
        result["turn1"] = json.loads((out_dir / "turn1.json").read_text(encoding="utf-8"))
    harness = out_dir / "harness-result.json"
    if harness.exists():
        data = json.loads(harness.read_text(encoding="utf-8"))
        result["metrics"] = data.get("pruneCounters")
        result["solver_metrics_wall"] = data.get("wallSeconds")
        result["time_boundary"] = data.get("timeBoundaryObserved")
        result["peak_ws_mb"] = round((data.get("peakProcessWorkingSetBytes") or 0) / 2**20)
        result["plan"] = (data.get("search") or {}).get("planActions")
        result["error"] = data.get("error")
        result["steps"] = {step["Name"].split()[0]: step["Milliseconds"] for step in data.get("steps") or []}
    return result
