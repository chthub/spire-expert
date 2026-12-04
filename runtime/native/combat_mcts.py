"""Frozen honest MCTS, with every committed action executed by the real native host.

The policy receives ONLY a belief_view clone. A separate diagnostic mirror is
used only to replay ALREADY EXECUTED actions when a native card-selection
coroutine must be retained. Its real RNG/order never reaches the search.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from combat_common import ROOT, battle, honest_native, sha
from combat_common import wire as encode
from combat_compare import compare_board
from combat_host import DLL, Host, W
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone

sys.path.insert(0, str(W / "out/combat-runtime/python"))
for env_key in list(os.environ):
    if env_key.startswith(("STS2_RUNAI_", "STS2_ROLLOUT_", "STS2_MCTS_")):
        os.environ.pop(env_key)
os.environ.update(
    STS2_RUNAI_HONEST="belief",
    STS2_RUNAI_MCTS_OVERRIDES="c_puct=1.0,leaf_playouts=4",
    RAYON_NUM_THREADS="1",
)
engine: Any = import_module("sts2_rs")
from native_wire import choice_indices, opening_choice, opening_options, wire
from sts2_hint.adapter import registry_card_id

assert engine.src_hash() == "f79571bdc1e03746"
HOST = None


def clean_numbers(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_numbers(v) for v in value]
    return value


def indexed_native(raw):
    # An index is required by the adapter. Unknown pile positions were removed
    # from the visible snapshot; re-index its CANONICAL order, never real order.
    shaped = dict(raw)
    shaped["draw_pile"] = [
        dict(card, index=i) for i, card in enumerate(raw.get("draw_pile") or [])
    ]
    return shaped


def to_step(action):
    match action["action"]:
        case "play_card":
            return {
                "action": "play",
                "card_index": action["hand_idx"],
                "target_index": action.get("target_index"),
            }
        case "drink_potion":
            return {
                "action": "potion",
                "slot": action["potion_slot"],
                "target_index": action.get("target_index"),
            }
        case "end_turn":
            return {"action": "end_turn"}
        case other:
            raise ValueError(f"Unsupported normal action: {other}")


def from_root_action(action):
    match action["action"]:
        case "play":
            return {
                "action": "play_card",
                "hand_idx": action["card_index"],
                "target_index": action.get("target_index"),
            }
        case "potion":
            return {
                "action": "drink_potion",
                "potion_slot": action["slot"],
                "target_index": action.get("target_index"),
            }
        case "end_turn":
            return {"action": "end_turn"}
        case other:
            raise ValueError(f"Unsupported root action: {other}")


def native_index(obs, board, action):
    name = action["action"]
    target = action.get("target_index")
    enemies = [
        i
        for i, token in enumerate(obs.tok_ints)
        if int(token[0]) == TokenKind.CREATURE and int(token[2]) == Zone.ENEMY
    ]
    target_record = None if target is None else enemies[target]
    if name == "play_card":
        hand = [
            i
            for i, token in enumerate(obs.tok_ints)
            if int(token[0]) == TokenKind.CARD and int(token[2]) == Zone.HAND
        ]
        obj = hand[action["hand_idx"]]
        kind = ActionKind.PLAY_CARD
    elif name == "drink_potion":
        belt = sorted(board["player"].get("potions") or [], key=lambda p: p["index"])
        slot = belt[action["potion_slot"]]["index"]
        matches = [
            i
            for i, token in enumerate(obs.tok_ints)
            if int(token[0]) == TokenKind.POTION
            and int(token[2]) == Zone.ALLY
            and int(obs.tok_feats[i, 0]) == slot
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot bind physical potion slot {slot}: {matches}")
        obj, kind = matches[0], ActionKind.USE_POTION
    elif name == "end_turn":
        matches = [
            i
            for i, candidate in enumerate(obs.cand_ints)
            if int(candidate[0]) == ActionKind.END_TURN
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot bind end_turn: {matches}")
        return matches[0]
    else:
        raise ValueError(f"Cannot bind native action {action}")
    matches = []
    for i, candidate in enumerate(obs.cand_ints):
        if int(candidate[0]) != kind or int(candidate[1]) != obj:
            continue
        b = int(candidate[2])
        if target_record is not None and b != target_record:
            continue
        if target_record is None and b >= 0 and int(obs.tok_ints[b, 2]) == Zone.ENEMY:
            continue
        matches.append(i)
    if len(matches) != 1:
        raise ValueError(
            f"No unique native action binding: {action}, matches={matches}"
        )
    return matches[0]


class Mcts:
    def begin(self, row, world):
        self.row = row
        self.world = world
        self.agent = engine.MctsCombatAgent(seed=0, sims=1000, boss_sims=4000)
        self.diagnostic: Any = None
        self.past_action = None
        self.selection = None
        self.ui_queue = []
        self.ui_selected = []
        self.choice_signature = None
        self.calls = self.search_ns = self.export_ns = self.replays = self.filtered = 0
        self.input_mismatches = Counter()
        self.opening_diff = None

    def opening(self, opening):
        pass

    def convert(self, raw):
        payload, drops = wire(
            indexed_native(raw),
            {"role": self.row["character"].capitalize(), "ascension": 10},
        )
        if drops:
            raise ValueError(f"unrepresentable_native_state: dropped={drops}")
        return payload

    def manager(self, state):
        if not state.draw_pile_knowledge()["deferred_draw_order"]:
            raise AssertionError("Only a belief_view clone may enter the policy")
        rm = engine.RunManager(
            seed=0,
            character=self.row["character"].capitalize(),
            ascension_level=10,
            game_version="v0.111.0",
            player_choices=True,
        )
        rm.debug_enter_combat(
            state, "monster" if self.row["room"] == "event" else self.row["room"]
        )
        return rm

    def search(self, rm):
        started = time.perf_counter_ns()
        try:
            record = self.agent.step(rm)
        except BaseException as exc:
            if type(exc).__name__ != "PanicException":
                raise
            raise RuntimeError(f"frozen_rust_search_panic: {exc}") from exc
        self.search_ns += time.perf_counter_ns() - started
        self.calls += 1
        if record is None:
            raise ValueError("Frozen MCTS has no action on native decision")
        return record

    def commit_past_selection(self):
        if self.selection is None:
            return
        picked, maximum, kind = self.selection
        result = self.diagnostic.apply_step({"action": "choose", "selection": picked})
        pending = self.diagnostic.pending_choice()
        if (
            0 < len(picked) < maximum
            and pending is not None
            and pending["kind"] == kind
        ):
            result = self.diagnostic.apply_step({"action": "choose", "selection": []})
        if result in {"illegal_play", "invalid_target", "invalid_action"}:
            raise ValueError(f"diagnostic_selection_replay_rejected: {result}")
        self.replays += 1
        self.selection = None

    @staticmethod
    def signature(choice):
        return sha({k: v for k, v in choice.items() if k != "selected"})

    def ui_click(self, obs, choice) -> tuple[int, dict[str, Any]]:
        if (
            self.signature(choice) != self.choice_signature
            or choice["selected"] != self.ui_selected
        ):
            raise ValueError(
                "New native information interrupted the deterministic UI selection plan"
            )
        item = self.ui_queue.pop(0)
        if item == "confirm":
            matches = [
                i
                for i, c in enumerate(obs.cand_ints)
                if int(c[0]) == ActionKind.CONFIRM_SELECTION
            ]
            if len(matches) != 1:
                raise ValueError(
                    "Native choice does not expose the planned confirmation"
                )
            return matches[0], {"executor": "MCTS", "ui_only": "confirm"}
        unselected = [
            i for i in range(len(choice["cards"])) if i not in self.ui_selected
        ]
        candidates = [
            i
            for i, c in enumerate(obs.cand_ints)
            if int(c[0]) == ActionKind.SELECT_CARD
        ]
        if len(candidates) != len(unselected):
            raise ValueError("Native card-selection option count disagrees")
        action = candidates[unselected.index(item)]
        self.ui_selected.append(item)
        return action, {
            "executor": "MCTS",
            "ui_only": "selected_card",
            "native_option": item,
        }

    def opening_continuation(self, raw, payload):
        choice = raw["native_choice"]
        screen = {**choice, "combat": raw}
        opening = opening_choice(screen)
        if opening is None:
            raise ValueError(
                f"unsupported_native_opening_choice: {choice.get('source_model')}, {choice.get('source')}, {choice.get('prompt_key')}"
            )
        options, kind = opening_options(opening, raw, choice["cards"])
        self.diagnostic = engine.state_from_dict(payload)
        self.diagnostic.open_injected_choice(
            kind,
            options,
            choice["min_select"],
            min(len(options), choice["max_select"]),
            can_skip=bool(choice["cancelable"]),
        )
        if not self.diagnostic.arm_turn_start_resume(opening[0]):
            raise ValueError(f"unsupported_native_turn_start_resume: {opening[0]}")

    def choice_plan(self, raw, obs):
        payload = self.convert(raw)
        choice = raw["native_choice"]
        if choice["selected"]:
            raise ValueError("Unexpected preselected native choice without UI plan")
        if self.past_action is not None:
            # Only NOW, after the real host has committed it, replay the past
            # action in the diagnostic copy. Never ask this copy to choose.
            result = self.diagnostic.apply_step(to_step(self.past_action))
            self.past_action = None
            self.replays += 1
            if result in {"illegal_play", "invalid_target", "invalid_action"}:
                raise ValueError(f"diagnostic_past_action_rejected: {result}")
        if self.diagnostic is None:
            self.opening_continuation(raw, payload)
        assert self.diagnostic is not None
        pending = self.diagnostic.pending_choice()
        if pending is None:
            raise ValueError("native_choice_continuation_missing_in_frozen_rust")
        mirror = engine.state_to_dict(self.diagnostic)
        # Compare continuation dynamics against the current native import in
        # the SAME frozen representation. Known import-only differences (e.g.
        # an unsupported secondary intent icon) already trigger host fallback;
        # they must not falsely invalidate the host's later choice coroutine.
        expected = engine.state_to_dict(engine.state_from_dict(payload))
        diff = compare_board(mirror, expected)
        # Unknown draw order is not an observable. The diagnostic has truth,
        # but equality here is by visible card multiset, not future order.
        for key in ("$.deck.draw_pile",):
            if key in diff:
                left, right = diff[key]
                if (
                    isinstance(left, list)
                    and isinstance(right, list)
                    and sorted(left, key=encode) == sorted(right, key=encode)
                ):
                    diff.pop(key)
        if diff:
            raise ValueError(
                f"native_choice_continuation_mismatch: {clean_numbers(diff)}"
            )
        kind = pending["kind"]
        if engine.choice_kind_is_generative(kind):
            options = [
                {
                    "id": registry_card_id(c["id"], "$.native_choice"),
                    "upgraded": bool(c.get("upgraded")),
                }
                for c in choice["cards"]
            ]
        else:
            mapping = choice_indices(
                choice["cards"], pending["cards"], range(len(choice["cards"]))
            )
            options = [pending["cards"][i] for i in mapping]
        maximum = min(choice["max_select"], len(options))
        self.diagnostic.open_injected_choice(
            kind,
            options,
            choice["min_select"],
            maximum,
            can_skip=bool(choice["cancelable"]),
            replace_parked=True,
        )
        # The only object handed to the policy has the unknown order/cursors
        # scrubbed. Real RNG is confined to replay/verification above.
        search_state = self.diagnostic.belief_view(0)
        rm = self.manager(search_state)
        remaining = list(range(len(options)))
        picked, searches = [], []
        for _ in range(maximum + 2):
            record = self.search(rm)
            action = record["action"]
            searches.append(clean_numbers(record))
            if action["action"] == "combat_resolve_choice":
                index = action.get("option")
                if index is None:
                    break
                # PendingChoice keeps original option indices while staging picks.
                if index not in remaining:
                    raise ValueError("Frozen MCTS repeated an already selected option")
                picked.append(index)
                remaining.remove(index)
            elif action["action"] == "combat_resolve_choice_take_first":
                picked.extend(remaining[: action["count"]])
                break
            else:
                raise ValueError(f"MCTS did not choose on a native choice: {action}")
            after = rm.combat_state()
            next_choice = None if after is None else after.pending_choice()
            if (
                next_choice is None
                or next_choice["kind"] != kind
                or len(picked) >= maximum
            ):
                break
        if len(picked) < choice["min_select"]:
            raise ValueError("Frozen MCTS selected fewer native cards than required")
        self.selection = picked, maximum, kind
        self.ui_queue = list(picked) + (["confirm"] if len(picked) < maximum else [])
        self.ui_selected = []
        self.choice_signature = self.signature(choice)
        if not self.ui_queue:
            raise ValueError("Empty native UI plan")
        action, info = self.ui_click(obs, choice)
        info.update(
            choice_kind=kind,
            logical_selection=picked,
            search=searches,
            belief_applied=True,
        )
        return action, info

    def choose(self, host, obs, row):
        started = time.perf_counter_ns()
        raw = host.json("native_board")
        self.export_ns += time.perf_counter_ns() - started
        choice = raw.get("native_choice")
        if self.ui_queue:
            if choice is None:
                raise ValueError("Native choice ended before the deterministic UI plan")
            return self.ui_click(obs, choice)
        self.commit_past_selection()
        if int(obs.decision) == DecisionKind.CARD_SELECT:
            if choice is None:
                raise ValueError("Native host omitted its selection state")
            return self.choice_plan(raw, obs)
        if int(obs.decision) != DecisionKind.COMBAT:
            raise ValueError(f"Unsupported native combat decision kind: {obs.decision}")
        # Diagnostic truth is retained ONLY to reconstruct a subsequent paused
        # coroutine after the committed action has actually happened.
        diagnostic_payload = self.convert(raw)
        self.diagnostic = engine.state_from_dict(diagnostic_payload)
        safe_payload = self.convert(honest_native(raw, row))
        cs = engine.state_from_dict(safe_payload)
        diff = compare_board(engine.state_to_dict(cs), safe_payload)
        if self.opening_diff is None:
            self.opening_diff = clean_numbers(diff)
        self.input_mismatches.update(diff.keys())
        rm = self.manager(cs.belief_view(0))
        record = self.search(rm)
        action = record["action"]
        rejected = None
        try:
            index = native_index(obs, raw, action)
        except (ValueError, IndexError) as exc:
            rejected = str(exc)
            roots = record.get("combat_search") or {}
            ranked = sorted(
                roots.get("actions") or [],
                key=lambda x: (x.get("q", -float("inf")), x.get("visits", 0)),
                reverse=True,
            )
            index = None
            for candidate in ranked:
                try:
                    proposal = from_root_action(candidate["action"])
                    index = native_index(obs, raw, proposal)
                    action = proposal
                    break
                except (ValueError, IndexError):
                    continue
            if index is None:
                raise ValueError(f"no_legal_native_mcts_candidate: {rejected}") from exc
            self.filtered += 1
        self.past_action = action
        return index, {
            "executor": "MCTS",
            "action": action,
            "search": clean_numbers(record),
            "belief_applied": True,
            "native_legality_filter": rejected,
            "root_input_diff": clean_numbers(diff),
        }

    def stats(self):
        return {
            "calls": self.calls,
            "search_ns": self.search_ns,
            "export_ns": self.export_ns,
            "diagnostic_past_replays": self.replays,
            "native_legality_filters": self.filtered,
            "input_mismatch_fields": dict(self.input_mismatches),
            "opening_input_diff": self.opening_diff,
            "engine_hash": engine.src_hash(),
            "search": "beliefdraw",
        }


def close_host():
    global HOST
    if HOST is not None:
        HOST.close()
        HOST = None


def init_worker():
    atexit.register(close_host)


def run_entry(args):
    global HOST
    row, worlds, run_root, config = args
    counts = Counter()
    for world in worlds:
        if HOST is None:
            HOST = Host(f"mcts-worker-{os.getpid()}", timeout=240)
        status = battle(HOST, row, world, Mcts(), run_root, config)
        counts[status] += 1
        if status == "error":
            close_host()
    return row["key"], counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (ROOT / "selected-entries.jsonl").read_text().splitlines()
    ]
    if args.pilot:
        rows = [
            row
            for role in ("DEFECT", "REGENT", "SILENT")
            for room in ("monster", "elite", "boss", "event")
            for row in [
                r for r in rows if r["character"] == role and r["room"] == room
            ][: args.pilot]
        ]
    for directory in (args.output, args.output / "metrics", args.output / "traces"):
        directory.mkdir(parents=True, exist_ok=True)
    config = {
        "schema": 1,
        "backend": "native",
        "actor": "MCTS",
        "search": "beliefdraw",
        "search_seed": 0,
        "sims": 1000,
        "boss_sims": 4000,
        "overrides": "c_puct=1.0,leaf_playouts=4",
        "engine_hash": engine.src_hash(),
        "host_sha256": hashlib.sha256(DLL.read_bytes()).hexdigest(),
        "loop_cut": False,
        "stall_turns": 0,
        "max_actions": 3000,
        "max_rounds": 300,
        "code_sha256": {
            name: hashlib.sha256((W / "ours" / name).read_bytes()).hexdigest()
            for name in (
                "combat_mcts.py",
                "combat_common.py",
                "combat_compare.py",
                "combat_host.py",
            )
        },
    }
    config["id"] = sha(config)
    path = args.output / "config.json"
    if path.exists():
        assert json.loads(path.read_text()) == config
    else:
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    started, totals = time.monotonic(), Counter()
    with ProcessPoolExecutor(
        args.workers, mp_context=get_context("fork"), initializer=init_worker
    ) as pool:
        futures = [
            pool.submit(run_entry, (row, range(args.worlds), args.output, config))
            for row in rows
        ]
        for index, future in enumerate(as_completed(futures), 1):
            key, counts = future.result()
            totals.update(counts)
            print(
                json.dumps(
                    {
                        "entries_done": index,
                        "entries_planned": len(rows),
                        "totals": totals,
                        "last": key,
                        "seconds": time.monotonic() - started,
                    }
                ),
                flush=True,
            )
    return int(bool(totals["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
