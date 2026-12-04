"""确定性本回合支持审计；生产源码检查与原生单卡执行证据分开记录。"""

from __future__ import annotations

import hashlib
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import sts2_rs as _engine

ENGINE: Any = _engine
ROOT = Path(__file__).resolve().parents[3]
VERSION = "v0.111.0"
Record = dict[str, Any]
CHARACTERS = ("Ironclad", "Silent", "Defect", "Necrobinder", "Regent")
SHARED_CARD_OWNERS = frozenset(
    {"colorless", "event", "curse", "status", "token", "quest"}
)
# pool_order_generated.rs::CHARACTER_VISUAL_POOL_V0111 的非无色视觉池。
VISUAL_OWNER_SOURCE = "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards/pool_order_generated.rs"
VISUAL_OWNER_V0111 = {
    "CALTROPS": "silent",
    "CLASH": "ironclad",
    "DISTRACTION": "silent",
    "DUAL_WIELD": "ironclad",
    "ENTRENCH": "ironclad",
    "HELLO_WORLD": "defect",
    "OUTMANEUVER": "silent",
    "REBOUND": "defect",
    "RIP_AND_TEAR": "defect",
    "STACK": "defect",
}


def card_owner(card_id: str) -> str:
    card_id = canonical(card_id)
    return VISUAL_OWNER_V0111.get(
        card_id, str(database()[card_id]["character"]).lower()
    )


def allowed_for_character(card_id: str, character: str) -> bool:
    owner = card_owner(card_id)
    return owner == character.lower() or owner in SHARED_CARD_OWNERS


@cache
def database(kind: str = "cards") -> dict[str, Record]:
    return {
        r["id"]: r
        for r in json.loads((ROOT / "gamedb" / VERSION / f"{kind}.json").read_text())
    }


def canonical(card_id: str) -> str:
    if card_id in database():
        return card_id
    for suffix in ("_CARD", "_STATUS"):
        if card_id.endswith(suffix) and card_id.removesuffix(suffix) in database():
            return card_id.removesuffix(suffix)
    return card_id


@cache
def source_info(card_id: str) -> Record:
    card_id = canonical(card_id)
    paths = list(
        (ROOT / "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards").rglob(
            card_id.lower() + ".rs"
        )
    )
    if not paths:
        paths = list(
            (
                ROOT / "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/cards"
            ).rglob(card_id.lower() + "_card.rs")
        )
    if not paths:
        return {
            "path": None,
            "reason": "missing_production_source",
            "random": False,
            "draw": False,
        }
    path = paths[0]
    text = path.read_text().split("#[cfg(test)]", 1)[0]
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.DOTALL)
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "random": bool(
            re.search(r"random|\brng\b|shuffle|sample_|weighted", text, re.IGNORECASE)
        ),
        "draw": bool(
            re.search(
                r"draw_cards|draw_card|draw_via_state|draw_player|draw_into|scry",
                text,
                re.IGNORECASE,
            )
        ),
        "hidden_order_read": bool(
            re.search(
                r"peek|top_of_draw|draw\s*\.\s*(first|last)|scry", text, re.IGNORECASE
            )
        ),
        "reason": None,
        "production": text,
    }


# 所有数据库已绑定遗物均保留；每一条合法动作在belief视图检查全RNG流，
# 未知抽牌/随机/跨回合触发均使整个搜索不完备，绝不删除遗物或过滤分支。
SAFE_RELIC_IDS = frozenset(database("relics"))


@cache
def relic_source_info(relic_id: str) -> Record:
    relative = f"third_party/spire-mentor/sts2-rs/crates/sts2-core/src/relic_effects/{relic_id.lower()}.rs"
    if not (ROOT / relative).exists():
        owner = {"CHEMICAL_X": "shop_event.rs", "REGALITE": "uncommon.rs"}[relic_id]
        relative = (
            "third_party/spire-mentor/sts2-rs/crates/sts2-content/src/relics/" + owner
        )
    raw = (ROOT / relative).read_text().split("#[cfg(test)]", 1)[0]
    production = re.sub(r"/\*.*?\*/|//[^\n]*", "", raw, flags=re.DOTALL)
    return {"path": relative, "sha256": hashlib.sha256(production.encode()).hexdigest()}


def card_policy(card_id: str) -> Record:
    info = source_info(card_id)
    if info["reason"]:
        return {"supported": False, "reason": info["reason"]}
    if info["random"]:
        return {"supported": False, "reason": "random_production_branch"}
    return {
        "supported": True,
        "reason": None,
        "requires_known_draw": info["draw"] or info["hidden_order_read"],
    }


def allowed_card_ids(character: str | None = None) -> list[str]:
    """按角色的源码候选与已验证不可打占位；各合法动作仍须运行时检查。"""
    path = ROOT / "data/knowledge/v0/preview_combo/turns_support.json"
    inert = set()
    if path.exists():
        report = json.loads(path.read_text())
        if report.get("build_info") == ENGINE.build_info():
            inert = {
                k
                for k, v in report.get("availability", {}).get("roles", {}).items()
                if v == "inert"
            }
    return [
        k
        for k in database()
        if (card_policy(k)["supported"] or k in inert)
        and (character is None or allowed_for_character(k, character))
    ]


def verified_card_ids(character: str | None = None) -> list[str]:
    """读取1190请求的原生出牌／选择或不可打占位审计，不把源码候选当可用数。"""
    path = ROOT / "data/knowledge/v0/preview_combo/turns_support.json"
    report = json.loads(path.read_text())
    if report["build_info"] != ENGINE.build_info():
        raise ValueError("支持审计与当前引擎构建不符")
    return [
        k
        for k in report["supported_card_ids"]
        if character is None or allowed_for_character(k, character)
    ]


def engine_card_id(card_id: str) -> str:
    return {"ECHO_FORM": "ECHO_FORM_CARD", "SLOTH": "SLOTH_STATUS"}.get(
        card_id, card_id
    )


def native_state(
    card_ids: list[str], character: str, seed: int, relics: list[str] | None = None
) -> tuple[Any, Record]:
    config = {
        "seed": seed,
        "character": character,
        "deck": [
            engine_card_id(k.split("+", 1)[0]) + ("+1" if k.endswith("+1") else "")
            for k in card_ids
        ],
        "hp": 5000,
        "max_hp": 5000,
        "relics": relics or [],
        "potions": [],
        "encounter": "NIBBITS_WEAK",
        "monsters": ["NIBBIT"],
        "ascension": 0,
        "game_version": VERSION,
    }
    return ENGINE.build_scenario_state(**config), config


def preserved_card(card: Record) -> Record:
    """只规范化实例编号、动态预览和flags已有的虚无冗余镜像。"""
    result = {
        k: v for k, v in card.items() if k not in {"stable_idx", "calculated_value"}
    }
    combat = dict(result.get("combat_vars", {}))
    if (
        "ethereal" in result.get("flags", [])
        and combat.get("ethereal_this_combat") == 1
    ):
        combat.pop("ethereal_this_combat")
        if combat:
            result["combat_vars"] = combat
        else:
            result.pop("combat_vars", None)
    return result


def reorder_native(
    state: Any,
    hand: list[str],
    draw: list[str] | None = None,
    *,
    energy: int = 3,
    enemy_hp: int = 5000,
    enemy_block: int = 0,
    powers: dict[str, int] | None = None,
    stars: int | None = None,
) -> Any:
    """重排原生完整牌实例；没有构造、默认补写或覆盖任何牌面字段。"""
    wire = ENGINE.state_to_dict(state)
    cards = [c for rows in wire["deck"].values() for c in rows]
    before = sorted(json.dumps(preserved_card(c), sort_keys=True) for c in cards)

    def take(token: str) -> Record:
        matches = [
            i
            for i, c in enumerate(cards)
            if canonical(c["id"]) == canonical(token.split("+", 1)[0])
        ]
        index = next(
            (i for i in matches if cards[i]["upgraded"] == token.endswith("+1")),
            matches[0] if matches else -1,
        )
        if index < 0:
            raise ValueError("构造器没有产生请求的完整牌实例")
        return cards.pop(index)

    arranged_hand = [take(k) for k in hand]
    arranged_draw = [take(k) for k in (draw or [])]
    wire["deck"] = {
        "hand": arranged_hand,
        "draw_pile": arranged_draw,
        "discard_pile": cards,
        "exhaust_pile": [],
        "pinned_top": list(range(len(arranged_draw))),
    }
    wire["player"]["energy"] = energy
    if stars is not None:
        wire["player"]["stars"] = stars
    if powers:
        wire["player"]["powers"] = [
            p for p in wire["player"]["powers"] if p["name"] not in powers
        ] + [{"name": k, "amount": v, "counter": 0} for k, v in powers.items()]
    wire["encounter"][0]["hp"] = wire["encounter"][0]["max_hp"] = enemy_hp
    wire["encounter"][0]["block"] = enemy_block
    result = ENGINE.state_from_dict(wire)
    rebuilt = ENGINE.state_to_dict(result)
    after = sorted(
        json.dumps(preserved_card(c), sort_keys=True)
        for rows in rebuilt["deck"].values()
        if isinstance(rows, list)
        for c in rows
        if isinstance(c, dict)
    )
    if before != after:
        raise ValueError("重排后原生牌字段改变")
    if len(rebuilt["deck"]["hand"]) > 10 or result.game_version != VERSION:
        raise ValueError("版本或手牌上限不符")
    return result


def _audit_inert(native: Any, token: str, strike: str, defend: str) -> Record:
    """真实不可打实例保持在手中，穷举其它四张基础牌全部合法路径。"""
    hand = [token, strike, defend, strike, defend]
    state = reorder_native(native, hand, energy=20, stars=20).belief_view(0)
    initial = ENGINE.state_to_dict(state)
    target = initial["deck"]["hand"][0]
    if "unplayable" not in target.get("flags", []):
        raise ValueError("inert_missing_unplayable_flag")
    queue = [(state, [])]
    nodes = 0
    stop_actions = []
    example: Record = {}
    while queue:
        current, actions = queue.pop()
        wire = ENGINE.state_to_dict(current)
        nodes += 1
        if nodes > 512:
            raise ValueError("inert_probe_budget")
        if not any(
            c["stable_idx"] == target["stable_idx"] for c in wire["deck"]["hand"]
        ):
            raise ValueError("inert_not_retained_in_hand")
        if len(wire["deck"]["hand"]) > 10 or wire["turn"] != initial["turn"]:
            raise ValueError("inert_probe_boundary")
        stop_actions.append(actions)
        if len(actions) >= len(example.get("actions", [])):
            example = {
                "actions": actions,
                "player": wire["player"],
                "enemies": wire["encounter"],
                "deck": wire["deck"],
                "target_in_hand": True,
            }
        for action in current.legal_actions():
            if action["action"] == "end_turn":
                continue
            if action["action"] != "play":
                raise ValueError("inert_uncovered_action")
            if (
                wire["deck"]["hand"][action["card_index"]]["stable_idx"]
                == target["stable_idx"]
            ):
                raise ValueError("inert_became_playable")
            child = current.clone()
            verdict = child.apply_step(action)
            if (
                verdict != "advanced"
                or child.rng_fingerprint() != current.rng_fingerprint()
            ):
                raise ValueError("inert_unverified_transition")
            queue.append((child, [*actions, action]))
    return {
        "supported": True,
        "reason": None,
        "role": "inert",
        "native_card": target,
        "nodes": nodes,
        "probe_layout": {
            "hand": hand,
            "draw": [],
            "energy": 20,
            "stars": 20,
            "known_draw": True,
        },
        "execution": [example],
        "inert_evidence": {
            "complete": True,
            "initial_card": target,
            "initial_legal_actions": state.legal_actions(),
            "all_stop_actions": stop_actions,
            "stopping_positions": len(stop_actions),
            "target_retained_every_node": True,
            "rng_unchanged": True,
            "max_other_plays": max(map(len, stop_actions)),
            "unplayability_source": "third_party/spire-mentor/sts2-rs/crates/sts2-core/src/lib.rs",
        },
        "scope": "原生不能打实例真实占位，全部其它合法出牌顺序穷举通过，不推进回合结束",
    }


def _unavailable_category(reason: str) -> str:
    if (
        "unknown card" in reason
        or reason == "StopIteration"
        or "没有产生请求" in reason
    ):
        return "原生身份构造失败"
    if "重排" in reason or "字段改变" in reason:
        return "原生实例往返字段一致性检查未通过"
    if reason == "random_production_branch":
        return "生产代码含尚未纳入的随机分支"
    if "random" in reason or "shuffle" in reason:
        return "原生执行触发随机分支或洗牌"
    if reason == "missing_production_source":
        return "缺少可审计生产源码且尚未验证不可打占位"
    if reason == "not_playable_in_probe":
        return "确定夹具未满足出牌条件且不具不能打标记"
    if "budget" in reason or "choice" in reason or "inert_" in reason:
        return "选择或占位审计未完备"
    if reason == "upgrade_not_applicable":
        return "原生请求不可升级"
    return "原生执行或状态检查未通过"


def _availability(rows: list[Record]) -> Record:
    roles: dict[str, str] = {}
    unavailable: dict[str, str] = {}
    for card_id in database():
        variants = [r for r in rows if r["card_id"] == card_id]
        passed = [r for r in variants if r["supported"]]
        if passed:
            roles[card_id] = (
                "playable"
                if any(r.get("role") == "playable" for r in passed)
                else "inert"
            )
        else:
            reasons = [
                r.get("reason", "")
                for r in variants
                if r.get("reason") != "upgrade_not_applicable"
            ]
            unavailable[card_id] = (
                "需要另一名玩家，当前单人夹具不覆盖"
                if reasons
                and reasons[0] == "not_playable_in_probe"
                and database()[card_id]["target"] == "AnyAlly"
                else _unavailable_category(
                    reasons[0] if reasons else "upgrade_not_applicable"
                )
            )
    return {
        "usable_card_ids": sorted(roles),
        "unavailable_reasons": unavailable,
        "roles": roles,
    }


def audit_support() -> Record:
    """595身份×基础/升级请求；原生出牌含选择，或完整枚举不可打占位。"""
    rows: list[Record] = []
    for card_id in database():
        for upgraded in (False, True):
            evidence: Record = {
                "card_id": card_id,
                "upgraded_request": upgraded,
                "game_version": VERSION,
                "source": {
                    k: v for k, v in source_info(card_id).items() if k != "production"
                },
                "supported": False,
            }
            try:
                character = (
                    card_owner(card_id).title()
                    if card_owner(card_id).title() in CHARACTERS
                    else "Ironclad"
                )
                token = card_id + ("+1" if upgraded else "")
                strike, defend = (
                    "STRIKE_" + character.upper(),
                    "DEFEND_" + character.upper(),
                )
                native, config = native_state(
                    [token, strike, defend, strike, defend, strike],
                    character,
                    810000,
                    ["BOUND_PHYLACTERY"] if card_id == "HIGH_FIVE" else None,
                )
                probe_hand = (
                    [token, strike, strike]
                    if card_id == "CLASH"
                    else [token, strike, defend]
                )
                probe_draw = (
                    []
                    if card_id == "GRAND_FINALE"
                    else [defend, defend]
                    if card_id == "CLASH"
                    else [strike, defend]
                )
                # 闪电风暴以本层3能量验证，避免审计的20能量主动溢出球栏而触发随机激发。
                probe_energy = 3 if card_id == "TEMPEST" else 20
                state = reorder_native(
                    native,
                    probe_hand,
                    probe_draw,
                    energy=probe_energy,
                    stars=20,
                ).belief_view(0)
                evidence["fixture"] = config
                evidence["probe_layout"] = {
                    "hand": probe_hand,
                    "draw": probe_draw,
                    "energy": probe_energy,
                    "stars": 20,
                    "known_draw": True,
                }
                evidence["native_card"] = next(
                    c
                    for c in ENGINE.state_to_dict(state)["deck"]["hand"]
                    if canonical(c["id"]) == card_id
                )
                policy = card_policy(card_id)
                hand = ENGINE.state_to_dict(state)["deck"]["hand"]
                index = next(
                    i for i, c in enumerate(hand) if canonical(c["id"]) == card_id
                )
                actions = [
                    a
                    for a in state.legal_actions()
                    if a["action"] == "play" and a["card_index"] == index
                ]
                if upgraded and not evidence["native_card"]["upgraded"]:
                    evidence["reason"] = "upgrade_not_applicable"
                elif not actions and "unplayable" in evidence["native_card"].get(
                    "flags", []
                ):
                    evidence.update(_audit_inert(native, token, strike, defend))
                elif not policy["supported"]:
                    evidence["reason"] = policy["reason"]
                else:
                    if not actions:
                        evidence["reason"] = "not_playable_in_probe"
                    else:
                        queue = [(state.clone(), [a]) for a in actions]
                        leaves = []
                        nodes = 0
                        while queue and nodes < 512:
                            current, pending = queue.pop()
                            action = pending[-1]
                            before_rng = current.rng_fingerprint()
                            verdict = current.apply_step(action)
                            nodes += 1
                            if verdict not in {
                                "advanced",
                                "pending_choice",
                                "combat_won",
                            }:
                                raise ValueError("illegal_probe_action")
                            if current.rng_fingerprint() != before_rng:
                                raise ValueError("runtime_randomness")
                            wire = ENGINE.state_to_dict(current)
                            if len(wire["deck"]["hand"]) > 10:
                                raise ValueError("hand_limit")
                            if current.pending_choice():
                                choices = current.legal_actions()
                                if not choices:
                                    raise ValueError("unresolved_choice")
                                queue.extend(
                                    (current.clone(), [*pending, a])
                                    for a in choices
                                    if a["action"] == "choose"
                                )
                            else:
                                leaves.append(
                                    {
                                        "actions": pending,
                                        "player": wire["player"],
                                        "enemies": wire["encounter"],
                                        "deck": wire["deck"],
                                    }
                                )
                        if queue:
                            raise ValueError("probe_choice_budget")
                        if not leaves:
                            raise ValueError("no_resolved_probe")
                        evidence.update(
                            supported=True,
                            reason=None,
                            role="playable",
                            nodes=nodes,
                            execution=leaves,
                            requires_known_draw=policy["requires_known_draw"],
                            scope="原生单卡实际出牌及全部随附选择；组合由求解器逐边核验",
                        )
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                evidence["reason"] = str(exc) or type(exc).__name__
            rows.append(evidence)
    availability = _availability(rows)
    accepted = availability["usable_card_ids"]
    return {
        "game_version": VERSION,
        "preview_only": True,
        "build_info": ENGINE.build_info(),
        "identities": len(database()),
        "variant_requests": len(rows),
        "supported_identities": len(accepted),
        "supported_card_ids": accepted,
        "availability": availability,
        "visual_owner_overrides": {
            "source": VISUAL_OWNER_SOURCE,
            "owners": VISUAL_OWNER_V0111,
        },
        "variants": rows,
    }
