"""Read-only comparison helpers copied from combat_mirror.py and native_parity.py. No policy code."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _powers(raw: Iterable[dict[str, Any]] | None) -> list[tuple[str, int]]:
    """Powers as a sorted ``(name, amount)`` list.

    Sorted because the arena's power order is an implementation detail: two
    states with the same powers applied in a different order are the same
    board, and flagging that as a DESYNC would bury the real ones.
    """
    return sorted((str(p.get("name")), int(p.get("amount", 0))) for p in raw or [])


def _osty(raw: dict[str, Any] | None) -> tuple[Any, ...] | None:
    """The Necrobinder pet's identity, or ``None`` when there is no pet.

    ``max_hp`` is included deliberately: the Osty GROWS across a combat, and a
    mirror holding a freshly re-summoned 1-HP pet against a grown one is the
    exact failure this key exists to catch.
    """
    if not raw:
        return None
    return (raw.get("alive"), raw.get("hp"), raw.get("max_hp"), raw.get("block"))


def _card_key(c: dict[str, Any]) -> tuple[Any, ...]:
    """A card's identity for diff purposes.

    Includes ``cost_override`` and the ``enchantment`` (name *and* stack — a
    Nimble 2 and a Nimble 4 Defend block differently) — a Snecko'd hand and a
    clean one are genuinely different boards — but not the per-instance
    ``combat_vars`` blob, which is opaque on both sides.
    """
    return (
        c.get("id"),
        bool(c.get("upgraded")),
        c.get("cost_override"),
        c.get("enchantment"),
        c.get("enchantment_amount"),
        tuple(sorted(c.get("flags") or [])),
    )


def _intent_key(it: dict[str, Any]) -> tuple[Any, ...]:
    """An enemy intent's identity — everything the wire actually carries.

    ``kind`` (not ``type``) is what ``state_to_dict`` emits; both sides of a
    diff pass through that emitter, so reading the adapter's spelling would
    silently compare ``None`` to ``None`` and mask every intent divergence —
    one of the highest-signal fields there is.

    ``amount``/``times`` are compared for **Attack only**. A telegraph is an
    icon plus, for attacks, the damage: the engine's ``Intent::Buff`` carries
    a ``PowerKind`` and stack count that no wire dialect transmits, so
    ``parse_intent`` rebuilds every Buff as ``{Strength, 0}``. Diffing those
    would flag every reconstruction ever made while telling us nothing —
    the real buff comes from the AI's move when it performs, not from the
    telegraph.

    The damage compared is the **baked** one — what the icon actually paints.
    A real wire reports C# ``AttackIntent.GetSingleDamage``, which has already
    run the dealer's Strength/Weak/Shrink and the player's Vulnerable through
    ``ModifyDamage``; the engine's ``Intent::Attack`` stores the raw base from
    the move table, because that is what ``unbake_wire_intent`` reconstructs on
    the way back in. Comparing those two directly diffs raw against baked and
    flags every modified board as a divergence — measured on the v17 corpus,
    161 of 213 unequal attack telegraphs were exactly that, with Strength the
    dominant driver. ``state_to_dict`` therefore emits ``effective_amount``
    alongside ``amount``; prefer it when present so both sides are compared in
    the same units. The world wire has no such key and falls back to
    ``amount``, which is already baked.

    ``times`` is normalised to 1 when absent. The two producers disagree on
    whether a single-hit attack carries the key at all: ``state_to_dict``
    (``sts2-rs/crates/sts2-py/src/state_dict.rs``) emits ``times`` ONLY for
    ``Intent::MultiAttack``, while the bridge always emits ``times: 1``. Left
    raw, that compares ``None`` against ``1`` and flags EVERY single-hit attack
    telegraph as a divergence when a stored wire pair is re-diffed. A missing
    ``times`` means one hit on both sides — C# ``AttackIntent.Repeats``
    defaults to 0 and ``SingleAttackIntent`` paints one icon — so fold the two
    spellings together.
    """
    kind = it.get("kind")
    if kind == "Attack":
        baked = it.get("effective_amount")
        times = it.get("times")
        return (
            kind,
            it.get("amount") if baked is None else baked,
            1 if times is None else times,
        )
    return (kind,)


def enemy_slot_key(
    enemy: dict[str, Any], index: int, encounter: list[dict[str, Any]]
) -> str:
    """An enemy's identity across the two worlds: ``"<kind>#<nth of kind>"``.

    NOT the slot index. The two worlds disagree about slots by construction:
    the game removes an ordinary corpse from its enemy list the moment it
    dies (keeping only revivers, which it ships separately and the adapter
    APPENDS), while the engine keeps every creature in its original spawn
    position so its revive machinery can find it. So one kill shifts every
    later slot, and a slot-wise diff then reports six fields wrong on an
    otherwise perfectly synchronized board — 515 of the 2992 divergences on
    the 60-run realdll_v5 sweep were exactly that.

    Same-kind enemies are numbered in list order, and the LIVING and the DEAD
    are numbered separately. Counting corpses too would defeat the whole
    point: the engine's surviving Nibbit sits behind its own corpse and would
    be numbered ``Nibbit#1`` while the game — which reaped that corpse —
    numbers the same creature ``Nibbit#0``. The keys would then miss each
    other, the corpse would be diffed against the survivor, and the reaping
    rule in :func:`diff_observables` could never fire, because the key it
    computes for the mirror-only enemy names the LIVE one.

    **What this key is not.** Numbering within each namespace is stable under
    reaping only while BOTH worlds reap the same creature. On a mispredicted
    kill — the class that dominates the residual — one side reaps and the other
    does not, and every later same-kind enemy shifts by one: a mirror holding
    ``[NibbitA alive, NibbitB alive]`` against a world holding ``[NibbitB
    alive]`` numbers B as ``Nibbit#1`` while the world calls it ``Nibbit#0``, so
    the keys cross and B is diffed against A. Nothing local can fix that — two
    same-kind enemies are indistinguishable on the wire, so the numbering IS the
    identity and a shift destroys it. What the roster comparison in
    :func:`diff_observables` reports on such a board is correct and is the real
    finding; the per-field differences reported alongside it are noise.
    :func:`_enemy_alignment` refuses to carry hidden state across a shift for
    exactly this reason — see :func:`_unalignable_kinds`.
    """
    kind = str(enemy.get("kind"))
    dead = bool(enemy.get("is_dead"))
    nth = sum(
        1
        for e in encounter[:index]
        if str(e.get("kind")) == kind and bool(e.get("is_dead")) == dead
    )
    return f"{kind}#dead{nth}" if dead else f"{kind}#{nth}"


def observables(wire: dict[str, Any]) -> dict[str, Any]:
    """The deterministic half of a wire dict, flattened to ``{path: value}``.

    Deterministic means: given the same board and the same committed action,
    both engines must produce the same value. Anything the engines are allowed
    to roll independently (the RNG cursors themselves, ``combat_id``, the
    unresolved seed) is deliberately absent.
    """
    player = wire.get("player") or {}
    deck = wire.get("deck") or {}
    out: dict[str, Any] = {
        "$.phase": wire.get("phase"),
        "$.round": wire.get("round"),
        "$.side": wire.get("side"),
        "$.player.hp": player.get("hp"),
        "$.player.block": player.get("block"),
        "$.player.energy": player.get("energy"),
        "$.player.powers": _powers(player.get("powers")),
        "$.player.potions": list(player.get("potions") or []),
        "$.player.orbs": [
            (o.get("type"), o.get("passive"), o.get("evoke"))
            for o in player.get("orbs") or []
        ],
        # The Necrobinder's pet. It is a creature that absorbs damage aimed at
        # the player (`DieForYouPower`), so a mirror whose Osty disagrees with
        # the game plans against a different amount of soak — as deterministic
        # an observable as player block, and it was not being compared at all.
        # That blindness is why the reconstruction dropping the pet entirely
        # could only ever surface indirectly, as `$.player.hp`.
        "$.player.osty": _osty(player.get("osty")),
    }
    # `play_pile` is here because the wire round-trips it and a mid-combat
    # `card_select` is opened BY a card that is sitting in it. Leave it out
    # and a mirror holding a card in flight against a world reporting none
    # diffs clean — the divergence would be structurally unreportable.
    for pile in ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play_pile"):
        out[f"$.deck.{pile}"] = [_card_key(c) for c in deck.get(pile) or []]

    # Enemies are keyed by IDENTITY, not by slot — see `enemy_slot_key`.
    # The roster list is POSITIONAL, not sorted: C# keeps `_enemies` in
    # encounter-slot order and every random-target effect indexes it
    # (`HittableEnemies`), so order IS an observable. Sorting here made a
    # re-ordered board structurally invisible — 18 v28wr enemy-hp events sat
    # on silently re-ordered rosters where Juggernaut's random target hit
    # the wrong creature (a clean ±8 damage swap between two enemies).
    #
    # What is NOT an observable is where a CORPSE sits in that list. C# keeps
    # dead-but-reviving creatures in their `Enemies` slots, but the headless
    # producer serializes alive and dead into separate lists (`enemies` +
    # `dead_enemies`, RunSimulator.cs:3710) that the adapter re-concatenates
    # dead-last, while the engine wire and the live bridge ship corpses
    # inline at their spawn slots. Comparing those interleavings verbatim
    # flagged every post-death Decimillipede/Parafright board as a roster
    # divergence (44/158 of the d1 corpus). Partition each side alive-first
    # (stable, so the targetable order stays load-bearing) with corpses
    # appended, and the dialects agree again; `enemy_slot_key` numbers the
    # living and the dead in separate namespaces, so the keys themselves are
    # unchanged by the re-ordering.
    encounter = wire.get("encounter") or []
    canon = sorted(
        range(len(encounter)), key=lambda i: bool(encounter[i].get("is_dead"))
    )
    out["$.encounter.roster"] = [
        enemy_slot_key(encounter[i], i, encounter) for i in canon
    ]
    for i, e in enumerate(encounter):
        key = enemy_slot_key(e, i, encounter)
        out[f"$.encounter[{key}].hp"] = e.get("hp")
        out[f"$.encounter[{key}].block"] = e.get("block")
        out[f"$.encounter[{key}].is_dead"] = e.get("is_dead")
        out[f"$.encounter[{key}].powers"] = _powers(e.get("powers"))
        out[f"$.encounter[{key}].intents"] = [
            _intent_key(it) for it in e.get("intents") or []
        ]
    return out


def live_and_retained(board):
    # Rust 暂留已永久移除的对象供历史引用；原生 Enemies 不含它们。
    return [
        e
        for e in board["encounter"]
        if not e.get("removed_after_death") and not e.get("is_escaped")
    ]


def comparable_card(card, pile):
    # 不变更供求解器载入的关键词。在比较端只使用两边都导出的标志。
    ignored = (
        {"retain"} if pile == "hand" else {"retain", "sly", "sly_turn", "retain_turn"}
    )
    enchantment = card.get("enchantment")
    if enchantment:
        enchantment = (
            enchantment.removesuffix(".title")
            .replace("_", "")
            .replace(" ", "")
            .casefold()
        )
    projected: dict[str, Any] = dict(
        card,
        enchantment=enchantment,
        flags=[f for f in card.get("flags", ()) if f not in ignored],
    )
    if card.get("base_cost") == -1:
        # 原生显示上次支付的 X；本次支付取当前资源，不取上次的值。
        projected["cost_override"] = -1
    return projected


def compare_board(sim, game):

    def view(board):
        p = board["player"]
        deck = {}
        for pile, cards in board["deck"].items():
            if pile not in {
                "hand",
                "draw_pile",
                "discard_pile",
                "exhaust_pile",
                "play_pile",
            }:
                continue
            deck[pile] = [comparable_card(card, pile) for card in cards]
        return {
            **board,
            "deck": deck,
            "encounter": live_and_retained(board),
            "player": {
                **p,
                "potions": [x for x in p["potions"] if x is not None],
                "orbs": [dict(o, type=o["type"].upper()) for o in p.get("orbs", ())],
            },
        }

    left, right = observables(view(sim)), observables(view(game))
    return {
        k: [left.get(k), right.get(k)]
        for k in sorted(left.keys() | right.keys())
        if left.get(k) != right.get(k)
    }
