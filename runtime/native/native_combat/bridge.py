"""宿主执行原子动作，训练Combat类负责绑定、停点、回合边界与结果文本。"""

from __future__ import annotations
# ruff: noqa: I001 — 引擎与只读渲染路径必须先由import_state建立。

from import_state import Combat, engine, manager, payload, row
from delta_events import events
from harness.combat import bridge as normalize
from identity import preserve_hand
from native_wire import choice_indices, opening_choice, opening_options
from sts2_hint.adapter import registry_card_id
from turn_choices import install as install_power_choice


class ImportFailure(RuntimeError):
    pass


class NativeManager:
    def __init__(self, raw, context, execute):
        self.raw = raw
        self.context = context
        self.execute = execute
        self.last_events = []
        self.terminal = False
        state = engine.state_from_dict(payload(raw, context))
        if (choice := raw.get("native_choice")) and not install_power_choice(
            state, raw
        ):
            opening = opening_choice({**choice, "combat": raw})
            if opening is None:
                raise ImportFailure(
                    "unsupported_opening_choice:" + str(choice.get("source_model"))
                )
            options, kind = opening_options(opening, raw, choice["cards"])
            state.open_injected_choice(
                kind,
                options,
                choice["min_select"],
                min(len(options), choice["max_select"]),
                can_skip=bool(choice["cancelable"]),
            )
            if not state.arm_turn_start_resume(opening[0]):
                raise ImportFailure("unsupported_opening_resume:" + opening[0])
        self.inner = manager(state.belief_view(0), context)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def available_actions(self):
        actions = self.inner.available_actions()
        selected = set((self.raw.get("native_choice") or {}).get("selected", []))
        return [
            a
            for a in actions
            if (key := normalize(a)[0])[0] != "choose"
            or not selected.intersection(key[1])
        ]

    def take_action(self, action):
        key, normalized = normalize(action)
        old = engine.state_to_dict(self.inner.combat_state())
        # 真随机只用于已执行动作之后的暂停续接诊断，不交给渲染或推演。
        diagnostic = engine.state_from_dict(
            payload(self.raw, self.context, honest=False)
        )
        response = self.execute(normalized)
        raw = response["board"]
        self.terminal = response.get("terminal", False)
        fresh_payload = payload(raw, self.context)
        preserve_hand(old, fresh_payload, key)
        fresh = engine.state_from_dict(fresh_payload)
        if (choice := raw.get("native_choice")) and not install_power_choice(
            fresh, raw
        ):
            if key[0] == "choose":
                diagnostic = self.inner.combat_state().belief_view(0)
            replay_action = (
                {**normalized, "action": "potion"}
                if normalized["action"] == "drink_potion"
                else normalized
            )
            result = diagnostic.apply_step(replay_action)
            if result in {"illegal_play", "invalid_target", "invalid_action"}:
                raise ImportFailure("continuation_replay_rejected:" + str(result))
            pending = diagnostic.pending_choice()
            if pending is None:
                raise ImportFailure("continuation_missing")
            from parity import differences

            mismatch = differences(
                engine.state_to_dict(diagnostic), engine.state_to_dict(fresh)
            )
            if mismatch:
                raise ImportFailure("continuation_mismatch:" + str(mismatch))
            if engine.choice_kind_is_generative(pending["kind"]):
                options = [
                    {
                        "id": registry_card_id(c["id"], "$.native_choice"),
                        "upgraded": bool(c.get("upgraded")),
                    }
                    for c in choice["cards"]
                ]
            else:
                positions = choice_indices(
                    choice["cards"], pending["cards"], range(len(choice["cards"]))
                )
                options = [pending["cards"][i] for i in positions]
            diagnostic.open_injected_choice(
                pending["kind"],
                options,
                choice["min_select"],
                min(len(options), choice["max_select"]),
                can_skip=bool(choice["cancelable"]),
                replace_parked=True,
            )
            fresh = diagnostic
        self.raw = raw
        self.inner = manager(fresh.belief_view(0), self.context)
        new = engine.state_to_dict(self.inner.combat_state())
        self.last_events = events(old, new, key)
        return "advanced"


class NativeCombat(Combat):
    def __init__(self, raw, context, execute):
        super().__init__(NativeManager(raw, context, execute), row(context))

    def refresh(self):
        super().refresh()
        self.terminal = self.terminal or self.rm.terminal

    def events(self):
        result = self.rm.last_events
        self.rm.last_events = []
        return result
