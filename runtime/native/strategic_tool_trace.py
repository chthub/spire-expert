"""实际工具执行与同房间对话记录，不向模型投影诊断存档。"""

from __future__ import annotations

import json
from functools import cache

from eval.strategic_tool_conversation import ToolRoomConversation
from eval.strategic_tool_harness import SYSTEM_PROMPT
from sim.strategic_tools import TOOLS, dispatch


@cache
def _teacher_tokenizer():
    from release_config import path
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

    root = path("TOKENIZER", "local/tokenizer")
    configuration = json.loads((root / "tokenizer_config.json").read_text())
    configuration.pop("tokenizer_class", None)
    from tokenizers import AddedToken

    configuration["added_tokens_decoder"] = {
        int(index): AddedToken(
            **{key: value for key, value in token.items() if key != "__type"}
        )
        for index, token in configuration.get("added_tokens_decoder", {}).items()
    }
    return PreTrainedTokenizerFast(
        tokenizer_file=str(root / "tokenizer.json"), **configuration
    )


class ToolTrace:
    def __init__(self, job):
        self.job = job
        tokenizer = _teacher_tokenizer()

        def token_count(messages):
            return len(
                tokenizer.apply_chat_template(
                    messages,
                    tools=[tool for tool in TOOLS],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                )
            )

        self.conversation = ToolRoomConversation(
            token_count, 131072, 4096, system_prompt=SYSTEM_PROMPT
        )
        self.rooms = []
        self.number = 0
        self.current = None

    def room(self, game):
        surface = game.surface()
        key = surface.room
        if key is None:
            return self.current
        if self.current is None or self.current["_key"] != key:
            row = game.row
            run = row["state"]["run"]
            location = surface.snapshot["当前房间"].split("|", 1)[0]
            prefix = location.split("(", 1)[0]
            if prefix == "?":
                actual = {
                    "Event": "事",
                    "Monster": "战",
                    "Treasure": "宝",
                    "Elite": "精",
                    "Merchant": "店",
                    "RestSite": "火",
                    "Boss": "首领",
                }.get(run["room"])
                prefix = (
                    "?" + actual if actual in {"事", "战", "宝"} else actual or "?事"
                )
                location = prefix + location[1:]
            self.current = {
                "_key": key,
                "room": location,
                "room_type": prefix,
                "floor": run["floor"] - 1,
                "act": row["map"]["act"] + 1,
                "turns": [],
                "validation": [],
            }
            self.rooms.append(self.current)
        return self.current

    def call(self, game, name, args, source_steps=()):
        room = self.room(game)
        assert room is not None
        surface = game.surface()
        messages, metrics = self.conversation.prepare(
            surface.room, {"公开局面": surface.snapshot}
        )
        room["turns"].append(
            {
                "role": "user",
                "text": messages[-1]["content"],
                "native_steps": list(source_steps),
                "page_type": game.row["decision"],
                "context_reset": metrics["context_reset"],
            }
        )
        self.number += 1
        call_id = f"strategic_{self.number}"
        from sim.strategic_card_refs import named_arguments
        from sim.strategic_presentation import minimal_arguments

        args = minimal_arguments(name, named_arguments(surface, name, args))
        arguments = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        self.conversation.tool_call(name, arguments, call_id)
        call = {"name": name, "arguments": args}
        room["turns"].append(
            {
                "role": "assistant",
                "text": json.dumps(call, ensure_ascii=False, separators=(",", ":")),
                "native_steps": list(source_steps),
            }
        )
        response = dispatch(game, name, args)
        self.conversation.observed(game.surface().snapshot)
        self.conversation.tool_result(response.text(), call_id)
        room["turns"].append(
            {
                "role": "tool",
                "text": response.text(),
                "native_steps": list(source_steps),
            }
        )
        return response

    def automatic(self, game, operation, source_steps=()):
        room = self.room(game)
        assert room is not None
        before = game.surface().snapshot
        result = operation()
        after = game.surface().snapshot
        from sim.strategic_presentation import changes, inline

        text = "自动：" + (inline(changes(before, after)) or "当前界面已结算")
        room["turns"].append(
            {"role": "auto", "text": text, "native_steps": list(source_steps)}
        )
        return result

    def validation(self, game, scene):
        if scene["type"] == "REWARDS":
            for room in self.rooms:
                for pending in room["validation"]:
                    if pending["status"] == "deferred_to_rewards":
                        pending.update(
                            status=scene["status"],
                            verified_with_rewards=[scene["start"], scene["end"]],
                        )
        if self.current is not None:
            self.current["validation"].append(
                {
                    key: scene[key]
                    for key in ("type", "start", "end", "status", "reason")
                    if key in scene
                }
            )

    def document(self, source_result, *, complete=False):
        rooms = [
            {
                **{key: value for key, value in room.items() if key != "_key"},
                "usable": bool(room["validation"])
                and all(item["status"] == "equal" for item in room["validation"]),
            }
            for room in self.rooms
        ]
        return {
            "meta": {
                "key": self.job["key"],
                "character": {
                    "DEFECT": "Defect",
                    "REGENT": "Regent",
                    "SILENT": "Silent",
                    "IRONCLAD": "Ironclad",
                    "NECROBINDER": "Necrobinder",
                }[self.job["character"]],
                "ascension": self.job["ascension"],
                "outcome": "unknown"
                if source_result["win"] is None
                else "win"
                if source_result["win"]
                else "loss",
                "final_floor": source_result["floor"],
                "actor": "AlphaDefect",
                "complete": complete,
            },
            "rooms": rooms,
        }
