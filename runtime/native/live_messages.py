"""无法解析工具参数时，保留模型原始assistant与调用ID。"""

import json

from sim.strategic_tools import INVALID, ToolResult


def parsing_failure(harness, game, message, error):
    result = ToolResult(INVALID, [], 0, {"错误": error}, [])
    text = result.text()
    calls = (message or {}).get("tool_calls") or []
    if message is not None:
        assistant = {"role": "assistant", "content": message.get("content") or ""}
        if calls:
            assistant["tool_calls"] = calls
        harness.conversation.messages.append(assistant)
        harness.trace.append(
            {
                "role": "assistant",
                "text": json.dumps(assistant, ensure_ascii=False),
                "native_steps": [],
            }
        )
    if calls:
        for index, call in enumerate(calls):
            reply = text if index == 0 else "前项没有执行，后续调用未执行。"
            harness.conversation.tool_result(reply, call["id"])
            harness.trace.append({"role": "tool", "text": reply, "native_steps": []})
    else:
        # 没有tool_call_id时，用用户消息报告协议错误，避免伪造模型工具调用。
        harness.conversation.messages.append({"role": "user", "content": text})
        harness.trace.append({"role": "tool", "text": text, "native_steps": []})
    harness.conversation.observed(game.surface().snapshot)
    return result
