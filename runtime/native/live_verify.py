"""最终验收：60局、工具协议、请求预算、token记账和实际执行者。"""

import json
from collections import Counter
from pathlib import Path

W = Path(__file__).resolve().parents[1]


def main():
    jobs = json.loads((W / "out/jobs.json").read_text())
    keys = {j["key"] for j in jobs}
    checks = Counter()
    fail = []
    for policy in ["replay", "random", "llm"]:
        root = W / "out" / policy
        results = {
            p.parent.name: json.loads(p.read_text()) for p in root.glob("*/result.json")
        }
        assert set(results) == keys, (
            policy,
            "缺少或增加开局",
            keys - set(results),
            set(results) - keys,
        )
        for key, result in results.items():
            assert result["complete"] and not result["stuck"], (policy, key, "终局")
            assert not (root / key / "failure.json").exists(), (
                policy,
                key,
                "留有未处理失败",
            )
            assert result["combat_steps"] > 0, (policy, key, "战斗动作未执行")
            assert result["host_mode"] == "native_combat_observation_tool_world"
            terminal = json.loads((root / key / "terminal-state.json").read_text())
            assert terminal["over"] and bool(terminal["won"]) == result["win"], (
                policy,
                key,
                "本体终局与观察不一致",
            )
            checks[policy + "_complete"] += 1
            if policy == "replay":
                assert result["replay_equal"], (key, "回放结局不一致")
                assert (
                    result["replay_calls_consumed"] == result["replay_calls_expected"]
                ), (key, "未消费全部老师调用")
                expected = json.loads(
                    (W / "out/baseline" / key / "terminal-public.json").read_text()
                )
                actual = json.loads((root / key / "terminal-public.json").read_text())
                expected.pop("hp_events_since_previous_page", None)
                actual.pop("hp_events_since_previous_page", None)
                assert actual == expected, (key, "终局公开状态不一致")
                checks["replay_public_equal"] += 1
                checks["replay_equal"] += 1
            counts = Counter()
            responses = {}
            requests = {}
            tokens = Counter()
            for line in (root / key / "requests.jsonl").open():
                row = json.loads(line)
                if row["kind"] == "request":
                    assert row["id"] not in requests
                    requests[row["id"]] = row
                    counts[json.dumps(row["room"])] += 1
                    assert row["messages"][0] == {"role": "system", "content": ""}, (
                        key,
                        "system不为空",
                    )
                    assert [t["function"]["name"] for t in row["tools"]] == [
                        "前往",
                        "奖励",
                        "购买",
                        "篝火",
                        "选择",
                        "药水",
                        "查看",
                        "百科",
                    ]
                    checks["request_protocol"] += 1
                elif row["kind"] == "response":
                    assert row["id"] not in responses
                    responses[row["id"]] = row
                    assert row["raw"] is not None, (key, row["id"], "接口调用失败")
                    for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                        tokens[field] += row["raw"].get("usage", {}).get(field, 0)
            assert requests.keys() == responses.keys(), (key, "请求返回不配对")
            assert len(requests) == result["model_requests"]
            assert not counts or max(counts.values()) <= 20, (key, "单房请求超过20")
            if policy == "llm":
                assert len(requests) > 0 and tokens["completion_tokens"] > 0
                for field, value in tokens.items():
                    assert result["usage"][field] == value, (
                        key,
                        field,
                        "token记账不一致",
                    )
            n_actions = 0
            for line in (root / key / "events.jsonl").open():
                row = json.loads(line)
                if row["kind"] == "combat_action":
                    assert row["executor"] == (
                        "AlphaDefect录制回放" if policy == "replay" else "AlphaDefect"
                    )
                    n_actions += 1
            assert n_actions == result["combat_steps"]
            checks["combat_actions"] += n_actions
    for policy in ["baseline", "teacher-tools"]:
        results = [
            json.loads(p.read_text())
            for p in (W / "out" / policy).glob("*/result.json")
        ]
        assert len(results) == 20
        if policy == "teacher-tools":
            for result in results:
                assert (
                    not result.get("errors")
                    and not result.get("different")
                    and not result.get("resets")
                    and result.get("final_equal_after_resync")
                ), result
    output = {"passed": True, "checks": dict(checks), "failures": fail}
    (W / "out/verification.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
