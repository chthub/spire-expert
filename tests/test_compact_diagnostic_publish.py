"""紧凑诊断日志可由现有浏览页读取，飞鞋展开保留同一步的两次实际请求。"""

import json

from eval.viewer import discover, event_stream, read_records
from scripts.compact_diagnostic_publish import RUNS, publish


def test_publish_preserves_both_flight_requests(tmp_path):
    source = tmp_path / "raw"
    target = tmp_path / "log"
    original = {
        "概要": "v0.111.0|铁甲战士|进阶0|地图1",
        "玩家": "70/80|金币99|药水（0/2）: 无",
        "当前房间": "战(0,1)|层数1",
        "当前决策": {"标题": "按计划走", "选项": [{"动作": 2, "说明": "查看额外的飞鞋路线"}]},
    }
    flight = {**original, "当前决策": {"标题": "使用飞鞋更改路线"}, "路线候选（使用飞鞋）": {}}
    first = [{"role": "system", "content": "系统"}, {"role": "user", "content": "普通页"}]
    open_flight = '{"动作":2}'
    second = [*first, {"role": "assistant", "content": open_flight}, {"role": "user", "content": "展开页"}]
    rows = [
        {"类型": "开始", "种子": 32},
        {"类型": "模型输出", "步": 16, "公开局面": original, "messages": first, "输入": "普通页",
         "外部响应": {"content": open_flight}},
        {"类型": "展开飞鞋候选", "步": 16},
        {"类型": "模型输出", "步": 16, "公开局面": flight, "messages": second, "输入": "展开页",
         "外部响应": {"content": '{"动作":2,"前半程":1}'}, "飞鞋展开": True},
        {"类型": "战略执行", "步": 16, "来源": "model", "选择": {"说明": "飞行并改写计划"}},
        {"类型": "结束", "status": "victory", "requests": 2, "floor": 45},
    ]
    for name in RUNS:
        run = source / f"{name}-reviewed-quick"
        run.mkdir(parents=True)
        (run / "requests.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    publish(source, target)
    runs = discover(target)
    assert len(runs) == 7
    logged = read_records(runs["seed-06"] / "model.jsonl")
    assert logged[1]["紧凑公开局面"] == original
    assert logged[3]["紧凑公开局面"] == flight
    assert logged[3]["公开局面"]["路线候选（使用飞鞋）"] == flight["路线候选（使用飞鞋）"]
    assert logged[3]["飞鞋展开"] is True
    decision, end = event_stream(logged)
    assert (decision["floor"], decision["hp"], decision["act"]) == (1, 70, 1)
    assert [reply["messages"] for reply in decision["replies"]] == [first, second]
    assert decision["actions"] == [{"动作": 2, "说明": "查看额外的飞鞋路线"}]
    assert decision["execution"]["selection"]["说明"] == "飞行并改写计划"
    assert end["status"] == "victory"
