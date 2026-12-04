"""由正式60局及原生老师基准生成报告；诊断运行单独归档。"""

import json
from collections import Counter
from pathlib import Path

from live_summary import exact, wilson

W = Path(__file__).resolve().parents[1]
NAMES = {
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "SILENT": "静默猎手",
    "IRONCLAD": "铁甲战士",
    "NECROBINDER": "亡灵契约师",
}
PAGES = {
    "event": "事件",
    "map_choice": "地图选路",
    "rewards": "奖励目录",
    "card_reward": "牌奖选择",
    "shop": "商店",
    "selection": "目标选择",
    "rest_site": "篝火",
}


def load(path):
    return json.loads(path.read_text())


def percent(k, n):
    return f"{100 * k / n:.1f}%（{k}/{n}）" if n else "无请求"


def main():
    jobs = load(W / "out/jobs.json")
    rows = {
        p: {j["key"]: load(W / "out" / p / j["key"] / "result.json") for j in jobs}
        for p in ["replay", "random", "llm"]
    }
    summary = {p: load(W / "out" / p / "summary.json") for p in rows}
    s = summary["llm"]
    t = s["totals"]
    n = len(jobs)
    verification = load(W / "out/verification.json")
    assert verification["passed"]
    source = {
        j["key"]: load(W / "out/baseline" / j["key"] / "result.json") for j in jobs
    }
    teacher_wins = sum(r["win"] for r in source.values())
    model_wins = sum(r["win"] for r in rows["llm"].values())
    b = sum(r["win"] and not source[k]["win"] for k, r in rows["llm"].items())
    c = sum(not r["win"] and source[k]["win"] for k, r in rows["llm"].items())
    fb = Counter(
        item["reason"] for r in rows["llm"].values() for item in r["fallbacks"]
    )
    out = [
        f"老师全动作回放一致：{summary['replay']['replay_equal']}/{n} 局（包含录制的 AlphaDefect 战斗动作）。",
        f"27B 首次合法率：{100 * t['first_legal'] / t['first_pages']:.1f}%（{t['first_legal']}/{t['first_pages']} 个决策停点）。",
        f"27B 兜底：{t['fallbacks']} 次（连续6次非法 {fb['连续6次非法']} 次；本房请求上限 {fb['本房间模型请求上限']} 次）。",
        f"27B 每局平均：{t['model_requests'] / n:.1f} 次请求；{t['total_tokens'] / n:,.1f} token；{t['seconds'] / n:.1f} 秒。",
        "",
        "# 实时原生整局验收",
        "",
        "正式表含老师回放、随机合法策略、27B 各20局，五角色各4局进阶10；不含修复前的接口诊断运行。原始请求、输出、原生状态和所有失败尝试均保留在归档中。",
        f"27B **{model_wins}/{n} 胜**，随机策略 **{sum(r['win'] for r in rows['random'].values())}/{n} 胜**，同开局全网络老师 **{teacher_wins}/{n} 胜**。三组正式局均到达本体终局，无动作上限截断。GPU0–1已释放。",
        "",
        "## 1. 五角色结果",
        "",
        "| 角色 | 老师 | 随机 | 27B | 27B Wilson 95%区间 | 27B平均终层 |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for role, name in NAMES.items():
        keys = [j["key"] for j in jobs if j["character"] == role]
        sub = [rows["llm"][k] for k in keys]
        wins = sum(r["win"] for r in sub)
        interval = wilson(wins, len(sub))
        assert interval is not None
        lo, hi = interval
        out.append(
            f"| {name} | {sum(source[k]['win'] for k in keys)}/{len(keys)} | {sum(rows['random'][k]['win'] for k in keys)}/{len(keys)} | {wins}/{len(keys)} | {lo * 100:.1f}%–{hi * 100:.1f}%（{len(keys)}局） | {sum(r['floor'] for r in sub) / len(sub):.2f} |"
        )
    out += ["", "| 全部20局 | 胜率 | Wilson 95%区间 |", "| --- | --- | --- |"]
    for name, wins in [
        ("全网络老师", teacher_wins),
        ("随机合法", sum(r["win"] for r in rows["random"].values())),
        ("27B", model_wins),
    ]:
        interval = wilson(wins, n)
        assert interval is not None
        low, high = interval
        out.append(
            f"| {name} | {percent(wins, n)} | {low * 100:.1f}%–{high * 100:.1f}%（{n}局） |"
        )
    out += [
        "",
        f"同角色、同种子配对共{n}对：仅27B胜 {b} 对，仅老师胜 {c} 对，双侧精确 McNemar p={exact(b, c):.8g}。每角色仅4局，本表用于实时整局流程验收。终层采用宿主观察 floor，涅奥为0。",
        "",
        "## 2. 请求、合法性与开销",
        "",
        f"- 首次合法率按 `(房间, 页面阶段, 原生步号)` 划分决策停点，每个停点只计首个模型请求：{percent(t['first_legal'], t['first_pages'])}。查询也按工具合法性计分。",
        f"- 所有模型请求中合法 {percent(t['model_requests'] - t['invalid_requests'], t['model_requests'])}；非法 {t['invalid_requests']} 次。非法批次中已执行的合法前缀保留。",
        f"- 服务端累计输入 {t['prompt_tokens']:,}、输出 {t['completion_tokens']:,}、合计 {t['total_tokens']:,} token；思考 token {t.get('reasoning_tokens', 0)}。",
        f"- API累计耗时 {t['request_seconds']:.1f} 秒，平均 {t['request_seconds'] / t['model_requests']:.2f} 秒/请求；每局平均API耗时 {t['request_seconds'] / n:.1f} 秒，局执行平均 {t['seconds'] / n:.1f} 秒。局执行计时含网络载入、宿主初始化及落盘，不含Python入口模块导入。",
        "",
        "| 页面 | 请求数（合计 " + str(t["model_requests"]) + " 次） |",
        "| --- | ---: |",
    ]
    for page, count in sorted(s["page_requests"].items(), key=lambda x: -x[1]):
        out.append(f"| {PAGES.get(page, page)} | {count} |")
    errors = Counter()
    for text, count in s["invalid_types"].items():
        key = next(
            (
                label
                for marker, label in [
                    ("工具参数不符合定义", "参数类型或结构"),
                    ("金币不足", "金币不足"),
                    ("该药水当前不能", "药水当前不可用或目标非法"),
                    ("路线缺少连线", "路线连线或飞行次数"),
                    ("路线坐标", "路线坐标格式"),
                    ("该奖励已领取", "重复领奖"),
                    ("药水栏已满", "满药栏购买"),
                    ("药水栏位不存在", "空药槽"),
                    ("选项编号", "选项越界"),
                    ("工具名称", "工具名称"),
                ]
                if marker in text
            ),
            "其他原生合法性错误",
        )
        errors[key] += count
    out += ["", "| 非法类型 | 次数 |", "| --- | ---: |"]
    out += [f"| {kind} | {count} |" for kind, count in errors.most_common()]
    out += [
        "",
        "### 实际问题样例",
        "",
        "| 开局 / 请求号 | 原始调用 | 本体/执行器返回 |",
        "| --- | --- | --- |",
    ]
    examples = {}
    for key in rows["llm"]:
        last = None
        for line in (W / "out/llm" / key / "events.jsonl").open():
            event = json.loads(line)
            if event["kind"] == "tool":
                last = event
            if event["kind"] == "model_result" and not event["valid"] and last:
                text = last["result"].get("result")
                text = (
                    text
                    if isinstance(text, str)
                    else str(last["result"].get("display_changes"))
                )
                label = next(
                    (
                        label
                        for marker, label in [
                            ("工具参数不符合定义", "schema"),
                            ("金币不足", "gold"),
                            ("该药水当前不能", "potion"),
                            ("路线缺少连线", "route"),
                        ]
                        if marker in text
                    ),
                    None,
                )
                if label and label not in examples:
                    examples[label] = (key, event["id"], last, text)
    for key, number, event, text in examples.values():
        call = json.dumps(
            {"name": event["name"], "arguments": event["arguments"]},
            ensure_ascii=False,
            separators=(",", ":"),
        ).replace("|", "／")
        out.append(
            f"| `{key}` / {number} | `{call}` | {text.replace(chr(10), ' ').replace('|', '／')} |"
        )
    out += [
        "",
        "## 3. 实现与核验",
        "",
        "- 本体无界面宿主 v0.111.1；三原生角色格式19/20/23，铁甲战士与亡灵契约师用 xver2 格式28、v0.111 内容表。战斗为 CPU float32 贪心，无MCTS。",
        "- `project/sim/native_strategic_game.py`、`strategic_tools.py`、`eval/strategic_tool_harness.py`、`strategic_tool_conversation.py`直接复用现有实现。一房间一段对话，首页/续页/工具返回与训练数据同源；system为空，OpenAI tools下发原八工具。",
        "- `eval/llm_client.py`与主仓文件SHA一致；服务复用training-27b本地vLLM脚本，增加`qwen3_xml`自动工具解析。使用指定 step-001199 LoRA，`temperature=0,max_tokens=768,enable_thinking=false`，服务上下文32768。",
        "- 世界保持工具奖励模式；发布网络的战斗选牌观察去掉宿主追加的局外药水候选，贪心结果绑定回本体当前动作下标。数值fixture与本体原生观察逐字段相同，不改变权重、实体特征及游戏状态。",
        "- 单选自动执行；连续6次非法或单房20次模型请求后，从本体合法动作中优先离开/跳过推进，记录理由和实际动作。无效工具参数和错误原样继续；无JSON调用时保留原始assistant及调用ID。",
        "- 老师策略按录制的局外工具与AlphaDefect战斗动作回放；验收胜负、终层及终局公开状态逐局一致。公开状态比较仅排除每次读取即消费的HP增量事件列表；另有20局工具编译的完整存档等价审计。随机与27B的战斗均重新调用发布网络。",
        "- 预留`CombatBackend`、`ModelCombatBackend`和`ModelSimulationBackend`，本次后二者明确未实现。",
        "",
        "### 修复过的接口问题",
        "",
        "1. 局外菜单扩展误进入战斗选牌，网络会反复排队弃药。原生与扩展观察对拍定位：同一选牌页5个原生候选、扩展页另加1个弃药。改为发布网络原生候选投影；卡死随机种子修复后167步正常到终局。",
        "2. 整场关闭工具模式会自动领遗物，破坏自选奖励。最终实现不切换世界奖励模式。",
        "3. 老师净奖励编译补上“先领取新药再使用”和重抽牌奖的真实停点。20局编译均无重置、错误或存档差异。",
        "4. 回放保留来源自动步时间线，避免同房连续两次`选择[1]`误匹配；记录实际自动动作作为跳过源工具调用的证据。",
        "5. 商店只剩离开与弃药时，若仍有可负担且未售出的药水，保留决策页，允许先弃瓶再买。对正式27B与随机共40局审计无此节点，0行符合预期；老师回放单独覆盖此边界。",
        "",
        f"最终机器验收：`out/verification.json`；{verification['checks'].get('request_protocol', 0)} 次真实API请求协议核验，{verification['checks'].get('combat_actions', 0):,} 次实际战斗动作；8项无网络回归、ruff与basedpyright通过。CPU工作进程按服务11、27B两并发7、老师三并发10调度，留检查/复制额度，不超过32；仅GPU0–1。",
        "",
        "另核对老师回放全部418场战斗的胜负、HP、回合及完整玩家快照，418/418场一致（`out/capture-replay-check.json`）。从共享运行时包重新展开后，原生角色与移植角色各再跑1局，均正常终局（`out/deployment-*-smoke.log`）。",
        "",
        "## 4. 逐局结果",
        "",
        "| 角色 | 种子 | 老师胜/终层 | 随机胜/终层 | 27B胜/终层 | 请求 | 首次合法/停点 | 兜底 |",
        "| --- | --- | --- | --- | --- | ---: | --- | ---: |",
    ]
    for job in jobs:
        key = job["key"]
        r = rows["llm"][key]
        a = source[key]
        b = rows["random"][key]
        out.append(
            f"| {NAMES[job['character']]} | `{job['seed']}` | {'胜' if a['win'] else '负'}/{a['floor']} | {'胜' if b['win'] else '负'}/{b['floor']} | {'胜' if r['win'] else '负'}/{r['floor']} | {r['model_requests']} | {r['first_legal']}/{r['first_pages']} | {len(r['fallbacks'])} |"
        )
    out += [
        "",
        "## 5. 交付与复跑",
        "",
        "- `README.md`：本地展开、服务启停、按角色/种子/进阶/端点/战斗代打批量运行。",
        "- `out/runtime.tar.gz`：独立原生宿主、游戏资源、小模型权重、旧内容表、Python依赖及老师原始源。展开后用交付的两处共用文件修正覆盖。27B底座/容器文件系统复用本机只读缓存，不重复复制52GB底座。",
        "- `out/raw-data.tar.gz`：60局正式原文、诊断运行及失败尝试；归档内`llm/<key>/requests.jsonl`保存实际messages/tools和原始response，`events.jsonl`保存解析/返回/实际执行者，`native.jsonl.gz`与`battles.jsonl`保存公开局面及本体战斗入场/结算。解压到本地`out/`即可按原目录浏览。",
        "- `out/{llm,random,replay}/summary.json`、`games.csv`：汇总及逐局计数；`tool-trace.json`采用revision7的`meta + rooms + turns`结构，完整对话在原始归档内。",
        "- `out/gpu-final.csv`、`gpu-final-processes.csv`：GPU释放证据；密钥不随交付复制。",
        "",
    ]
    (W / "REPORT.md").write_text("\n".join(out))


if __name__ == "__main__":
    main()
