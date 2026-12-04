"""只追加成本验证报告，保持已验收的机制讲解文本不变。"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from datagen.knowledge import lean_pipeline as p

HEADING = "\n## 机制讲解成本验证（新20实体）\n"


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(str(v) for v in row) + " |" for row in rows],
        ]
    )


def main() -> None:
    root = p.DEFAULT
    r = p.load(root / "auto/report.json")
    initial = p.load(root / "report.json")
    dev = p.load(root / "development_usage.json")
    audit = p.load(root / "auto/manual_audit.json")
    old = p.load(root.parent / "explanation_report.json")
    experiment = initial["total_tokens"] + r["total_tokens"]
    inclusive = dev["total_tokens"] + experiment + r["projected_with_20pct_reserve"]
    rows = [
        [
            x["name"],
            f"{x['draft_tokens']:.1f}",
            f"{x['review_tokens']:.1f}",
            f"{x['total_tokens']:.1f}",
            x["submitted"],
            x["kept"],
            x["verified"],
            x["review_rejected"],
        ]
        for x in r["per_entity"]
    ]
    cases = [
        [
            "旧" if a["flow"] == "old" else "新",
            a["entity_id"],
            a["verdict"],
            a["reason"],
        ]
        for a in audit["rows"]
    ]
    artifact = {
        "production_model_tokens": r["total_tokens"],
        "initial_prototype_tokens": initial["total_tokens"],
        "two_experiments_tokens": experiment,
        "one_time_development_tokens": dev["total_tokens"],
        "projected_production_tokens": r["projected_tokens"],
        "projected_with_20pct_reserve": r["projected_with_20pct_reserve"],
        "one_time_plus_experiments_plus_production_with_reserve": inclusive,
        "future_execution_bound": r["full_hard_bound"],
        "excluded": "调度主会话；上轮既有开发与已消耗费用",
        "pending": "补齐名称映射与随机选择公共片段后只做CPU测试，尚未再次进行LLM闭环；全量材料未生成",
        "human_review_only": True,
    }
    p.dump(root / "cost_summary.json", artifact)
    text = (
        f"""
本节输入此前样例未覆盖的20个实体：卡牌10、遗物5、药水2、敌人3；最终保留19个实体的21条规则及各21组问答、选择题。探寻没有保留条目：1条打出类题在硬约束阶段删除，另一条奖励牌中文名错误在逐条审读时删除。没有事件数据或全量结果，原有样例正文保持不变。

### 成本结果与统计口径

定版流程实测 **{r["total_tokens"]:,} token**，含缓存读取{r["cached_tokens"]:,}，共{r["model_calls"]}次调用：4批撰写、4批独立复核，另1次观察器修复后的独立重审；原调用费用未删除。以全量材料已备齐为前提，按类别均值外推1,072实体为 **{r["projected_tokens"]:,} token**，加20%余量为 **{r["projected_with_20pct_reserve"]:,}**。正常生产无工具、无自由探索、无自动重试。

本轮材料抽取与通用模板开发子会话另消耗 **{dev["total_tokens"]:,} token**，主要来自复用旧长上下文的缓存读取；两轮20实体试验合计 **{experiment:,}**。开发费用不按实体重复外推；将一次性开发、两轮试验及上述带余量的生产估算合计为 **{inclusive:,} token**。这些统计均不含调度主会话。旧章节的{old["model_budget"]["projected_entity_tokens"]:,}为旧代理式流程外推，保留作对照。

每实体费用是同批5个实体均摊的实际usage，不冒充独立计费；包含淘汰稿和重审。分母均为实际处理实体，探寻无保留条目也计入成本。

"""
        + table(
            [
                "实体",
                "撰写token",
                "复核token",
                "合计token",
                "送审规则",
                "保留",
                "完整实证",
                "独审未通过",
            ],
            rows,
        )
        + f"""

### 验证覆盖与质量对照

- 27条初稿候选中，1条因探寻打出类题在复核前淘汰；26条送审规则中2/26（{2 / 26:.2%}，分母为送审规则）缺少合法前提而未通过独审。
- 逐条审读另剔除3条，最终21条中完整实证2/21（{2 / 21:.2%}，分母为最终保留规则）。另有8条得到部分执行观测，11条没有对应执行观测；前两类合计10/21有运行样例。未完整覆盖整条条件的19条仍保守标为“仅复核”，保留原因与未覆盖项均在元数据。
- 10个由模型直接输出参数的检查均运行通过。首次易伤观测曾把源码名Vulnerable与序列化名VULNERABLE当成不同名称而误读0，适配器已统一名称；未知名称返回不支持，不再伪装0层。修复后已独立重审，原错误观测和费用留存。
- 原流程报告34/34个实体断言关联专用检查通过；新流程按整条条件覆盖保守标记，比例不等价于正确率对照。共同对照采用下面10条逐条审读。

逐条审读由本轮主代理执行，未替代真人验收：旧流程5条未发现新问题；新流程5条发现2条问题，并扩查剔除同类错误1条。样本是按机制风险挑选的，不作为总体错误率估计。

"""
        + table(["流程", "实体", "结论", "问题或核对结果"], cases)
        + """

具体发现：奖励牌Abundance被误译成“丰裕”，数据库名称是“富足”；随机分支的0权重被写成绝对不会抽中，但公共选择器不跳过0权重且使用包含零边界的判断。两名模型看同一份不完整材料时均未拦住后者。已补交叉引用中文名称映射与公共随机选择片段，CPU回归通过；补料后尚未再做一轮LLM闭环，因此当前质量不足以直接等同旧流程。

至少5个保留实体提供牌面没有明说的规则：榨取排除正在结算的自身、坚毅空手时仍获格挡、头槌在战斗结束时跳过回收、狂宴不从仆从获得最大生命、青蛙骑士严格半血取整边界及一次性冲锋。完整文字与证据见 `data/knowledge/v0/preview/lean/auto/`。

### 固定材料批量流程

1. 生成器提供紧凑实体材料、正常v0.111.0数值及依赖片段。作者每批5个实体，单次请求输出原子规则、证据引用、QA、四选一和结构化check_specs；不提供工具。模型只引用短证据编号，生成器展开生产源码路径、行号及SHA，避免手抄指纹串版。
2. 通用执行器直接读断言check_specs的template、scenario、steps、checks；用正常版本化建牌和合法动作执行。八类模板共用观察器，不创建逐实体检查函数。全量不需要样例的手配check_catalog，也不读取样例的rule_seeds。
3. 全新会话接收相同固定材料、待审文本及实际观测，单次独立复核正文、QA、选择题唯一性和实证是否对应；不接收作者推理或工具历史。失败项删除，不以新探索调用补齐数量；不完整实证标为仅复核。
4. 每次请求前预留输入字节上界和输出上限；输入不得截断证据。已有调用记录禁止重复发送或覆盖；缺usage停止并保存原始回执，不填0，不自动重试。每次调用均落盘真实usage，缓存读取计入总量。

### 取值与名单约束

- 场景只用显式v0.111.0正常工厂；native clone保持版本，state_to_dict只读。新路径不调用state_from_dict或wire默认构造器，测试在这些接口被禁用时仍通过。
- 榨取正常亡灵契约师开局需有缚魂命匣召唤奥斯提；基准局面实际伤害25／升级30，手牌预览30／36。偏差记录位于 `data/knowledge/v0/preview/lean/squeeze.json` 的notes；训练数值使用执行值。探寻为任务牌，禁止打出类检查和题目。
- 9个未完成事件由 `datagen/knowledge/constraints.py::EXCLUDED_EVENT_IDS` 精确列出并逐个测试拒绝；本轮不生成事件样本，不修改对局事件池。

### 用户确认后的全量命令（本轮未执行）

命令消费符合本轮schema的1,072实体材料清单；本轮只准备了20个新实体材料，完整清单尚未生成。材料就绪、用户确认后再执行：

```bash
# 先检查材料数；不满足则停止，不请求模型。
test "$(jq 'length' data/knowledge/v0/full_materials.json)" -eq 1072 && \\
uv run python -m datagen.knowledge.lean_pipeline prepare \\
  --materials data/knowledge/v0/full_materials.json \\
  --output data/knowledge/v0/full_lean --batch-size 5 --auto-checks --confirm-full

uv run python -m datagen.knowledge.lean_pipeline run \\
  --output data/knowledge/v0/full_lean --confirm-full --execute \\
  --base-url "$KNOWLEDGE_API_BASE" --model "$KNOWLEDGE_MODEL" \\
  --api-key-file "$KNOWLEDGE_API_KEY_FILE" --budget-tokens 50000000
```

"""
        + f"""每次按UTF-8字节数加消息封装余量计算输入token的保守上界，限制在{p.INPUT_BYTES:,}以内；输出最多{p.OUTPUT_TOKENS:,} token；215批、430次调用的保守总上限为 **{r["full_hard_bound"]:,}**。该上限包含缓存读取，不含自动修订调用；本轮全量命令不自动重试。超过材料体积或预算就停止，不退回自由探索。预计用量沿用此次相同模型口径。

产物入口：`auto/report.json`为逐实体统计，`auto/usage.json`为真实调用账单，`auto/decisions.json`为复核及实证元数据，`auto/manual_audit.json`为10条审读结果，`auto/manual_exclusions.json`为3条剔除记录；这些都是验收样例，禁止入训。
"""
    )
    validation_path = root / "validation.json"
    if validation_path.exists():
        v = p.load(validation_path)
        text += f"\n### 验收快照\n\n本任务相关{v['related_tests']['passed']}项测试通过，ruff与fresh basedpyright通过；mock 21/21仅验证协议。此前宽匹配额外遇到4项组合题失败，原因是另一会话五角色／10 workers扩容与旧三角色缓存、测试约定不一致，未修改该代码。详见 `data/knowledge/v0/preview/lean/validation.json`。\n"
    path = p.ROOT / "log/提示词预览/知识数据样例_v0.md"
    prefix = path.read_text().split(HEADING, 1)[0]
    artifact["preserved_prefix_sha256"] = hashlib.sha256(prefix.encode()).hexdigest()
    artifact["preserved_prefix_bytes"] = len(prefix.encode())
    p.dump(root / "cost_summary.json", artifact)
    path.write_text(prefix + HEADING + text)
    print(p.compact(artifact))


if __name__ == "__main__":
    main()
