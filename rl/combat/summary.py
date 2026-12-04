"""开训前只读测量的首页摘要。"""
from collections import Counter
from statistics import mean, median

ISSUE_PROPOSALS = [
    '## 模拟器问题追踪：建议登记文本', '',
    '以下两行建议放在主仓库 `docs/模拟器问题追踪.md` 的「上游引擎与绑定」、紧邻 U01；编号由主仓库统一分配。主仓库文件未改。', '',
    '| 编号 | 现象 | 影响 | 优先级 | 状态 | 处理 | 出处 |', '|---|---|---|---|---|---|---|',
    '| 待编号 | 重拳出击选「我能打两个」后直接离开并发奖，没有「战斗」确认页及两个拳击构装体的遭遇 | 对局、事件入场、奖励 | 中 | 未处理 | `sts2-content/src/events/shared.rs:2003–2016` 的分支直接产生遗物与药水；建议补事件确认、双敌实体、胜利才发的额外奖励与跳过战斗的「顺走」回归，约 2–3 文件、1–2 人日 | `PunchOff.cs:42–53,107–139`；`PunchOffEventEncounter.cs:13–24` |',
    '| 待编号（关联 U01） | 商人？？？和重拳出击被默认采集排除；商人战在持污浊药水时可经事件投掷选项开战，定向夹具 5/5 | 对局、事件覆盖、知识 | 中 | 已绕开 | `sim/env.py:34–45` 排除两者；商人投掷实现位于 `sts2-content/src/events/act2_hive.rs:991–1035`。先对拍商人门槛、药水消耗与战后奖励，再考虑单独解除排除；重拳出击等上一项通过。同步 `datagen/knowledge/constraints.py`、补名单和入场回归，排除配置本身约 2 文件、半天，不含事件实现 | `FakeMerchant.cs:101–124,147–164`；`FoulPotion.cs:96–121`；`PunchOff.cs:42–53,120–139` |', '',
]


def summarize(root, entries, full, teacher_rows, rates, branch, coverage, implants):
    from rl.combat.report import (
        damage,
        data,
        entry_of,
        load,
        model_groups,
        outcome,
        pct,
    )

    teachers = {(entry_of(r)['key'], r['job']['world_seed']): r for r in teacher_rows if outcome(r) in {'win', 'loss'}}
    paired = [(group, teachers[key, world]) for (key, world, t), group in full.items() if t == .2 and (key, world) in teachers]
    avg = [mean(map(damage, g))-damage(m) for g, m in paired]
    best = [min(map(damage, g))-damage(m) for g, m in paired]
    first = [median(len({r['first_seq'] for r in g}) for (_, _, t), g in full.items() if t == temp)
             if any(k[2] == temp for k in full) else 0 for temp in (.2, .7, 1.)]
    tr = coverage.get('scopes', {}).get('training', {}).get('items', {})
    unseen = set(tr.get('cards', {}).get('incidence', {})) - set(tr.get('played', {}).get('incidence', {}))
    sources = []
    for k in ('A', 'B'):
        out = root / f'source-{k}'
        finished = [m for m in data(out / 'mcts') if outcome(m) in {'win', 'loss'}]
        model = model_groups(data(out / 'source'))[1]
        by_pair = {(entry_of(m)['key'], m['job']['world_seed']): damage(m) for m in finished}
        gaps = [mean(map(damage, rows)) - by_pair[e, w] for (e, w, _), rows in model.items() if (e, w) in by_pair]
        win = pct(sum(outcome(m) == 'win' for m in finished), len(finished))
        gap = f'；{len(gaps)} 个完整配对组平均差 {mean(gaps):+.1f} 血' if gaps else '；尚无完整模型配对'
        sources.append(f'{k} 老师胜 {win}{gap}')
    enc = root / 'encounters'
    train, validation = [load(enc / 'rl-split' / f'{n}-v1.json', {'entries': []})['entries'] for n in ('train', 'validation')]
    train_cells = Counter((r['encounter'], r['character']) for r in train)
    ready = rates.get(128, 0)
    extra = sum('supplement/' in x['source'] for x in entries)
    p = f'{len(paired)} 组平均差 {mean(avg):+.1f} 血、组内最低战损平均差 {mean(best):+.1f} 血' if paired else '暂无完整配对'
    return ['## 结论摘要', '',
            f'1. **入场池**：冻结 {len(entries)} 个测量入场，每个配 2 个世界，含 {extra} 个新种子补采入场。',
            f'2. **同世界差异**：{len(full)}/1,800 组八条均完赛；温度 0.2／0.7／1.0 的首回合不同序列数中位为 {first[0]:g}／{first[1]:g}／{first[2]:g}。',
            f'3. **对诚实 MCTS**：同入场、同世界、温度 0.2，{p}（模型减老师）。',
            f'4. **单卡吞吐**：并发 128 完赛 {ready:.0f} 场/小时，16,000 场约 {16000/ready:.2f} 小时。' if ready else '4. **单卡吞吐**：并发 128 未落盘。',
            f'5. **回合级分叉**：同世界逐字节重放 {sum(r["same_bytes"] for r in branch)}/{len(branch)}，只重抽隐藏信息 {sum(r["visible_equal"] and r["different_suffix"] for r in branch)}/{len(branch)}。',
            f'6. **覆盖度**：工具训练牌组有 {len(unseen)} 个牌版本未在监督回包实际打出；定向加牌 {sum(r.get("add", {}).get("success", False) for r in implants)}/{len(implants)} 通过。',
            f'7. **入场来源对比**：{sources[0]}；{sources[1]}（战损差为模型减老师）。',
            f'8. **遭遇分层**：训练 {len(train):,} 个入场、{sum(n >= 8 for n in train_cells.values())}/450 格达到 8 个；固定验证 {len(validation)}/{800} 个入场。', '']
