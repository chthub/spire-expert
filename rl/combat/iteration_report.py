"""将已落盘的本轮统计和运行状态汇总到负责人报告。"""
import argparse
import os
import time
from datetime import datetime
from pathlib import Path

from rl.combat.iteration import ROOT
from rl.combat.iteration_life import prices
from rl.combat.iteration_plan import load
from rl.combat.report import five

REPORT = Path('log/局内RL_4B迭代记录.md')
DESCRIPTION = '''# 局内 RL：4B 迭代记录

起点 `stable-B-final`，关闭思考。第 0 轮冻结验证基线。第 1 轮按净生命与药水成本选样，统计落盘后自动续训一轮，再以独立进程验证；第 2 轮不启动。冒烟独立落盘，不计入结果。

## 口径

- 采样每组 8 条、温度 0.7、`top_p=0.95`、每回合最多 30 次工具请求。常规来源内分别按普通弱／普通强／精英／首领 10%／30%／30%／30% 配额；先等权抽遭遇，再等权抽该遭遇内有供给的角色，最后抽入场。随机牌组沿用测量 A 的进房前换牌、稀有度分布、最近楼层的升级比例与五档牌组长度。世界种子独立于策略采样种子，不进入模型输入；冻结验证世界、保留种子及同一产物根目录以前轮次世界均不复用。
- 常规新回报 `(战后结算生命 − 入房前生命 − 药水成本 + 药水收益)/入房前生命上限 − [阵亡或未完]`。带入药水的主动使用、自动触发或丢弃皆记成本，复活触发按双价，实际阵亡才扣阵亡分；本场新得又用不扣，留到结算的新增药水记收益。引擎自动战后结算结束即取值，不进下一房。历战假人限时击杀为 `1/所用回合`，未击杀为 0。旧回报对照使用 `−敌方掉血/入场生命上限 − [阵亡或未完] − 0.08 × 用药瓶数 × 8/入场生命上限`，假人沿用统一口径。轨迹保留生命、用药、敌方掉血、自伤、归因不明掉血与药栏溢出；治疗溢出不进入净生命，单独事件未由引擎暴露。
- 选样用全部八条的均值、总体标准差；零标准差组不选。门槛为均值加 `max(0.5×标准差, 0.03)`，再排除整场合法率低于 90%、撞上限或未完成的轨迹，每组最多两条。战损为敌方造成的实际生命损失；五数顺序为最小／P25／中位／P75／最大。
- 续训复用 SFT 工具消息和监督掩码：合法工具请求监督，已执行合法前缀的非法调用作为上下文但不监督，不监督工具回包。MCTS 示范按实际监督 token 精确等量抽取，读页题 v1 按题型取十分之一。正式训练需负责人确认文件。
- 验证固定每世界一条、温度 0.2；对照使用诚实 MCTS（普通／精英／事件每步 1,000 次，首领 4,000 次）。少掉血为组均值减入选值；验证配对差为模型减 MCTS。
'''


def pricing_table():
    lines = ['### 药水成本', '', ('稀有度、药水名称取自 `gamedb/v0.111.0/potions.json`。商店基价 50／75／100，比例为 2:3:4；'
             '列中标价为未折扣的基础浮动区间。无商店标价的事件和衍生药水记零价，仍保留实际变化及来源。'), '',
             '| 稀有度 | 商店基价 | 浮动标价 | 折算血量 | 药水 |', '|---|---:|---:|---:|---|']
    values = list(prices().values())
    tiers = dict.fromkeys((p['rarity'], p['gold'], p['band'], p['hp']) for p in values)
    for rarity, gold, band, hp in sorted(tiers, key=lambda t: (t[1] is None, t[1] or 0, t[0])):
        names = '、'.join(p['name'] for p in values if p['rarity'] == rarity)
        lines.append(f'| {rarity} | {gold or "—"} | {band} | {hp:g} | {names} |')
    return '\n'.join(lines)


def live(path, count):
    n = sum(1 for p in (path / 'metrics').glob('*.json') if p.is_file())
    return f'{n:,}/{count:,} 场已落盘'


def text(root):
    sections = [DESCRIPTION, pricing_table(), '', f'数据更新时间：{datetime.now().astimezone().isoformat(timespec="seconds")}。', '', '## 实测墙钟', '',
                '| 步骤 | 墙钟秒 | 进度／来源 |', '|---|---:|---|']
    smoke, formal, zero = (root / name for name in ('smoke-200', 'round-001', 'round-000'))
    baseline = zero / 'validation/full'
    process = [
        ('事件验证 MCTS', root / 'event-teacher-v1/batch.json', live(root / 'event-teacher-v1', 31)),
        ('第 0 轮验证', baseline / 'batch.json', live(baseline, 1513)),
        ('冒烟冻结入场', smoke / 'plan-timing.json', '200 组'),
        ('冒烟采样', smoke / 'sample/batch.json', live(smoke / 'sample', 1600)),
        ('冒烟选样', smoke / 'selection/summary.json', '200 组'),
        ('冒烟训练数据', smoke / 'train/training-data.json', 'RL 工具回合、旧示范、读页题'),
        ('冒烟续训', smoke / 'train/done.json', '一轮'),
        ('冒烟验证', smoke / 'validation/smoke/batch.json', '固定池、事件池小样'),
        ('第 1 轮冻结入场', formal / 'plan-timing.json', '2,000 组'),
        ('第 1 轮采样', formal / 'sample/batch.json', live(formal / 'sample', 16000)),
        ('第 1 轮选样', formal / 'selection/summary.json', '2,000 组'),
        ('第 1 轮训练数据', formal / 'train/training-data.json', 'RL 工具回合、旧示范、读页题'),
        ('第 1 轮续训', formal / 'train/done.json', '一轮'),
        ('第 1 轮验证', formal / 'validation/full/batch.json', live(formal / 'validation/full', 1513)),
    ]
    for title, path, notes in process:
        if path.is_file():
            s = load(path)
            seconds = s.get('seconds', s.get('selection_seconds', 0))
            sections.append(f'| {title} | {seconds:.1f} | {notes} |')
        else:
            sections.append(f'| {title} | — | {notes} |')
    sections += ['']
    audit = root / 'plan-audit.json'
    if audit.exists():
        sections += [(f'入场隔离核对：正式与冒烟合计 {load(audit)["unique_worlds"]:,} 个互异新世界，'
                     '均避开固定验证世界与保留世界；来源整局不与验证池或 70 场面板重叠。'), '']
    mini = root / 'four-group-check/selection-check/train-data/training-data.json'
    if mini.exists():
        data = load(mini)
        pair = data['supervised']['RL']
        sections += [(f'小规模连通性核对：用 2 组完整模型轨迹交叉检查选样、SFT 掩码和等量抽样；'
                     f'RL／MCTS 监督 token 各 {pair:,}，读页题 {data["rows"]["读页题"]:,} 道；'
                     f'训练数据准备 {data["seconds"]:.1f} 秒。此项没有训练，不计入 200 组冒烟。'), '']
    stages = [(baseline / 'report.md', '第 0 轮验证基线', '全池完成后生成配对表。'),
              (formal / 'selection/report.md', '第 1 轮采样与选样', '整轮采样齐备后生成选样表。'),
              (formal / 'validation/full/report.md', '第 1 轮验证', '续训结束后启动独立验证进程并生成三方并排对照。'),
              (smoke / 'selection/report.md', '冒烟选样', '200 组完成后生成；不计入正式结果。')]
    for path, title, pending in stages:
        if path.exists():
            sections += [path.read_text().rstrip(), '']
        else:
            sections += [f'## {title}', '', pending, '']
    done, verify = smoke / 'train/done.json', smoke / 'validation/smoke/report.md'
    if done.exists():
        info = load(smoke / 'train/training-data.json')
        curve = list(read_curve(smoke / 'train/curve.jsonl'))
        seconds = five(r['seconds'] for r in curve)
        gradients = five((r['preclip_grad'] for r in curve), places=2)
        over = sum(r['grad_over_100'] for r in curve)
        sections += ['## 冒烟续训（不计入结果）', '',
                     f'完成 {load(done)["updates"]} 次更新；样本数 {info["rows"]}，监督 token {info["supervised"]}。',
                     f'单步耗时五数 {seconds} 秒；裁剪前梯度五数 {gradients}；>100 更新 {over}。', '']
    if verify.exists():
        sections += [verify.read_text().rstrip(), '']
    sections += ['## 产物与续跑', '', (f'产物根目录：`{root}/`。`metrics/` 为逐场统计，`traces/` 为压缩轨迹；'
                 '`selection/summary.json` 与 `turns.jsonl` 为选样统计和工具监督数据。'), '']
    for name in ('pipeline', 'plan', 'event-teacher'):
        pid = root / f'{name}.pid'
        if pid.exists():
            sections.append(f'- `{name}` PID {pid.read_text().strip()}，日志 `{root}/{name}.log`。')
    for step, label in (('train', '第 1 轮正式训练'), ('validation', '第 1 轮独立验证')):
        pid = formal / f'{step}.pid'
        if pid.exists():
            sections.append(f'- {label} PID {pid.read_text().strip()}，日志 `{formal}/{step}.log`。')
    sections += ['', '同配置续跑使用 `rl/combat/run_iteration.sh all|baseline|smoke|sample`；已落盘的轨迹按配置指纹跳过。',
                 '正式训练入口为 `iteration train --approval <负责人确认文件>`；冒烟使用 `--smoke`，两者目录隔离。', '']
    return '\n'.join(sections)


def read_curve(path):
    import json

    with path.open() as stream:
        yield from map(json.loads, stream)


def alive(pid):
    stat = Path(f'/proc/{pid}/stat')
    try:
        return stat.read_text().split(') ', 1)[1][0] != 'Z'
    except FileNotFoundError:
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--report', type=Path, default=REPORT)
    p.add_argument('--watch-pid', type=int)
    args = p.parse_args()
    tmp = args.report.with_name(f'.{args.report.name}.{os.getpid()}.partial')
    while True:
        tmp.write_text(text(args.root))
        tmp.replace(args.report)
        if not args.watch_pid or not alive(args.watch_pid):
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
