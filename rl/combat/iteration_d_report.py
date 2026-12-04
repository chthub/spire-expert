"""试验 D 的五方配对、首动作与阵亡持药诊断。"""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rl.combat.iteration_d import NAMES as CATEGORIES
from rl.combat.iteration_d import VALIDATION_PREFIX
from rl.combat.iteration_plan import load
from rl.combat.iteration_rollout import enter
from rl.combat.iteration_round2_report import (
    NAMES,
    actions,
    cell,
    comparisons,
    potion_report,
    read_fight,
    report,
    store_json,
)
from rl.combat.iteration_validate import fixed_groups
from rl.combat.report import pct
from scripts.combat_decision_trace import configure

TRIAL = '试验 D'
ORDER = (*NAMES[:-1], TRIAL, NAMES[-1])


def trace_path(directory, ident):
    path = directory / 'traces' / f'{ident}.jsonl.gz'
    return path if path.exists() else path.with_suffix('')


def check_death(job, trace):
    """用最后一个战斗动作结算后的实际药栏；不按入场减消耗估计。"""
    game = enter(job)
    for action in actions(trace):
        if action not in game.actions:
            action = (*action, None)
        game.advance(action)
    if game.outcome()['outcome'] != 'loss':
        raise ValueError(f'{job["id"]} 阵亡诊断重放不符')
    return len(game.board.raw['player']['potions'])


def examine(task):
    job, directories, archived = task
    ident = job['id']
    values = {r['policy']: r for r in archived}
    values[TRIAL] = read_fight((TRIAL, directories[TRIAL], job))
    teacher_action = None
    for name in ORDER:
        row = values[name]
        directory = directories[name]
        trace = trace_path(directory, ident)
        first = next(actions(trace), None)
        row['first_action'] = first
        row['potions_at_death'] = check_death(job, trace) if row['outcome'] == 'loss' else None
        if name == NAMES[-1]:
            teacher_action = first
    for row in values.values():
        row['first_match'] = None if teacher_action is None or row['first_action'] is None else row['first_action'] == teacher_action
    return list(values.values())


def examine_checked(task):
    job, _, _ = task
    try:
        return job['id'], examine(task), None
    except (FileNotFoundError, ValueError, KeyError, RuntimeError, EOFError, gzip.BadGzipFile) as exc:
        reason = ('诊断轨迹或指标缺失' if isinstance(exc, FileNotFoundError) else
                  '诊断字段缺失' if isinstance(exc, KeyError) else '诊断轨迹或结算不符')
        return job['id'], [], {'reason': reason, 'detail': str(exc)}


def diagnostics(values, categories):
    out = ['## 首动作与阵亡持药', '',
           '验证一致率只比较同一冻结入场、同一世界的首回合开场：取各策略第一个实际执行的原子动作，含目标；未执行动作的场次不进入分母。后续回合不按回合号硬配。持药率以该策略阵亡场数为分母，取致死动作结算后药栏。', '',
           '| 类别 | 策略 | 阵亡仍持药／阵亡场 | 首回合首动作一致／可比场 |', '|---|---|---:|---:|']
    buckets = defaultdict(list)
    for row in values:
        buckets['全体', row['policy']].append(row)
        buckets[row['category'], row['policy']].append(row)
    for category in ('全体', *CATEGORIES):
        for name in ORDER:
            rs = buckets[category, name]
            deaths = [r['potions_at_death'] for r in rs if r['potions_at_death'] is not None]
            first = [r['first_match'] for r in rs if r['first_match'] is not None]
            out.append(f'| {category} | {name} | {pct(sum(n>0 for n in deaths),len(deaths))} | {pct(sum(first),len(first))} |')
    out += ['', '打标数据覆盖第 2 轮模型到达的回合开场。首动作一致率包含用药回合，排除校验未通过或有一方未执行动作的回合。', '',
            '| 类别 | 打标回合 | 老师用药丢弃 | 入训回合 | 校验丢弃 | 其他丢弃 | 第 2 轮首动作一致／可比 | 监督 token |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    total = sum((Counter(c) for c in categories.values()), Counter())
    for name in ('全体', *CATEGORIES):
        c = total if name == '全体' else Counter(categories[name])
        failed = sum(n for k, n in c.items() if k.startswith(VALIDATION_PREFIX))
        dropped = sum(c[k] for k in ('原子动作上限', '工具调用上限', '超分词窗口'))
        n = c['入训'] + c['用药'] + failed + dropped
        out.append(f'| {name} | {n} | {pct(c["用药"],n)} | {c["入训"]} | {pct(failed,n)} | {dropped} | '
                   f'{pct(c["一致"],c["可比较"])} | {c["监督"]:,} |')
    reasons = '；'.join(f'{k.removeprefix(VALIDATION_PREFIX)} {n} 回合' for k, n in sorted(total.items())
                      if k.startswith(VALIDATION_PREFIX))
    out.extend(['', f'校验丢弃原因：{reasons or "无"}。'])
    return out


def report_d(previous, prior, current, values):
    old = report(previous, prior, values, False)
    # 原报告的阶段和训练表仍只读第 2 轮产物；替换验证段为五方配对。
    begin = old.index('## 冻结验证：')
    end = old.index('## 采样与选样', begin)
    parts = [old[:begin], '\n'.join([*comparisons(values, ORDER), *potion_report(values, ORDER)]), old[end:]]
    parts[0] = parts[0].replace('### 药水成本', '选自己打得好的轨迹连续两轮改善不足 1 HP，4B 暂停这一方案。试验 D 用诚实老师标注第 2 轮模型到达的回合开场；丢弃老师主动喝药或触发复活的整个回合。训练只用新纠偏示范和十分之一读页题。\n\n### 药水成本', 1)
    selection = load(current / 'training-data/summary.json')
    parts.append('\n'.join(diagnostics(values, selection['categories'])))
    train = current / 'train'
    meta = load(train / 'training-data.json')
    curve = [json.loads(line) for line in (train / 'curve.jsonl').read_text().splitlines()]
    gradients = [r['preclip_grad'] for r in curve]
    peak = max(curve, key=lambda r: r['preclip_grad'])
    waves = sorted(current.glob('wave-*/label-timing.json'))
    out = ['## 试验 D：规模、墙钟与训练', '',
           '模型重放仅对「未执行」中的 JSON 对象忽略键顺序，其余返回文本、动作与停点仍严格核对。第二批 `g00309-r0` 第 8 次调用的差异来自轨迹写盘排序了药水参数键，实际没有执行动作；该场按正常规则打标。', '',
           '| 批次 | 入场组／轨迹 | 冻结秒 | 采样秒 | 打标回合 | 整场丢弃 | 续跑复用场 | 本次打标秒 | 场均监督 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fight_discards = Counter()
    for p in waves:
        row, wave = load(p), p.parent
        counts = [sum(m['tokens'] for m in load(f)['turns']) for f in wave.glob('labels/*.json')]
        dropped_fights = Counter(row.get('discarded_fights', {}))
        fight_discards.update(dropped_fights)
        out.append(f'| {wave.name} | {load(wave / "sample-plan.json")["size"]}／{row["fights"]} | '
                   f'{load(wave / "plan-timing.json")["seconds"]:.1f} | {load(wave / "sample/batch.json")["seconds"]:.1f} | '
                   f'{row["turns"]:,} | {pct(dropped_fights.total(),row["fights"])} | {row.get("reused_fights",0)} | '
                   f'{row["seconds"]:.1f} | {cell(counts)} |')
    fight_notes = '；'.join(f'{k} {n} 场' for k, n in sorted(fight_discards.items()))
    out += ['', f'整场丢弃原因：{fight_notes or "无"}。']
    validation = load(current / 'validation/full/batch.json')
    out += ['', (f'训练监督数：纠偏 {meta["supervised"]["纠偏 MCTS"]:,}、读页题 {meta["supervised"]["读页题"]:,}。'
                  f'准备数据 {meta["seconds"]:.1f} 秒；续训 {load(train / "done.json")["seconds"]:.1f} 秒；验证 {validation["jobs"]:,} 场、{validation["seconds"]:.1f} 秒（不含服务加载）。'),
            '', (f'更新 {len(curve):,} 步，裁剪前范数峰值 {peak["preclip_grad"]:.4g}（第 {peak["step"]:,} 步），>100 共 {sum(g>100 for g in gradients)}/{len(curve)}。'
                 f'范数 {cell(gradients)}；单步秒数 {cell([r["seconds"] for r in curve])}。'), '',
            '| 步 | 留出工具 loss | 留出读页 loss |', '|---:|---:|---:|']
    for row in [{'step': 0} | load(train / 'initial-validation.json'), *curve]:
        if 'validation' in row:
            v = row['validation']
            out.append(f'| {row["step"]} | {v["工具"]["loss"]:.6f} | {v["读页"]["loss"]:.6f} |')
    out += ['', '轮间少掉血对照见五方配对表：此前第 1−0 轮 −0.69±0.25、第 2−1 轮 −0.39±0.22；试验 D −第 2 轮采用同一配对口径。', '', f'试验产物：`{current}`。']
    parts.append('\n'.join(out))
    return '\n\n'.join(parts) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'prior', 'current', 'probe'):
        p.add_argument(name, type=Path)
    p.add_argument('--report', required=True, type=Path)
    args = p.parse_args()
    previous, prior, current = args.previous, args.prior, args.current
    archive = defaultdict(list)
    for row in load(prior / 'report-data/配对验证逐场.json'):
        archive[row['id']].append(row)
    tasks = []
    validation_drops = current / 'validation/full/discarded.json'
    discarded = {k: {'reason': '验证配对丢弃', 'detail': v} for k, v in load(validation_drops).items()} if validation_drops.exists() else {}
    groups, _ = fixed_groups(args.probe)
    for g in sorted(groups, key=lambda r: r['entry']['source']):
        teacher = previous / 'event-teacher-v1' if g['source'] == 'event' else args.probe / 'encounters/rl-split/mcts'
        directories = dict(zip(ORDER, [*(previous / f'round-{i:03d}/validation/full' for i in (0, 1)),
                                       prior / 'validation/full', current / 'validation/full', teacher], strict=True))
        for world in g['entry']['worlds']:
            ident = f'{g["entry"]["key"]}-{world}'
            if ident in discarded:
                continue
            if {r['policy'] for r in archive[ident]} != set(NAMES):
                discarded[ident] = {'reason': '原四方配对缺失'}
                continue
            tasks.append((g | {'id': ident, 'world_seed': world}, directories, archive[ident]))
    expected = len(tasks) + len(discarded)
    values = []
    if len(discarded) * 20 <= expected:
        with ProcessPoolExecutor(24, initializer=configure) as pool:
            for i, (ident, records, failure) in enumerate(pool.map(examine_checked, tasks, chunksize=8), 1):
                if failure:
                    discarded[ident] = failure
                values.extend(records)
                if i % 200 == 0 or i == len(tasks):
                    print(f'阵亡持药与首动作核对：{i}/{len(tasks)}', flush=True)
    store_json(current / 'report-data/五方丢弃.json', discarded)
    reasons = Counter(r['reason'] for r in discarded.values())
    if len(discarded) * 20 > expected:
        raise ValueError(f'五方报告丢弃 {len(discarded)}/{expected}，超过 5%：{dict(reasons)}')
    store_json(current / 'report-data/五方逐场.json', values)
    tmp = args.report.with_suffix('.partial')
    notes = '；'.join(f'{reason} {count} 场' for reason, count in sorted(reasons.items()))
    tmp.write_text(report_d(previous, prior, current, values) + f'\n五方配对丢弃 {len(discarded)}/{expected} 场：{notes or "无"}。\n')
    tmp.replace(args.report)


if __name__ == '__main__':
    main()
