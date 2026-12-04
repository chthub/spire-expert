"""第 2 轮报告：配对验证、净生命账本、用药和采样对照。"""
import argparse
import fcntl
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import pairwise
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from rl.combat.iteration_life import LifeLedger, prices
from rl.combat.iteration_plan import load
from rl.combat.iteration_report import pricing_table
from rl.combat.iteration_rollout import enter
from rl.combat.iteration_score import outcome, potion_terms, score
from rl.combat.iteration_validate import fixed_groups
from rl.combat.report import ROLE, five, pct
from scripts.combat_decision_trace import configure

USAGE = ('主动使用', '自动复活')
NAMES = ('第 0 轮', '第 1 轮', '第 2 轮', '诚实 MCTS')


def actions(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        for line in stream:
            r = json.loads(line)
            for a in ([r['applied']] if r['type'] == 'step' else r.get('applied', []) if r['type'] == 'request' else []):
                yield tuple(tuple(v) if isinstance(v, list) else v for v in a)


def read_fight(task):
    name, directory, job = task
    ident = job['id']
    r = load(directory / 'metrics' / f'{ident}.json')
    if any(r['job'][k] != job[k] for k in ('entry', 'world_seed')):
        raise ValueError(f'{name} {ident} 与冻结配对不符')
    result = {'enemy_loss': 0} | r['result']
    life = r.get('parts', {}).get('life')
    if life is None:
        game = enter(job)
        ledger = LifeLedger(game, job['entry'])
        path = directory / 'traces' / f'{ident}.jsonl.gz'
        if not path.exists():
            path = path.with_suffix('')
        for key in actions(path):
            # 工具记录可能省略单张出牌的空目标；合法动作键由模拟器决定。
            actual = key if key in game.actions else (*key, None)
            if actual not in game.actions:
                raise ValueError(f'{name} {ident} 已存动作无法回放：{key}')
            game.advance(actual)
        replayed = {'enemy_loss': 0} | game.outcome()  # 无动作的轨迹没有战损累计字段。
        checks = ('hp_start', 'hp_end', 'enemy_loss', 'actions', 'terminal', 'outcome')
        if any(replayed[k] != result[k] for k in checks):
            raise ValueError(f'{name} {ident} 回放与存档终态不符：{[(k, replayed[k], result[k]) for k in checks if replayed[k] != result[k]]}')
        life = ledger.result()
        life |= potion_terms(life, prices())
    used = [p for p in life['removed_potions'] if p['mode'] in USAGE]
    delta = life['settled']['hp'] - life['before_room']['hp']
    return {'policy': name, 'id': ident, 'outcome': outcome(result), 'category': job['category'],
            'act': job['entry']['act'], 'role': ROLE[job['entry']['character']], 'damage': result['enemy_loss'],
            'net': delta, 'cost': life['potion_cost'], 'gain': life['potion_gain'], 'adjusted': delta-life['potion_cost'],
            'reward_net': delta-life['potion_cost']+life['potion_gain'], 'used': used, 'held': bool(life['opening_potions']),
            'legal': r.get('legal', 0), 'requests': result.get('requests', 0)}


def validation(previous, current, probe, output, historical):
    groups, _ = fixed_groups(probe)
    tasks = []
    for group in groups:
        for world in group['entry']['worlds']:
            job = group | {'id': f'{group["entry"]["key"]}-{world}', 'world_seed': world}
            source = previous / 'event-teacher-v1' if group['source'] == 'event' else probe / 'encounters/rl-split/mcts'
            directories = [previous / f'round-{i:03d}/validation/full' for i in (0, 1)] + [current / 'validation/full', source]
            for name, directory in zip(NAMES, directories, strict=True):
                if not historical or name != NAMES[2]:
                    tasks.append((name, directory, job))
    cache = output / '历史验证账本.json'
    historical_rows = load(cache) if cache.exists() else []
    if historical_rows:
        expected = {(name, job['id']) for name, _, job in tasks if name != NAMES[2]}
        if {(r['policy'], r['id']) for r in historical_rows} != expected:
            raise ValueError('历史回放缓存与本次冻结池不符')
        tasks = [t for t in tasks if t[0] == NAMES[2]]
    with ProcessPoolExecutor(12, initializer=configure) as pool:
        values = historical_rows + list(pool.map(read_fight, tasks, chunksize=4))
    store_json(cache, [r for r in values if r['policy'] != NAMES[2]])
    return values


def store_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    tmp.replace(path)


def cell(xs):
    return f'{mean(xs):+.2f}；{five(xs, 2)}' if xs else '—'


def paired_delta(xs):
    if not xs:
        return '—'
    err = f' ± {stdev(xs)/sqrt(len(xs)):.2f}' if len(xs) > 1 else ''
    return f'{mean(xs):+.2f}{err}；{five(xs, 2)}（{len(xs)}）'


def comparisons(values, names=NAMES):
    buckets = defaultdict(lambda: defaultdict(dict))
    for row in values:
        g = row['category']
        for scope in ('全体', g, f'{row["act"]} 幕 × {g}', f'{row["role"]} × {g}'):
            buckets[scope][row['policy']][row['id']] = row
    out = ['## 冻结验证：模型与诚实 MCTS', '',
           '四方共用入场与世界。净生命＝战后结算生命减入房前生命；成本按带入瓶的移除计（普通 12／罕见 18／稀有 24，事件及衍生 0，自动复活双价）。净生命扣药不加收益；回报净额另加战后留下的新药。木桩超时是完赛。',
           '生命与成本比较只纳入本分层全部列示策略均完赛的同一批世界；阵亡、未完及合法率用全池。数值为均值；最小／P25／中位／P75／最大。掉血配对差另以各方与 MCTS 双方完赛为分母。', '',
           '| 分层 | 策略 | 完赛交集 / 全池 | 净生命 | 药水成本 | 净生命扣药 | 回报净额均值 | 阵亡 | 未完 | 胜 | 合法 | 敌方掉血减 MCTS（差±标准误；五数；场数） |',
           '|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---|']
    for scope, policies in buckets.items():
        complete = set.intersection(*[{ident for ident, r in cohort.items() if r['outcome'] != 'incomplete'} for cohort in policies.values()])
        teacher = policies[NAMES[-1]]
        for name in names:
            if name not in policies:
                continue
            cohort = policies[name]
            all_rows = list(cohort.values())
            paired = [cohort[i] for i in sorted(complete)]
            statuses = Counter(r['outcome'] for r in all_rows)
            requests = sum(r['requests'] for r in all_rows)
            damage = [r['damage']-teacher[i]['damage'] for i, r in cohort.items()
                      if r['outcome'] != 'incomplete' and teacher[i]['outcome'] != 'incomplete']
            out.append(f'| {scope} | {name} | {len(paired)} / {len(cohort)} | {cell([r["net"] for r in paired])} | '
                       f'{cell([r["cost"] for r in paired])} | {cell([r["adjusted"] for r in paired])} | '
                       f'{format(mean(r["reward_net"] for r in paired), "+.2f") if paired else "—"} | {pct(statuses["loss"], len(cohort))} | '
                       f'{pct(statuses["incomplete"], len(cohort))} | {statuses["win"]} | '
                       f'{pct(sum(r["legal"] for r in all_rows), requests) if requests else "—"} | {paired_delta(damage) if name != NAMES[-1] else "—"} |')
    all_policies = buckets['全体']
    old_names = (NAMES[0], NAMES[1], NAMES[-1])
    historical = [all_policies[old_names[0]][i]['id'] for i in sorted(all_policies[old_names[0]])
                  if all(all_policies[n][i]['outcome'] != 'incomplete' for n in old_names)]
    if historical:
        out += ['', f'### 历史三方共同完赛（{len(historical):,} 场）', '',
                '| 策略 | 每场瓶数 | 净生命 | 药水成本 | 净生命扣药 |', '|---|---:|---|---|---|']
        for n in old_names:
            subset = [all_policies[n][i] for i in historical]
            out.append(f'| {n} | {mean(len(r["used"]) for r in subset):.3f} | {cell([r["net"] for r in subset])} | '
                       f'{cell([r["cost"] for r in subset])} | {cell([r["adjusted"] for r in subset])} |')
    names = [n for n in names if n != NAMES[-1] and n in all_policies]
    out += ['', '全池敌方掉血轮间配对差（双方均完赛）：']
    for a, b in pairwise(names):
        x, y = all_policies[a], all_policies[b]
        out.append(f'- {b} − {a}：{paired_delta([r["damage"]-x[i]["damage"] for i, r in y.items() if "incomplete" not in (r["outcome"], x[i]["outcome"])])}。')
    return out


def potion_report(values, policy_order=NAMES):
    out = ['', '## 验证用药', '', '瓶数只含主动使用和自动触发（含当场新拿到的瓶），丢弃只计成本。首领持药指战斗开始时持药；未用包括主动弃瓶但未喝。', '',
           '| 策略 | 类别 | 场数 | 每场用药均值；五数 | 用药场 | 首领持药未用 / 持药 |', '|---|---|---:|---|---:|---:|']
    grouped = defaultdict(list)
    detail = Counter()
    for r in values:
        grouped[r['policy'], '全体'].append(r)
        grouped[r['policy'], r['category']].append(r)
        for p in r['used']:
            detail[prices()[p['id']]['name'], r['category'], r['policy']] += 1
    for (name, group), cohort in grouped.items():
        n = len(cohort)
        used = [len(r['used']) for r in cohort]
        count = sum(u > 0 for u in used)
        held = [r for r in cohort if r['category'] == '首领' and r['held']]
        unused = sum(not r['used'] for r in held)
        tag = pct(unused, len(held)) if held else '—'
        out.append(f'| {name} | {group} | {n} | {cell(used)} | {pct(count, n)} | {tag} |')
    joint = defaultdict(dict)
    for r in values:
        joint[r['id']][r['policy']] = r
    names = [name for name in policy_order if (name, '全体') in grouped]
    common = [ps for ps in joint.values() if all(ps[n]['outcome'] != 'incomplete' for n in names)]
    out += ['', f'共同完赛的 {len(common)} 场：每场瓶数 ' + '／'.join(f'{mean(len(ps[n]["used"]) for ps in common):.3f}（{n}）' for n in names) + '。', '',
            '| 药水 | 战斗类别 | ' + ' | '.join(f'{n}瓶数' for n in policy_order) + ' |', '|---|---|' + '---:|' * len(policy_order)]
    for potion, category in sorted({(p, c) for p, c, _ in detail}):
        out.append(f'| {potion} | {category} | ' + ' | '.join(str(detail[potion, category, n]) if (n, '全体') in grouped else '—' for n in policy_order) + ' |')
    return out


def sampling(round_path):
    stats = defaultdict(list)
    for g in load(round_path / 'sample-plan.json')['groups']:
        rs = [load(round_path / 'sample/metrics' / f'{g["id"]}-r{i}.json') for i in range(8)]
        stats[g['category']].append({'回报': mean(map(score, rs)), '敌方掉血': mean(r['parts']['enemy_loss'] for r in rs),
                                      '净生命扣药': mean(r['parts']['life']['settled']['hp'] - r['parts']['life']['before_room']['hp']
                                                      - r['parts']['life']['potion_cost'] for r in rs)})
    return stats


def report(previous, current, values, historical):
    out = ['# 局内 RL：4B 迭代记录', '',
           '第 0 轮为冻结验证起点；第 1 轮用单卡、等监督量示范；第 2 轮从第 1 轮权重出发，累积两轮入选回合，诚实 MCTS 示范监督量为 RL 的一半（奇数向下取整），读页题取十分之一；四卡续训，截尾关闭。采样 2,000×8、温度 0.7、top_p 0.95；验证温度 0.2。选样回报、门槛及入场配额与第 1 轮一致。', '', pricing_table(), '',
           '## 实测墙钟', '', '| 阶段 | 第 1 轮秒 | 第 2 轮秒 | 第 2 轮短跑外推秒 |', '|---|---:|---:|---:|']
    first = previous / 'round-001'
    stages = [('冻结入场', 'plan-timing.json', 'seconds', '475'), ('采样', 'sample/batch.json', 'seconds', '2,637'),
              ('选样', 'selection/summary.json', 'selection_seconds', '50'), ('准备数据', 'train/training-data.json', 'seconds', '72（单轮数据）'),
              ('续训（含在线验证、存点）', 'train/done.json', 'seconds', '5,580（3,392 步；不含在线验证与存点）'),
              ('验证', 'validation/full/batch.json', 'seconds', '228')]
    for stage, rel, key, est in stages:
        v = [f'{load(p / rel)[key]:,.1f}' if (p / rel).exists() else '—' for p in (first, current)]
        out.append(f'| {stage} | {v[0]} | {v[1]} | {est} |')
    out += ['', '采样及验证不含服务加载；续训墙钟含在线验证和存点。']
    for filename, begin, end, label in [('pipeline.log', '采样服务', '采样', '采样服务启动及加载'),
                                        ('validation-resume.log', '验证服务', '验证', '验证服务启动及加载')]:
        if (current / filename).is_file():
            times = {line.split(' 阶段：', 1)[1]: datetime.fromisoformat(line.split(' ', 1)[0])
                     for line in (current / filename).read_text().splitlines() if ' 阶段：' in line}
            if begin in times and end in times:
                out.append(f'- {label}：{(times[end] - times[begin]).total_seconds():.0f} 秒。')
    out += ['', *comparisons(values), *potion_report(values)]
    if historical:
        out += ['', '## 第 2 轮状态', '', '第 2 轮流水线已启动，验证完成后自动生成四方完整报告。']
        return '\n'.join(out) + '\n'
    out += ['', '## 采样与选样', '', (first / 'selection/report.md').read_text().rstrip(), '', (current / 'selection/report.md').read_text().rstrip(), '',
            '下表以组为单位；两轮入场与世界不同，仅作参考。每项为组均值的均值及五数。', '',
            '| 类别 | 指标 | 第 1 轮 | 第 2 轮 | 第 2−1 轮均值差 |', '|---|---|---|---|---:|']
    one, two = sampling(first), sampling(current)
    for group, cohort in two.items():
        for key in cohort[0]:
            a, b = [r[key] for r in one[group]], [r[key] for r in cohort]
            out.append(f'| {group} | {key} | {cell(a)}（{len(a)} 组） | {cell(b)}（{len(b)} 组） | {mean(b)-mean(a):+.3f} |')
    train = current / 'train'
    meta = load(train / 'training-data.json')
    data = [json.loads(line) for line in (train / 'curve.jsonl').read_text().splitlines()]
    gs = [r['preclip_grad'] for r in data]
    peak = max(data, key=lambda r: r['preclip_grad'])
    out += ['', '## 第 2 轮训练', '',
            f'RL 新／旧监督数：{meta["rl_sources"][0]["supervised"]:,}／{meta["rl_sources"][1]["supervised"]:,}；MCTS {meta["supervised"]["MCTS"]:,}，读页题 {meta["supervised"]["读页题"]:,}。',
            f'{len(data):,} 次更新，裁剪前梯度峰值 {peak["preclip_grad"]:.4g}（第 {peak["step"]:,} 步），>100 共 {sum(g>100 for g in gs)}/{len(gs)}；范数 {cell(gs)}；单步秒数 {cell([r["seconds"] for r in data])}。', '',
            '| 步 | 留出工具 loss | 留出读页 loss | 验证秒 |', '|---:|---:|---:|---:|']
    for row in [{'step': 0} | load(train / 'initial-validation.json'), *data]:
        if 'validation' in row:
            v = row['validation']
            out.append(f'| {row["step"]} | {v["工具"]["loss"]:.6f} | {v["读页"]["loss"]:.6f} | {row["validation_seconds"]:.2f} |')
    out += ['', f'本轮产物：`{current}`；逐场与逐步数据在 `validation/full/`、`report-data/` 和 `train/`。', '']
    return '\n'.join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous', type=Path)
    p.add_argument('current', type=Path)
    p.add_argument('probe', type=Path)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--historical', action='store_true')
    args = p.parse_args()
    output = args.current / 'report-data'
    output.mkdir(exist_ok=True)
    with (output / 'replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        values = validation(args.previous, args.current, args.probe, output, args.historical)
        store_json(output / '配对验证逐场.json', values)
        tmp = args.report.with_suffix('.partial')
        tmp.write_text(report(args.previous, args.current, values, args.historical))
        tmp.replace(args.report)


if __name__ == '__main__':
    main()
