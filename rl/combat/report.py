"""从原子落盘的结果生成报告；未齐的组与缺失明确留账。"""
import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from rl.combat.coverage import DB, aggregations, card_key, catalog, norm
from rl.combat.pool import ROOMS
from rl.combat.sample import CONCURRENCIES, TEMPS, K

ROLE = {'Ironclad': '铁甲战士', 'Silent': '静默猎手', 'Defect': '故障机器人', 'Regent': '储君', 'Necrobinder': '亡灵契约师'}
ROOM = dict(zip(ROOMS, ('普通', '精英', '首领'), strict=True))
KINDS = {'cards': '牌', 'played': '出牌', 'relics': '遗物', 'potions': '药水', 'monsters': '敌人', 'encounters': '遭遇'}
CARD_GROUP = {k.lower(): v for k, v in ROLE.items()} | {'colorless': '无色', 'curse': '诅咒', 'status': '状态',
             'event': '事件／先古', 'quest': '任务', 'token': '战斗生成'}


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def data(root):
    return [load(p) for p in sorted((root / 'metrics').glob('*.json'))]


def five(xs, places=1):
    xs = list(xs)
    if not xs:
        return '—'
    return '／'.join(f'{x:.{places}f}' for x in np.quantile(xs, [0, .25, .5, .75, 1]))


def pct(a, b):
    return f'{a}/{b}（{a/b:.1%}）' if b else '—'


def pair_q(xs):
    return f'{np.quantile(xs, .50):.1f}／{np.quantile(xs, .95):.1f}' if len(xs) else '—'


def outcome(x):
    return x['result']['outcome'] or 'incomplete'


def damage(x):
    return x['result']['enemy_loss']


def entry_of(x):
    return x['job']['entry']


def model_groups(rows):
    buckets = defaultdict(list)
    for x in rows:
        b = x['job']
        buckets[b['entry']['key'], b['world_seed'], b['temperature']].append(x)
    full = {}
    for k, g in buckets.items():
        if {r['job']['rep'] for r in g} == set(range(K)) and len(g) == K and all(outcome(x) != 'incomplete' for x in g):
            full[k] = g
    return buckets, full


def variance(a):
    """两层平衡嵌套随机效应：入场、入场内世界、世界内策略。"""
    y = np.asarray(a, dtype=float)
    n, w, k = y.shape
    world = y.mean(axis=2)
    entry = world.mean(axis=1)
    within_ms = ((y - world[..., None]) ** 2).sum() / (n * w * (k - 1))
    world_ms = k * ((world - entry[:, None]) ** 2).sum() / (n * (w - 1))
    entry_ms = w * k * ((entry - entry.mean()) ** 2).sum() / (n - 1)
    raw = [(entry_ms - world_ms)/(w*k), (world_ms - within_ms)/k, within_ms]
    clipped = np.maximum(0, raw)
    return raw, clipped / clipped.sum() if clipped.sum() else None


def group_table(lines, rows, temps, planned):
    buckets, full = model_groups(rows)
    lines += ['| 房型 | 温度 | 已落盘／目标场 | 完整 K 组 | 战损极差 | 战损标准差 | 胜负不一致 | 均值－最低战损 | 首回合不同序列 | 整场不同序列 | 合法请求 | 每回合请求五数（均值） | 胜／亡／未完 |',
              '|---|---:|---:|---:|---|---|---|---|---|---|---|---|---|']
    for room in ROOMS:
        for temp in temps:
            xs = [x for x in rows if entry_of(x)['room'] == room and x['job']['temperature'] == temp]
            gs = [g for key, g in full.items() if key[2] == temp and entry_of(g[0])['room'] == room]
            ds = [[damage(x) for x in g] for g in gs]
            counts = Counter(map(outcome, xs))
            req = [r[0] for x in xs for r in x['per_round']]
            mixed = sum({outcome(x) for x in g} == {'win', 'loss'} for g in gs)
            requests = f'{five(req)} ({mean(req):.2f})' if req else '—'
            lines.append(f'| {ROOM[room]} | {temp:.1f} | {len(xs)}/{planned[room]*2*K} | {len(gs)} | '
                         f'{five(max(d)-min(d) for d in ds)} | {five(stdev(d) for d in ds)} | {pct(mixed, len(gs))} | '
                         f'{five(mean(d)-min(d) for d in ds)} | {five(len({x["first_seq"] for x in g}) for g in gs)} | '
                         f'{five(len({x["all_seq"] for x in g}) for g in gs)} | {pct(sum(x["legal"] for x in xs), sum(req))} | '
                         f'{requests} | {counts["win"]}/{counts["loss"]}/{counts["incomplete"]} |')
    lines += ['', f'未形成完整 K 组的已落盘组：{len(buckets)-len(full)}/{len(buckets)}；只在完整组统计战损与序列，合法率和请求数含已落盘的未完场。', '']
    return full


def variance_table(lines, full):
    lines += ['| 范围 | 温度 | 双世界齐全入场 | 入场间 | 世界间 | 策略采样 |', '|---|---:|---:|---:|---:|---:|']
    for room in (None, *ROOMS):
        for temp in TEMPS:
            by_entry = defaultdict(list)
            for (key, _, t), g in full.items():
                if t == temp and (room is None or entry_of(g[0])['room'] == room):
                    by_entry[key].append([damage(x) for x in g])
            matrix = [x for x in by_entry.values() if len(x) == 2]
            cells = ['—'] * 3
            if len(matrix) >= 2:
                raw, shares = variance(matrix)
                cells = [f'{v:.2f}；{s:.1%}' for v, s in zip(raw, shares, strict=True)] if shares is not None else ['0；—'] * 3
            lines.append(f'| {ROOM.get(room, "合计")} | {temp:.1f} | {len(matrix)} | ' + ' | '.join(cells) + ' |')
    lines += ['', '方差为平衡嵌套均方估计；保留有符号的估计，负分量按零计入占比。入场同一温度必须两个世界均有 8 条完赛。', '']


def exact_mcnemar(model_only, teacher_only):
    n = model_only + teacher_only
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(model_only, teacher_only) + 1)) / (2 ** n))


def paired(lines, full, mcts, temp, by_role=True):
    lines += ['| 角色 | 房型 | 配对组 | 模型均值－老师战损 | 最低战损轨迹－老师战损 | 八条的胜负对照① | 最低战损轨迹胜负对照① |',
              '|---|---|---:|---|---|---|---|']
    teacher = {(entry_of(x)['key'], x['job']['world_seed']): x for x in mcts if outcome(x) != 'incomplete'}
    for role in (ROLE if by_role else [None]):
        for room in ROOMS:
            a, b = [], []
            wins, best_wins = Counter(), Counter()
            for (key, world, t), g in full.items():
                info = entry_of(g[0])
                m = teacher.get((key, world))
                if t != temp or m is None or info['room'] != room or (role is not None and info['character'] != role):
                    continue
                best = min(g, key=lambda x: (damage(x), outcome(x) != 'win', x['job']['rep']))
                a.append(mean(map(damage, g)) - damage(m))
                b.append(damage(best) - damage(m))
                wins.update((outcome(x) == 'win', outcome(m) == 'win') for x in g)
                best_wins[outcome(best) == 'win', outcome(m) == 'win'] += 1
            def vals(c):
                return '／'.join(str(c[v]) for v in [(True, True), (True, False), (False, True), (False, False)])
            lines.append(f'| {ROLE.get(role, "合计")} | {ROOM[room]} | {len(a)} | {five(a)} | {five(b)} | {vals(wins)} | {vals(best_wins)} |')
    lines += ['', '① 双方都胜／仅模型胜／仅老师胜／双方都亡；最低战损并列时优先胜局，再取最小重复编号。', '']
    runs = {}
    for (key, world, t), g in sorted(full.items()):
        e = entry_of(g[0])
        m = teacher.get((key, world))
        if t == temp and world == e['worlds'][0] and m is not None:
            just_one = next(x for x in g if x['job']['rep'] == 0)
            runs.setdefault((e['character'], e['run_seed']), (outcome(just_one) == 'win', outcome(m) == 'win'))
    if runs:
        counts = Counter(runs.values())
        a, b = counts[True, False], counts[False, True]
        lines += [(f'独立整局的胜负核对：每个角色×整局种子取当前已配对中编号最小的入场、第一世界、模型第 0 条。'
                   f'共 {len(runs)} 对，模型独胜 {a} 对、老师独胜 {b} 对，双侧精确 McNemar p={exact_mcnemar(a,b):.4g}（阈值 0.01）。'), '']


def coverage_table(lines, scopes, db):
    zero_lists = []
    lines += ['| 样本 | 类别 | 分母 | 从未出现 | 少于 5 场（含零） | 总出现次数 | 出现次数五数（含零） |',
              '|---|---|---:|---:|---:|---:|---|']
    for name, inv in scopes:
        if not inv:
            continue
        for kind, label in KINDS.items():
            if kind not in inv:
                continue
            baseline = db['cards' if kind == 'played' else kind]
            groups = defaultdict(dict)
            for key, val in baseline.items():
                if kind in ('cards', 'played'):
                    group = CARD_GROUP[val[1]] + ('·升级' if key.endswith('+') else '·未升级')
                else:
                    group = label
                groups[group][key] = val[0]
            typed = inv[kind]
            incid, occur = typed['incidence'], typed['occurrences']
            for group, terms in groups.items():
                counts = [occur.get(k, 0) for k in terms]
                missing = sorted(n for k, n in terms.items() if not incid.get(k))
                if missing:
                    zero_lists.append((name, (label + '·' if kind == 'played' else '') + group, missing))
                lines.append(f'| {name} | {group if kind != "played" else label+"·"+group} | {len(terms)} | {len(missing)} | '
                             f'{sum(incid.get(k, 0) < 5 for k in terms)} | {sum(counts)} | {five(counts)} |')
    lines += ['', '<details><summary>从未出现的名称清单</summary>', '']
    for name, group, names in zero_lists:
        lines.append(f'- {name}／{group}（{len(names)}）：' + '、'.join(names) + '。')
    lines += ['', '</details>', '']


def ranks(lines, scopes, db):
    lines += ['| 样本 | 角色 | 本角色可获得牌版本数 | 前 10% 份额 | 出现最多 15 张 | 出现最少 15 张（含零） |',
              '|---|---|---:|---:|---|---|']
    for name, inv in scopes:
        if not inv:
            continue
        for role, label in ROLE.items():
            cs = inv['cards'].get(f'role:{role.lower()}', {})
            vals = [(cs.get(k, 0), v[0]) for k, v in db['cards'].items()
                    if v[1] in (role.lower(), 'colorless')]
            hi, lo = sorted(vals, key=lambda x: (-x[0], x[1])), sorted(vals)
            fmt = lambda seq: '、'.join(f'{t}({n})' for n, t in seq[:15])
            lines.append(f'| {name} | {label} | {len(vals)} | {pct(sum(x[0] for x in hi[:math.ceil(len(vals)/10)]), sum(x[0] for x in vals))} '
                         f'| {fmt(hi)} | {fmt(lo)} |')
    lines.append('')


def mechanism(lines, inventories):
    terms = load(DB / 'cards.json')
    patterns = {'施加中毒': r'(?:给予|施加|赋予|获得)[^。\n]{0,20}中毒',
                '生成充能球': r'生成[^。\n]{0,28}(充能球|闪电|冰霜|黑暗|等离子)',
                '消耗牌': r'消耗', '抽牌': r'抽\s*\d*\s*张牌', '生成辉星': r'获得[^。\n]{0,20}辉星'}
    lines += ['| 样本 | 机制 | 每牌组张数五数 | 至少两张同机制 | 至少两种不同名的同机制牌 |', '|---|---|---|---|---|']
    for name, inv in inventories:
        for label, regex in patterns.items():
            matching = {norm(r['id']) for r in terms if re.search(regex, r['desc']['zhs'].get('base') or '')}
            decks = [[card_key(k).rstrip('+') for k in x['cards']] for x in inv]
            members = [[k for k in deck if k in matching] for deck in decks]
            lines.append(f'| {name} | {label} | {five(map(len, members))} | '
                         f'{pct(sum(len(x)>=2 for x in members), len(members))} | {pct(sum(len(set(x))>=2 for x in members), len(members))} |')
    lines += ['', '按官方基础牌描述关键词粗计；同名升级与未升级视为同一种牌。该表测共现，不评价配合强弱。', '']


def throughput(lines, root):
    lines += ['| 并发 | 完赛／落盘 | 墙钟秒 | 完赛／小时 | 完赛回合／小时 | 延迟 P50／P95（毫秒） | 每回合输入 token 五数 | 每回合输出 token 五数 | 单卡／四卡估算（小时） |',
              '|---:|---:|---:|---:|---:|---|---|---|---|']
    rates = {}
    for n in CONCURRENCIES:
        out = root / f'bench-{n}'
        b = load(out / 'batch.json')
        xs = data(out)
        complete = [x for x in xs if outcome(x) != 'incomplete']
        if not b:
            lines.append(f'| {n} | {len(complete)}/{len(xs)} | — | — | — | — | — | — | — |')
            continue
        elapsed = b['seconds']
        r = len(complete) * 3600 / elapsed
        rates[n] = r
        turns = [rr for x in xs if not x['missing_usage'] for rr in x['per_round']]
        hours = f'{16000/r:.2f}／{4000/r:.2f}' if r else '—'
        lines.append(f'| {n} | {len(complete)}/{len(xs)} | {elapsed:.1f} | {r:.0f} | '
                     f'{sum(x["result"]["rounds"] for x in complete)*3600/elapsed:.0f} | '
                     f'{pair_q([v for x in xs for v in x["latency_ms"]])} | {five(rr[1] for rr in turns)} | '
                     f'{five(rr[2] for rr in turns)} | {hours} |')
    if rates:
        best = max(rates, key=rates.get)
        lines += ['', f'结论：已完成档位中，并发 {best} 的完赛吞吐最高，为 {rates[best]:.0f} 场／小时。', '']
    lines += ['同一 240 场面板、温度 0.2；计入队列和收尾，不计模型启动及预热。延迟包括模板转 token 与生成两个本地请求；token 为服务端 usage，逐回合加总。四卡按独立副本线性外推，未实测。并发 128 有一场在第 5 回合收到生成端拒绝：前一次输入为 15,340 token，后一次报 `BadRequestError`，该场记未完。', '']
    return rates


def teacher_table(lines, datasets):
    lines += ['| 来源 | 房型 | 胜／亡／未完 | 战损五数 | 零战损胜局 | 双世界均零战损且胜 | 双世界均亡 |',
              '|---|---|---:|---|---:|---:|---:|']
    for name, xs in datasets:
        for room in ROOMS:
            rs = [x for x in xs if entry_of(x)['room'] == room]
            counts = Counter(map(outcome, rs))
            per = defaultdict(list)
            complete = [x for x in rs if outcome(x) != 'incomplete']
            for x in complete:
                per[entry_of(x)['key']].append(x)
            blocks = [g for g in per.values() if len(g) == 2]
            zero = lambda x: outcome(x) == 'win' and damage(x) == 0
            lines.append(f'| {name} | {ROOM[room]} | {counts["win"]}/{counts["loss"]}/{counts["incomplete"]} | '
                         f'{five(map(damage, complete))} | {pct(sum(map(zero, complete)), len(complete))} | '
                         f'{pct(sum(all(map(zero, g)) for g in blocks), len(blocks))} | '
                         f'{pct(sum(all(outcome(x)=="loss" for x in g) for g in blocks), len(blocks))} |')
    lines += ['', '双世界均亡是两次实测，不能据此判定所有世界必死。', '']


def eta(lines, root, model_n, mcts_n, rates):
    lines += ['## 运行与续跑', '', '| 批次 | PID | 日志（相对探针目录） | 当前／预计完成 |', '|---|---:|---|---|']
    now = datetime.now().astimezone()
    for name in ('pool', 'supplement', 'mcts', 'gpu', 'branch', 'coverage', 'implant', 'random_runs', 'source-A', 'source-B', 'gpu-sources', 'report'):
        pid_file, log = root / f'{name}.pid', root / f'{name}.log'
        if not pid_file.exists():
            continue
        pid = int(pid_file.read_text())
        state = Path(f'/proc/{pid}/stat')
        try:
            live = state.exists() and state.read_text().rsplit(')', 1)[-1].split()[0] != 'Z'
        except FileNotFoundError:
            live = False
        status = '运行中' if live else '进程已退出'
        seconds = None
        if name == 'mcts' and mcts_n < 600 and live:
            log_text = log.read_text()
            progress = re.findall(r'mcts (\d+)/600 .*?用时 ([.\d]+) 秒', log_text)
            if progress:
                n, elapsed = map(float, progress[-1])
                seconds = (600-mcts_n)*elapsed/n
        elif name == 'gpu' and rates and live:
            seconds = (14400-model_n)*3600/rates.get(128, max(rates.values()))
        elif name == 'gpu-sources' and live:
            landed = sum(1 for k in ('A', 'B') for _ in (root / f'source-{k}' / 'source' / 'metrics').glob('*.json'))
            status += f'；已落盘 {landed}/3,200'
            # 缓存续跑的进度行不用于速度外推，只看实际新打的轮次。
            progress = re.findall(r"source (\d+)/1600 \{'ok': \d+[^\n]*?用时 ([.\d]+) 秒", log.read_text()) if log.exists() else []
            if progress:
                n, elapsed = map(float, progress[-1])
                seconds = (3200-landed)*elapsed/n
        if seconds is not None:
            status += f'；约 {(now+timedelta(seconds=seconds)).strftime("%m-%d %H:%M %Z")}（按当前吞吐）'
        lines.append(f'| {name} | {pid} | `{log.name}` | {status} |')
    lines += ['', '主批按场续跑：`setsid nohup bash rl/combat/run_probe.sh gpu </dev/null >>outputs/combat-rl/probe/gpu.log 2>&1 &`；CPU 对照将 `gpu` 换为 `mcts`。报告可用 `uv run --no-sync python -m rl.combat.report outputs/combat-rl/probe log/局内RL开训前测量.md` 刷新。', '']


def report(root):
    from rl.combat.summary import ISSUE_PROPOSALS, summarize

    pool = load(root / 'pool.json', {'entries': []})
    entries = pool['entries']
    model, mcts = data(root / 'model'), data(root / 'mcts')
    lines = ['# 局内 RL 开训前测量', '',
             f'数据更新：{datetime.now().astimezone().isoformat(timespec="seconds")}。本表只统计已落盘轨迹；主批模型 {len(model):,}/14,400 场，配对老师 {len(mcts):,}/600 场。', '',
             '模型固定 `stable-B-final`、关闭思考、每回合最多 30 次请求、`top_p=0.95`。战损为战斗账本中敌方造成的实际生命损失，不含自伤；五数均按最小／P25／中位／P75／最大。', '',
             '## 1. 入场池', '', '| 角色 | 普通 | 精英 | 首领 | A0／A5／A10 |', '|---|---:|---:|---:|---:|']
    for char, role in ROLE.items():
        group = [x for x in entries if x['character'] == char]
        rooms, asc = Counter(x['room'] for x in group), Counter(x['ascension'] for x in group)
        lines.append(f'| {role} | {rooms["monster"]} | {rooms["elite"]} | {rooms["boss"]} | {asc[0]}／{asc[5]}／{asc[10]} |')
    extra = sum('supplement/' in x['source'] for x in entries)
    lines += ['', f'结论：{len(entries)} 个入场各核验两个世界的公开页面和合法动作；原采集 {len(entries)-extra} 个，新种子补采 {extra} 个。', '',
              f'隔离按角色×整局种子：排除训练行的 {pool.get("training_role_seed_pairs",0)} 对、冻结面板来源的 {pool.get("evaluation_role_seed_pairs",0)} 对（含 70 场使用的 35 入场），保留种子 0–19、913／914 均不参与。原轨迹哈希及公开入场指纹见 `pool.json`。', '',
              '## 2. 同世界组内差异', '']
    full = group_table(lines, model, TEMPS, dict.fromkeys(ROOMS, 100))
    lines += ['合法指工具协议正确且停点不为非法；合法前缀遇到非法后缀仍算该请求非法。序列是按回合分段的已提交原子动作，非法调用和只读查询不增加序列。', '']
    variance_table(lines, full)
    lines += [f'结论：已落盘 {len(full)}/1,800 个完整组；各温度结果见表。', '', '## 3. 与诚实 MCTS 的配对差', '',
              '`beliefdraw`，普通／精英每步 1,000 次、首领 4,000 次，`c_puct=1.0, leaf_playouts=4`，配同一入场和世界。', '']
    paired(lines, full, mcts, .2)
    lines += [f'结论：取得 {len(mcts)}/600 场老师轨迹，只有老师完赛且模型八条均完赛才计入配对差。', '', '## 4. 单卡吞吐', '']
    rates = throughput(lines, root)
    lines += ['## 5. 回合级分叉', '']
    branch = load(root / 'branch' / 'results.json', [])
    lines += ['| 核对 | 成功／状态数 | 保存毫秒五数 | 冷进程恢复毫秒五数 | 重抽追加毫秒五数 |', '|---|---:|---|---|---|',
              (f'| 同世界重放，逐字节一致 | {sum(r["same_bytes"] for r in branch)}/{len(branch)} | '
               f'{five(r["save_ns"]/1e6 for r in branch)} | {five(r["restore_ns"]/1e6 for r in branch)} | — |'),
              (f'| 只重抽隐藏信息，开场字节不变且后续改变 | {sum(r["visible_equal"] and r["different_suffix"] for r in branch)}/{len(branch)} | '
               f'{five(r["save_ns"]/1e6 for r in branch)} | {five(r["restore_ns"]/1e6 for r in branch)} | {five(r["resample_ns"]/1e6 for r in branch)} |'), '',
              '结论：回合检查点可保存为入场引用和公开工具前缀；恢复耗时包含从整局源轨迹重建入场。', '',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/lib.rs:981`：`belief_view(seed)` 保留明牌和已知牌位，重置隐藏随机流并推迟未知抽牌。',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-core/src/blindfold.rs:159`：诚实 MCTS 同款根转换。',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/run_manager.rs:1244`：将内存中已遮蔽的战斗装回现有整局；harness 保留公开战斗历史。', '', '## 6. 覆盖度', '']
    cv = load(root / 'coverage' / 'summary.json', {})
    db = catalog()
    if cv and cv['scopes']['collected']['N']:
        scopes = [('工具训练', 'training'), ('全部原采集', 'collected'), ('300 入场池', 'pool')]
        inv = [(name, cv['scopes'][k]['items']) for name, k in scopes]
        lines += ['样本量（按唯一战斗入场）：' + '；'.join(f'{name} {cv["scopes"][k]["N"]:,}' for name, k in scopes) + '。', '',
                  '同一牌组多份计多次；不足五场按含实体的独立入场数计。战斗生成牌与状态单列，事件／先古、任务单列。只有数据库有升级面的牌列升级版。实际出牌只计监督位置及工具回包确认已执行的卡，生成牌也可入此列。', '']
        coverage_table(lines, inv, db)
        tr = inv[0][1]
        unseen = {k for k in tr['cards']['incidence'] if k in db['cards'] and not tr['played']['incidence'].get(k)}
        lines += [f'结论：工具训练牌组中 {len(unseen)} 个牌版本在监督回包里从未被实际打出。', '',
                  '牌组里但从未被打出：' + '、'.join(sorted(db['cards'][k][0] for k in unseen)) + '。', '',
                  f'普查缺失：源文件 {len(cv["failures"])}；训练入场 {len(cv["missing_training"])}；300 池 {len(cv["missing_pool"])}。出牌声明 {cv["play_audit"].get("declared",0):,} 张；回包计数不匹配而排除 {cv["play_audit"].get("discarded_plays",0):,} 张；无法映射官方牌名 {sum(cv["unmapped_plays"].values()):,} 张。', '']
        ranks(lines, inv, db)
    else:
        lines += ['覆盖度正在逐局复验；未完成的条目不计作缺失。', '']
    implants = load(root / 'implant.json', [])
    lines += ['### 定向植入', '', '| 角色 | 加牌 | 替换 | 加牌：升级版 | 替换：升级版 |', '|---|---|---|---|---|']
    for char, name in ROLE.items():
        g = [r for r in implants if r['role'] == char]
        plus = [r for r in g if r.get('card', '').endswith('+')]
        lines.append(f'| {name} | ' + ' | '.join(pct(sum(x.get(m,{}).get('success', False) for x in sample), len(sample))
                     for sample in (g, plus) for m in ('add', 'replace')) + ' |')
    lines += ['', '成功要求：进入同一房间的战斗，非牌组状态一致，目标牌确实在战斗牌堆且升级标志正确，其余主牌组次序与附魔一致。', '',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/run_manager.rs:1536、1560、1583`：整局主牌组可加牌、标记升级、删首张匹配牌；必须在进房动作前改，已经生成的战斗不随之更新。',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/run_manager.rs:1278`：可批量设置主牌组和升级等级。', '', '## 7. 入场来源对比', '']
    source_sections(lines, root, entries, model, mcts, cv, db)
    encounters = root / 'encounters' / 'section-8.md'
    if encounters.exists():
        lines += [encounters.read_text(), '']
    lines += ISSUE_PROPOSALS
    eta(lines, root, len(model), len(mcts), rates)
    lines[2:2] = summarize(root, entries, full, mcts, rates, branch, cv, implants)
    return '\n'.join(lines) + '\n'


def source_sections(lines, root, entries, model, mcts, cv, db):
    lines += ['A 在真实进房动作前整组换牌，复用原入场的两个世界。牌库为角色卡与无色常规掉落牌：按普通战的基础稀有度概率抽样（进阶 7 起用资源稀缺档），同稀有度内等权；升级比例从同角色最近楼层的 10 个真实入场中抽一个；没有一个跨普通奖励、商店与事件的通用发牌概率。', '',
              'B 用相同整局采集器；保留 PPO 的局外动作类别，牌奖（含跳过）、商店买牌、删牌与升级在对应合法候选内均匀抽取。B 的两个世界独立于 PPO 和 A。比较面板为每角色普通／精英／首领 8／6／6。', '',
              '| 来源 | 普通／精英／首领入场 | 已见牌版本 | 相比工具训练新增 | 相比全部原采集新增 |', '|---|---|---:|---:|---:|']
    scopes = cv.get('scopes', {})
    seen = {k: set(scopes.get(k, {}).get('items', {}).get('cards', {}).get('incidence', {})) & db['cards'].keys()
            for k in ('training', 'collected')}
    invs, c_scopes, teacher_sets, suites, names_new = [], [], [], [], []
    pools = {k: load(root / f'source-{k}' / 'pool.json', {'entries': []})['entries'] for k in ('A', 'B')}
    a_keys = {x['original_key'] for x in pools['A']}
    base = [x for x in entries if x['key'] in a_keys]
    cached = {e['source']: load(root / 'coverage' / 'entries' / (Path(e['source']).stem + '.json'), {}) for e in base}
    ppo_inv = {e['key']: cached[e['source']].get('entries', {}).get(str(e['fight'])) for e in base}
    for k, name in [('PPO', 'PPO（A 的配对入场）'), ('A', 'A 随机构建'), ('B', 'B 随机选牌整局')]:
        out = root / f'source-{k}'
        ps = base if k == 'PPO' else pools[k]
        inv = ppo_inv if k == 'PPO' else load(out / 'inventory.json', {})
        groups = Counter(x['room'] for x in ps)
        values = [v for v in inv.values() if v]
        counts = aggregations(values)
        hits = set(counts.get('cards', {}).get('incidence', {})) & db['cards'].keys()
        added = [str(len(hits-s)) if s and values else '—' for s in seen.values()]
        lines.append(f'| {name} | {groups["monster"]}／{groups["elite"]}／{groups["boss"]} | {len(hits) if values else "—"} | {added[0]} | {added[1]} |')
        if k != 'PPO' and seen['training'] and values:
            names_new.append((name, ', '.join(sorted(db['cards'][x][0] for x in hits-seen['training'])) or '无'))
        invs.append((name, values))
        c_scopes.append((name, counts))
        keys = {x['key'] for x in ps}
        teacher = [x for x in mcts if entry_of(x)['key'] in keys] if k == 'PPO' else data(out / 'mcts')
        sampled = [x for x in model if entry_of(x)['key'] in keys and x['job']['temperature'] == .7] if k == 'PPO' else data(out / 'source')
        teacher_sets.append((name, teacher))
        suites.append((name, teacher, sampled))
    lines.append('')
    lines.extend(f'- {name} 相比工具训练新增：{cards}。' for name, cards in names_new)
    lines.append('')
    coverage_table(lines, c_scopes, db)
    mechanism(lines, invs)
    teacher_table(lines, teacher_sets)
    for name, teacher, sampled in suites:
        lines += [f'### {name}：温度 0.7', '']
        full = group_table(lines, sampled, [.7], dict(zip(ROOMS, (40, 30, 30), strict=True)))
        paired(lines, full, teacher, .7, by_role=False)
    lines += ['结论：按表中实际入组和完赛数比较覆盖及难度；成对出现的机制只按牌面描述统计。', '']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('report', type=Path)
    p.add_argument('--watch', action='store_true')
    args = p.parse_args()
    while True:
        tmp = args.root / f'report-{os.getpid()}.tmp'
        tmp.write_text(report(args.root), encoding='utf-8')
        tmp.replace(args.report)
        done = (args.root / 'sources.done').exists() and (args.root / 'mcts' / 'batch.json').exists()
        if not args.watch or done:
            break
        time.sleep(180)


if __name__ == '__main__':
    main()
