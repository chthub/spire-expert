"""第 8 节的地图核对、两池覆盖与固定验证基线。"""
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from rl.combat.encounters import ACTS
from rl.combat.report import ROLE, damage, data, five, load, outcome, pct
from rl.combat.rl_pools import CATEGORIES


def map_catalog(db):
    lines = ['### 地图池的 80 个遭遇', '', '| 所属幕 | 普通弱（15） | 普通强（41） | 精英（12） | 首领（12） |',
             '|---|---|---|---|---|']
    for act in ACTS.values():
        row = []
        for category in CATEGORIES:
            names = [v['name'].removesuffix('（普通）') for v in db.values()
                     if v['act'] == act and v['category'] == category]
            row.append(f'{len(names)}：' + '、'.join(names))
        lines.append(f'| {act} | ' + ' | '.join(row) + ' |')
    return lines + ['']


def get_pools(root):
    base = root / 'encounters' / 'rl-split'
    val = load(base / 'validation-v1.json')
    train = load(base / 'train-v1.json') or load(base / 'train-candidates.json', {'entries': []})
    return train, val


def train_coverage(lines, train, val, db):
    es = train['entries']
    counts = Counter((e['encounter'], e['character']) for e in es)
    source = Counter(e['kind'] for e in es)
    all_cells = [counts[k, role] for k in db for role in ROLE]
    title = '训练池' if val and train.get('validation_sha256') else '训练池预览（尚未扣除固定验证整局）'
    lines += [f'#### {title}', '',
              f'{len(es):,} 个真实入场；原采集 {source["原采集"]:,}、原补采 {source["原补采"]:,}、原随机选牌 {source["原随机"]:,}、新随机选牌 {source["新随机"]:,}。允许复用工具 SFT 对局，完整来源整局隔离给验证。', '',
              f'验证留出 {train.get("excluded_validation_runs", 0)} 个角色×种子整局，扣除 {train.get("excluded_validation_entries", 0):,} 个训练候选；保留种子排除了 {train.get("reserved_seed_exclusions", 0)} 个入场，固定评测 35 入场已由同一规则排除。', '',
              '| 幕 | 类别 | 入场 | 格数 | 每格入场数五数 | ≥8 | ≥30 |', '|---|---|---:|---:|---|---:|---:|']

    def row(act, label, ns):
        return f'| {act} | {label} | {sum(ns):,} | {len(ns)} | {five(ns)} | {sum(n >= 8 for n in ns)} | {sum(n >= 30 for n in ns)} |'

    lines.append(row('合计', '90 条审计分母', all_cells))
    lines.append(row('合计', '80 个地图遭遇', [counts[k, c] for k, t in db.items() if t['category'] in CATEGORIES for c in ROLE]))
    for act in (*ACTS.values(), '其他'):
        cats = CATEGORIES if act != '其他' else ('事件战斗', '事件抽象基类', '普通强（未入池）')
        for cat in cats:
            ns = [counts[k, c] for k, t in db.items() if t['category'] == cat and (act == '其他' or act == t['act']) for c in ROLE]
            if ns:
                lines.append(row(act, cat, ns))
    lines += ['', '五数包含零样本格。一次真实入场只计一次，同一整局多场同一遭遇分别计。', '',
              '| 不足 8 的遭遇 | 所属幕 | 类别 | 角色与入场数 |', '|---|---|---|---|']
    for k, t in db.items():
        missing = [f'{name} {counts[k, role]}' for role, name in ROLE.items() if counts[k, role] < 8]
        if missing:
            lines.append(f'| {t["name"]} | {t["act"]} | {t["category"]} | ' + '、'.join(missing) + ' |')
    lines += ['', '<details><summary>90 个遭遇的训练入场数（按角色）</summary>', '',
              '| 遭遇 | 合计 | 铁甲战士 | 静默猎手 | 故障机器人 | 储君 | 亡灵契约师 |', '|---|---:|---:|---:|---:|---:|---:|']
    for k, t in db.items():
        ns = [counts[k, role] for role in ROLE]
        lines.append(f'| {t["name"]} | {sum(ns)} | ' + ' | '.join(map(str, ns)) + ' |')
    lines += ['', '</details>', '']


def validation_report(lines, root, val, db):
    lines += ['#### 永久留出的验证池和诚实 MCTS 基线', '']
    if not val:
        lines += ['验证清单正在按整局审计训练来源并复验，复验后才冻结并启动 MCTS。', '']
        return
    entries = val['entries']
    base = root / 'encounters' / 'rl-split'
    out = base / 'mcts'
    battles = data(out)
    keys = {e['key']: e for e in entries}
    counts = Counter((e['encounter'], e['character']) for e in entries)
    wanted = Counter((db[e['encounter']]['act'], db[e['encounter']]['category'], e['character']) for e in entries)
    buckets = defaultdict(list)
    for b in battles:
        entry = keys[b['job']['entry']['key']]
        e = db[entry['encounter']]
        buckets[e['act'], e['category'], entry['character']].append(b)
    asc = Counter(e['ascension'] for e in entries)
    lines += [f'冻结 {len(entries)}/800 个入场（A0／A5／A10：{asc[0]}／{asc[5]}／{asc[10]}）、{len(entries)*2}/1,600 场，按角色×种子永久留出 {len(val["permanent_holdout_runs"])} 局；覆盖 {len(counts)}/400 格，{sum(n == 2 for n in counts.values())}/400 格拿到两个独立整局。', '',
              f'按登记的工具、读页、试采及局外 SFT 训练来源隔离了 {val["training_role_seed_count"]} 个角色×种子对。每个入场的两个种子启动前核验了公开页面与合法动作。基线为 `beliefdraw`、普通／精英每步 1,000 次、首领 4,000 次；已落盘 {len(battles)}/{len(entries)*2} 场。', '']
    if val['missing']:
        missing = defaultdict(list)
        for e in val['missing']:
            missing[e['encounter']].append(f'{ROLE[e["character"]]} {e["count"]}/2')
        lines += ['| 未达 2 个入场的地图遭遇 | 角色与入场数 |', '|---|---|']
        for k, members in missing.items():
            lines.append(f'| {db[k]["name"]} | ' + '、'.join(members) + ' |')
        lines += ['', '这些格的真实独立留出入场不足；未合成填补。', '']
    lines += ['| 幕 | 类别 | 角色 | 已落盘／冻结场数 | 胜率（已完赛） | 阵亡／未完 | 敌方掉血五数 | 零战损（已完赛） |',
              '|---|---|---|---:|---:|---:|---|---:|']
    for act in ACTS.values():
        for cat in CATEGORIES:
            for role, name in ROLE.items():
                key = act, cat, role
                xs = buckets[key]
                done = [x for x in xs if outcome(x) in {'win', 'loss'}]
                wins = sum(outcome(x) == 'win' for x in done)
                lines.append(f'| {act} | {cat} | {name} | {len(xs)}/{2*wanted[key]} | {pct(wins, len(done))} | '
                             f'{len(done)-wins}／{len(xs)-len(done)} | {five(map(damage, done))} | '
                             f'{pct(sum(damage(x) == 0 for x in done), len(done))} |')
    lines.append('')


def status_lines(root, prefix):
    base = root / 'encounters' / 'rl-split'
    regex = {'baseline': r'mcts (\d+)/(\d+) .*?用时 ([.\d]+) 秒', 'directed': r'^(\d+)/(\d+) ',
             'refresh': '', 'report': ''}
    for task, pattern in regex.items():
        pidfile = base / f'{task}.pid'
        if not pidfile.exists():
            continue
        pid = int(pidfile.read_text())
        logfile = base / f'{task}.log'
        stat = Path(f'/proc/{pid}/stat')
        try:
            live = stat.read_text().rsplit(')', 1)[1].split()[0] != 'Z'
        except FileNotFoundError:
            live = False
        state = '运行中' if live else '已退出'
        if live and pattern and logfile.exists():
            hits = re.findall(pattern, logfile.read_text(), re.MULTILINE)
            if hits and task == 'baseline':
                completed, total, elapsed = map(float, hits[-1])
                eta = datetime.now().astimezone() + timedelta(seconds=(total-completed)*elapsed/completed)
                state += f'，按当前吞吐预计 {eta:%m-%d %H:%M %Z} 完成'
            elif hits and task == 'directed':
                completed, total = map(int, hits[-1])
                state += f'，已处理 {completed}/{total} 局'
                if completed >= 8:
                    now = datetime.now().astimezone()
                    elapsed = now.timestamp() - pidfile.stat().st_mtime
                    eta = now + timedelta(seconds=(total-completed)*elapsed/completed)
                    state += f'，按当前吞吐预计 {eta:%m-%d %H:%M %Z} 完成'
        yield f'- `{task}`：PID {pid}；`{prefix}/{logfile.name}`；{state}。'
