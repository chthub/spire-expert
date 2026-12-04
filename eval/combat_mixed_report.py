"""按落盘曲线、评测和验收结果更新第二阶段报告。"""
import argparse
import fcntl
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from datagen.combat_tools.collect import KEYS, rows
from eval.combat_tools_stage1 import seven, summarize
from scripts.combat_decision_trace import read_entries
from train.sft.combat_mixed_data import KNOWLEDGE, ROOT, V2

REPORT = Path('log/局内混合训练_4B第二阶段.md')
MARKER = '<!-- 自动填表 -->'
NAMES = {'tool': '工具', 'page_qa': '读页', 'knowledge': '知识'}
ROLES = {'Ironclad': '铁甲战士', 'Silent': '静默猎手', 'Defect': '故障机器人', 'Regent': '储君', 'Necrobinder': '亡灵契约师'}


def read_json(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def curve_rows(path):
    if path.is_file():
        with path.open() as f:
            for line in f:
                if line.endswith('\n'):
                    yield json.loads(line)


def ratio(correct, n):
    return f'{correct:,}/{n:,}（{correct/n:.1%}）' if n else '—'


def run_progress(run, arm, spec, now):
    path = run / arm
    history = list(curve_rows(path / 'curve.jsonl'))
    updates = [r for r in history if r.get('loss') is not None and not r.get('fatal')]
    timed = [r['seconds'] for r in updates[-40:]]
    median = statistics.median(timed) if timed else None
    step = updates[-1]['step'] if updates else 0
    vals = [r for r in history if 'validation' in r]
    saves = len([r for r in vals if r['step']])
    extra = statistics.median([r['validation_seconds'] for r in vals if 'validation_seconds' in r] or [50]) + 8
    eta = (now + timedelta(seconds=(spec['updates']-step)*median + (20-saves)*extra)).strftime('%m-%d %H:%M %Z') if median else '—'
    grad = max((r['preclip_grad'] for r in updates), default=0.)
    spikes = [str(r['step']) for r in history if r.get('grad_over_100')]
    loss = '—'
    if updates:
        def average(batch):
            return sum(x['loss']*x['supervised'] for x in batch) / sum(x['supervised'] for x in batch)
        loss = f'{average(updates[:20]):.4f} → {average(updates[-20:]):.4f}'
    pid_path = run / f'train-{arm}.pid'
    pid = pid_path.read_text().strip() if pid_path.is_file() else '—'
    done = (path / 'done').exists()
    warm = '完成' if done else '已过' if step > spec['warmup'] else '未过'
    speed = seven([round(x, 3) for x in timed])
    row = (f'| {arm} | {pid} | {step:,}/{spec["updates"]:,} | {warm} | {speed} | {loss} | '
           f'{grad:.2f} | {"、".join(spikes) or "无"} | {"已落盘" if done else eta} |')
    vrows = [f'| {arm} | {r["step"]:,} | ' + ' | '.join(f'{r["validation"][k]["loss"]:.4f}' for k in NAMES) + ' |' for r in vals]
    return row, vrows


def v2_status():
    acc = read_json(V2 / 'acceptance.json', {})
    summary = read_json(V2 / 'summary.json', {})
    out = ['## 后果题 v2 独立验收', '']
    if not acc or not summary:
        return out + ['尚无独立验收结果。', '']
    out += ['| 题型 | 训练题量 | 留出题量 | 训练覆盖角色×进阶 | 最大单一答案占比 |',
            '|---|---:|---:|---:|---:|']
    for k, n in sorted(acc['train']['后果题'].items()):
        frequencies = list(summary['train']['答案频数'][k].values())
        out.append(f'| {k} | {n:,} | {acc["holdout"]["后果题"].get(k, 0):,} | {len(acc["train"]["角色进阶"][k])}/15 | {ratio(max(frequencies), n)} |')
    short = summary['train']['低于200']
    no_candidate = sum(n == 0 for _, n in short.values())
    out += ['', (f'十二型合计训练 {sum(acc["train"]["后果题"].values()):,} 题、留出 {sum(acc["holdout"]["后果题"].values()):,} 题；'
                 f'分别来自 {acc["train"]["使用整局数"]} 和 {acc["holdout"]["使用整局数"]} 个互斥整局。'),
            (f'结构词至少 200 次：{len(summary["train"]["页中结构词"].keys() | summary["train"]["可用候选词上限"].keys()) - len(short)} 个达标，'
             f'{len(short)} 个不足（其中 {no_candidate} 个无直接考查候选）。'
             '同页上限已核对；M1b 按现有题量训练，不补采。'), '']
    for count in sorted({n for n, _ in short.values()}, reverse=True):
        names = '、'.join(f'「{word}」' for word, (n, _) in sorted(short.items()) if n == count)
        out.append(f'- {count} 题：{names}。')
    return [*out, '']


def complete_scores(path, expected=None):
    data = list(curve_rows(path))
    return data if data and (expected is None or len(data) == expected) else []


def page_scores(run, arms):
    kinds, words = defaultdict(dict), defaultdict(dict)
    val = {r['id']: r for r in rows(V2 / 'holdout.jsonl')} if (V2 / 'acceptance.json').exists() else {}
    for a in arms:
        ev = run / a / 'eval'
        source = ev / 'page.path'
        if not source.exists():
            continue
        n = sum(1 for _ in rows(Path(source.read_text().strip())))
        for r in complete_scores(ev / 'page.jsonl', n):
            k = ('v2' if '/后果/' in r['id'] else 'v1', r['category'])
            group = kinds[k].setdefault(a, [0, 0])
            group[0] += bool(r['correct'])
            group[1] += 1
            for word in val.get(r['id'], {}).get('words', []):
                group = words[word].setdefault(a, [0, 0])
                group[0] += bool(r['correct'])
                group[1] += 1
    return kinds, words


def combat_groups(completed):
    out = []
    if not completed:
        return out
    keys = KEYS.read_text().split()
    entries = read_entries(KEYS.parent / 'entries', keys)
    out += ['### 实战按角色和进阶', '', '| 档 | 角色 | 进阶 | 场数 | 胜/亡/未完 | 零敌方战损 | 掉血七数 |',
            '|---|---|---:|---:|---|---|---|']
    for arm, pairs in completed.items():
        groups = defaultdict(list)
        for header, end in pairs:
            entry = entries[header['entry']][0]
            groups[ROLES[entry['character']], entry['rm']['ascension']].append(end)
        for (role, asc), finals in sorted(groups.items()):
            counts = Counter(x['outcome'] if x['terminal'] else '未完' for x in finals)
            hp = [x['enemy_loss'] for x in finals if 'enemy_loss' in x]
            out.append(f'| {arm} | {role} | A{asc} | {len(finals)} | {counts["win"]}/{counts["loss"]}/{counts["未完"]} | '
                       f'{ratio(hp.count(0), len(hp))} | {seven(hp)} |')
    if {'M1', 'M2'} <= completed.keys():
        def wins(pairs):
            return {(header['entry'], header['world_seed']): end['terminal'] and end['outcome'] == 'win' for header, end in pairs}
        a, b = wins(completed['M1']), wins(completed['M2'])
        assert len(a) == len(b) == 70 and a.keys() == b.keys()
        x = sum(a[key] and not b[key] for key in a)
        y = sum(b[key] and not a[key] for key in a)
        p = min(1, 2 * sum(math.comb(x+y, j) for j in range(min(x,y)+1)) / 2**(x+y))
        out += ['', f'M1 与 M2：仅 M1 胜 {x}/70，仅 M2 胜 {y}/70；双侧精确 McNemar p={p:.3g}（未完按未胜计）。']
    return out


def table_rows(keys, data, arms):
    return ['| ' + ' | '.join([*(key if isinstance(key, tuple) else (key,)),
                              *(ratio(*data[key].get(a, (0, 0))) for a in arms)]) + ' |' for key in keys]


def render(run):
    specs = read_json(run / 'plans.json', {}) | read_json(run / 'plans-M1b.json', {})
    arms = list(specs)
    now = datetime.now().astimezone()
    out = ['## 训练实测', '', f'采样 {now:%m-%d %H:%M:%S %Z}；速度为近 40 次更新的最小/P5/P25/中位/P75/P95/最大（秒），预计完成时间另计验证和存盘。', '',
           '| 档 | PID | 更新／总数 | 预热 | 秒／更新七数 | 训练 loss：前 20／近 20 | 最大裁剪前范数 | >100 或非有限更新 | 预计训练完成 |',
           '|---|---:|---:|---|---|---|---:|---|---|']
    validations = []
    for arm, spec in specs.items():
        row, more = run_progress(run, arm, spec, now)
        out.append(row)
        validations.extend(more)
    out += ['', '### 在线验证', '', '| 档 | 更新 | 工具 loss | 读页 loss | 知识 loss |', '|---|---:|---:|---:|---:|', *validations, '']
    if 'M1b' in specs:
        s = specs['M1b']
        out += ['### M1b 开训计划', '', f'预计训练用时 {math.ceil(s["updates"] * 5.3 / 60 + 20)} 分钟；{s["updates"]:,} 次更新，预热 {s["warmup"]} 次。', '',
                '| 来源 | 样本（原始×轮数） | token | 监督 token | 监督占比 | 截断 |', '|---|---:|---:|---:|---:|---:|']
        for key, z in s['sources'].items():
            out.append(f'| {key} | {z["unique"]:,}×{z["repeats"]} | {z["tokens"]:,} | {z["supervised"]:,} | {z["share"]:.2%} | {z["truncated"]} |')
        out.append('')
    out += v2_status()
    out += ['## 70 场实战', '', '同一 35 个入场 × 世界种子 913／914；关闭思考，温度 0.2，每回合上限 30 次请求。非法分类按目标／能量或辉星／牌号／格式／其他。掉血七数按最小/P5/P25/中位/P75/P95/最大。', '',
            '| 检查点 | 房型 | 场数 | 胜/亡/未完 | 合法 | 非法分类 | 每次出牌成功张数均值 | 每回合请求均值 | 查看/百科 | 掉血七数 |',
            '|---|---|---:|---|---|---|---:|---:|---|---|']
    completed, low = {}, []
    for a in arms:
        ev = run / a / 'eval/fights'
        files = list(ev.glob('*.jsonl'))
        if len(files) == 70 and (ev / 'timing.ndjson').is_file():
            out.extend(summarize(a, ev))
            completed[a] = [(records[0], records[-1]) for records in (list(rows(f)) for f in files)]
            low.append(f'{a} 零敌方战损：{ratio(sum(x.get("enemy_loss") == 0 for _, x in completed[a]), 70)}。')
    out += ['', *low, '', *combat_groups(completed)]
    kinds, words = page_scores(run, arms)
    for name, data, cols in [('v1 留出读页：按题型', {k[1]: v for k, v in kinds.items() if k[0] == 'v1'}, ['题型']),
                             ('v2 留出读页：按题型', {k[1]: v for k, v in kinds.items() if k[0] == 'v2'}, ['题型']),
                             ('v2 留出读页：按结构词', words, ['结构词'])]:
        out += ['', '## ' + name, '', '| ' + ' | '.join(cols + arms) + ' |', '|---' * (len(cols) + len(arms)) + '|',
                *table_rows(sorted(data), data, arms)]
    out += ['', '## 闭卷知识（严格判分）', '', '| 档 | 全库 | 百科新增 |', '|---|---:|---:|']
    new = {r['id'] for r in rows(KNOWLEDGE / 'encyclopedia_exam.jsonl')}
    assert len(new) == 3557
    for a in arms:
        data = complete_scores(run / a / 'eval/knowledge.jsonl', 28151)
        sub = [r for r in data if r['id'] in new]
        out.append(f'| {a} | {ratio(sum(r["correct"] for r in data), len(data))} | {ratio(sum(r["correct"] for r in sub), len(sub))} |')
    out += ['', '第五轮 4B 默认组严格分 89.0%／90.7%（s42／s43，`merged_v6_1` 主指标 23,230 题）；本轮题库 `merged_v8`，不作同题比较。', '',
            '## 内化：GPT 高频查词开放问答', '',
            '按指定报告的 116 份轨迹重建 4,593 次查词；去掉空值，频次并列按词排序。题面只含查询词。用百科关键短句核对，数值与效果对象不能交叉匹配；自动得分是严格字面下限。无完整条目的词保留回答供复核。', '',
            '| 档 | 自动命中／200 | 自动命中／可判 | 待复核 |', '|---|---:|---:|---:|']
    for a in [*arms, 'base']:
        data = complete_scores(run / a / 'eval/internal.jsonl', 200)
        hits = sum(r['correct'] is True for r in data)
        missing = sum(r['correct'] is None for r in data)
        out.append(f'| {a} | {ratio(hits, len(data))} | {ratio(hits, len(data)-missing)} | {missing if data else "—"} |')
    return '\n'.join(out) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=REPORT)
    a = p.parse_args()
    with (a.root / 'report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        head = a.output.read_text().split(MARKER)[0]
        tmp = a.output.with_suffix('.partial')
        tmp.write_text(head + MARKER + '\n\n' + render(a.root))
        tmp.replace(a.output)


if __name__ == '__main__':
    main()
