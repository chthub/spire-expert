"""按冻结面板汇总第一阶段的训练曲线与检查点评测。"""

from release_config import path as release_path
import argparse
import json
import os
import statistics
from collections import Counter
from pathlib import Path

from datagen.combat_tools.collect import rows
from eval.combat_tools_report import metrics

ROOT = release_path('COMBAT_TOOLS_STAGE1_OUTPUTS_COMBAT_TOOLS_STAGE1', 'outputs/combat-tools/stage1')
BASE = release_path('COMBAT_TOOLS_STAGE1_OUTPUTS_COMBAT_TOOLS_BASELINE_OFF', 'outputs/combat-tools/baseline/off')
ARMS = ('3000', '10000', 'full-e1', 'noqa-e1')
BASELINES = ('baseline-4b-new', 'baseline-27b-new')
DECISIONS = ('10000-final', 'full-25', 'noqa-25', '3000-final', 'full-50', 'noqa-50', 'full-final', 'noqa-final')
NAMES = {'baseline-4b-new': '4B 底座', 'baseline-27b-new': '27B 底座'}
ROOMS = {'monster': '普通', 'elite': '精英', 'boss': '首领'}


def error_group(name):
    for group, words in [('目标', ('目标',)), ('能量／辉星', ('能量', '辉星')), ('牌号', ('牌号', '号牌')),
                         ('格式', ('格式', '参数', '截断', '调用'))]:
        if any(word in name for word in words):
            return group
    return '其他'


def seven(values):
    x = sorted(values)
    return '/'.join(map(str, (x[round(q*(len(x)-1))] for q in (0, .05, .25, .5, .75, .95, 1)))) if x else '—'


def summarize(name, directory):
    result = []
    by_room = {key: [] for key in ROOMS}
    for path in directory.glob('*.jsonl'):
        h, *records, end = rows(path)
        if end['type'] != 'result' or h['room'] not in by_room:
            continue
        c, rounds, plays, errors, _ = metrics(records)
        by_room[h['room']].append((end, c, rounds, plays, errors))
    for room, files in by_room.items():
        if not files:
            continue
        c, e, outcome = Counter(), Counter(), Counter()
        hp, rounds, plays = [], [], []
        for final, counts, cur_rounds, cur_plays, errors in files:
            c.update(counts)
            e.update(errors)
            outcome[final['outcome'] if final['terminal'] else '未完'] += 1
            if 'enemy_loss' in final:
                hp.append(final['enemy_loss'])
            rounds.extend(cur_rounds)
            plays.extend(cur_plays)
        errors = Counter()
        for error, n in e.items():
            errors[error_group(error)] += n
        rate = f'{c["legal"]}/{c["requests"]}（{c["legal"]/c["requests"]:.1%}）' if c['requests'] else '—'
        play = f'{statistics.mean(plays):.2f}' if plays else '—'
        requests = f'{statistics.mean(rounds):.2f}' if rounds else '—'
        result.append(f'| {name} | {ROOMS[room]} | {len(files)} | {outcome["win"]}/{outcome["loss"]}/{outcome["未完"]} | '
                      f'{rate} | {errors["目标"]}/{errors["能量／辉星"]}/{errors["牌号"]}/{errors["格式"]}/{errors["其他"]} | '
                      f'{play} | {requests} | {c["查看"]}/{c["百科"]} | {seven(hp)} |')
    return result


def next_checkpoint(root):
    candidates = []
    for arm in (*ARMS, 'full', 'noqa'):
        preflight = root / arm / 'preflight.json'
        if not preflight.is_file():
            continue
        config = json.loads(preflight.read_text())
        milestones = set(config.get('milestones', ()))
        allowed = milestones | {config['steps']} if 'steps' in config else milestones
        for path in (root / arm).glob('step-[0-9]*'):
            if not (path / 'optimizer.pt').is_file() or not path.name[5:].isdigit():
                continue
            if (root / 'eval' / f'{arm}-{path.name}' / 'done').is_file():
                continue
            step = int(path.name[5:])
            if step in allowed:
                candidates.append((step not in milestones, arm not in ARMS, step, str(path)))
    return min(candidates)[-1] if candidates else ''


def probe_report(root):
    p = root / 'budget-probe.log'
    if not p.exists():
        return []
    records = [json.loads(s) for s in p.read_text().splitlines() if s.startswith('{')]
    if not records:
        return []
    lines = ['## GPU4 吞吐探针', '',
             ('A100 80GB；从全量工具训练文件抽取 1,600 段，沿用相同的 LoRA、分桶和优化步。'
             '三分钟含装载与分词，实际步数见表；token/s 只计完成的同步训练步及其非填充 token。'), '',
             '| token 预算 | 完成步数 | token/s | 峰值已分配 GiB | 峰值已保留 GiB | OOM |',
             '|---:|---:|---:|---:|---:|---|']
    for row in records:
        if 'budget' not in row:
            continue
        pace = f'{row["token_s"]:,.0f}' if row['token_s'] is not None else '—'
        lines.append(f'| {row["budget"]:,} | {row["steps"]} | {pace} | {row["allocated_gib"]:.2f} | '
                     f'{row["reserved_gib"]:.2f} | {"是" if row["oom"] else "否"} |')
    lines.extend(('', ('权重及 CUDA autocast 均为 bf16；4,096 档实测调用 PyTorch SDPA 的 memory-efficient 前向和反向内核。'
                  'Transformer 层未启用梯度检查点；只有监督 token 的分块词表损失重算 logits，以降低峰值。'
                  '未单独测这项重算的吞吐成本。16,384 和 32,768 在首个训练步即 OOM，因此一轮全量档保留 4,096。'), ''))
    return lines


def make(root, output):
    lines = ['# 局内工具训练：4B 第一阶段', '',
             ('从 Qwen3-4B-Instruct-2507 底座分别训练。实战使用 35 入场 × 913／914，关闭思考，温度 0.2，上限 30 次／回合。'
             '4B／27B 底座用新 system 与工具描述各跑同样的 70 场；表格只列新协议底座和指定检查点。MCTS 直接执行，不计工具请求率，也不做读页题。'), '',
             '| 档位 | 工具段 | 读页题 | 每轮 token | 监督 token | 轮数 | 步数 | 学习率 | LoRA | 最长 | 截断 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|']
    for arm in ARMS:
        p = root / arm / 'preflight.json'
        if p.exists():
            d = json.loads(p.read_text())
            lines.append(f'| {arm} | {d["tool_samples"]:,} | {d["qa_samples"]:,} | {d["total_tokens"]:,} | {d["supervised_tokens"]:,} | '
                         f'{d["epochs"]} | {d["steps"]:,} | {d["lr"]} | r{d["lora"]["rank"]}/α{d["lora"]["alpha"]} | {d["longest"]} | {d["truncated"]} |')
    lines.extend(('', ('两档全量从同一底座重新训练一轮，保持学习率 2e-4、预热占总步数 5%。'
                  '只评最终及全量两档 25%／50% 检查点。全量续跑仅对长度超过 4,096 的样本启用层级重算。'), ''))
    snapshot = root / 'restart-confirmation.json'
    if snapshot.is_file():
        status = json.loads(snapshot.read_text())
        lines.extend(('## 一轮全量启动核对', '',
                      f'采样：{status["time"]}。耗时取最近 50 个训练步的中位数，预计完成不计保存开销。', '',
                      '| 档位 | GPU / PID | 已跑 / 总步数 | 秒/步 | 首 20 步 → 近期 20 步加权 loss | 预计完成 | 25% / 50% 步 |',
                      '|---|---|---:|---:|---|---|---|'))
        for arm, d in status['arms'].items():
            a, b = d['milestones']
            lines.append(f'| {arm} | {d["gpu"]} / {d["pid"]} | {d["step"]:,} / {d["total"]:,} | '
                         f'{d["seconds"]:.3f} | {d["first"]:.3f} → {d["last"]:.3f} | {d["eta"]} | {a:,} / {b:,} |')
        lines.append('')
    lines.extend(probe_report(root))
    lines.extend(('', '## 实战', '', ('掉血七数为最小／P05／P25／中位／P75／P95／最大，使用轨迹归因的敌方造成玩家掉血。'
                  '非法分类依次为目标／能量或辉星／牌号／格式／其他。未完成首次评测的检查点不入表。'), '',
                  '| 检查点 | 房型 | 场数 | 胜/亡/未完 | 合法 | 非法分类 | 每次出牌成功张数均值 | 每回合请求均值 | 查看/百科 | 掉血七数 |',
                  '|---|---|---:|---|---|---|---:|---:|---|---|'))
    lines.extend(summarize('MCTS', BASE / 'mcts'))
    quiz = {}
    for name in (*BASELINES, *DECISIONS):
        path = root / 'eval' / name
        label = NAMES.get(name, name)
        done = (path / 'decision.done').is_file()
        if done or name in BASELINES and (path / 'done').is_file():
            lines.extend(summarize(label, path / 'fights'))
        if not done:
            continue
        counts, correct = Counter(), Counter()
        for r in rows(path / 'quiz.jsonl'):
            counts[r['category']] += 1
            correct[r['category']] += bool(r['correct'])
        if sum(counts.values()) != 1600:
            raise ValueError(f'{name} 留出题数不是 1600')
        quiz[label] = {k: f'{correct[k]}/{n}（{correct[k]/n:.1%}）' for k, n in counts.items()}
    lines += ['', '## 留出读页题', '']
    if quiz:
        columns = list(quiz)
        lines += ['| 题型 | ' + ' | '.join(columns) + ' |', '|---|' + '---:|' * len(columns)]
        for k in sorted(set().union(*(x.keys() for x in quiz.values()))):
            lines.append('| ' + k + ' | ' + ' | '.join(quiz[c].get(k, '—') for c in columns) + ' |')
    else:
        lines.append('尚无完成 1,600 题的档位。')
    lines += ['', '[10000-final 目标类非法诊断](局内工具训练_目标错误诊断.md)。', '']
    temp = output.with_suffix(f'.{os.getpid()}.partial')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=Path('log/局内工具训练_4B第一阶段.md'))
    p.add_argument('--next-checkpoint', action='store_true')
    a = p.parse_args()
    if a.next_checkpoint:
        print(next_checkpoint(a.root))
    else:
        make(a.root, a.output)


if __name__ == '__main__':
    main()
