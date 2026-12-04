"""只取组内领先轨迹；复用工具 SFT 的对话结构、分词和监督掩码。"""
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from multiprocessing import get_context
from statistics import mean, pstdev
from time import monotonic
from typing import Any

from datagen.combat_tools.examples import audit_page, interaction
from rl.combat.iteration_plan import load
from rl.combat.iteration_rollout import K
from rl.combat.iteration_score import outcome, pick
from rl.combat.pool import store, wire
from rl.combat.report import five, pct
from scripts.combat_turn_preview import INVALID
from train.sft.combat_tools_train import BASE, encode_row, init_encoder

MAX_CONTEXT = 16384


def supervised(vector):
    return sum(vector['completion_mask'][1:])


def dialogues(records, trace_id):
    for segment, requests in groupby(records, key=lambda r: r['segment']):
        calls = list(requests)
        messages = calls[0]['messages'][:2]
        tools = calls[0]['tools']
        indices = []
        for r in calls:
            # 没有工具结构的回复不执行动作，也不进入工具 SFT 对话。
            if not r.get('call'):
                if r.get('applied'):
                    raise ValueError('没有工具调用却执行了动作')
                continue
            if not r.get('protocol_error') and not r.get('model_error') and r['stop'] != INVALID:
                indices.append(len(messages))
            # 非法调用可能已执行合法前缀；保留工具回包上下文，不监督该调用。
            interaction(messages, r['call'], r['return'])
        if not indices:
            continue
        for m in messages:
            if 'content' in m:
                audit_page(m['content'])
        row: dict[str, Any] = {'id': f'{trace_id}/{segment}', 'split': 'train', 'kind': 'rl', 'messages': messages,
                               'tools': tools, 'supervise': indices}
        yield row


def prepare_trace(task):
    path, ident = task
    with gzip.open(path, 'rt') as stream:
        requests = [r for line in stream if (r := json.loads(line))['type'] == 'request']
    rows = []
    for r in dialogues(requests, ident):
        vec = encode_row(r)
        if len(vec['input_ids']) > MAX_CONTEXT:
            # 最后一个受监督调用之后的回包不参与任何预测；只省略这段尾部。
            r['messages'] = r['messages'][:r['supervise'][-1] + 1]
            vec = encode_row(r)
            if len(vec['input_ids']) > MAX_CONTEXT:
                raise ValueError(f'{r["id"]} 超过工具 SFT 窗口；不能截断监督序列')
        rows.append((r, supervised(vec)))
    return rows


def select(args):
    started = monotonic()
    directory = args.root / args.round
    plan = load(directory / 'sample-plan.json')
    if (plan['size'] == 200) != args.smoke:
        raise ValueError('冒烟和正式轮次不能混用')
    sampled = directory / 'sample'
    picked, by_cat, stats, sources, status = [], defaultdict(list), Counter(), Counter(), Counter()
    first, damage_sd, all_rounds, battle_seconds = [], [], [], []
    comparison = Counter()

    for g in plan['groups']:
        runs = [load(sampled / 'metrics' / f'{g["id"]}-r{i}.json') for i in range(K)]
        if any(r['retryable'] or r['job']['group'] != g['id'] or r['job']['entry'] != g['entry'] for r in runs):
            raise ValueError('组采样未齐或不匹配')
        sources[g['source'], g['category']] += 1
        first.append(len({r['first_seq'] for r in runs}))
        losses = [r['parts']['enemy_loss'] for r in runs]
        damage_sd.append(pstdev(losses))
        stats.update(legal=sum(r['legal'] for r in runs), requests=sum(r['result']['requests'] for r in runs),
                     caps=sum(r['parts']['hit_cap'] for r in runs), zero_damage=losses.count(0))
        wins = [outcome(r['result']) == 'win' for r in runs]
        status.update(outcome(r['result']) for r in runs)
        all_rounds.extend(r['parts']['rounds'] for r in runs)
        battle_seconds.extend(r['seconds'] for r in runs)
        mid, sd, chosen = pick(runs)
        _, _, old = pick(runs, old=True)
        common = {r['job']['id'] for _, r in chosen} & {r['job']['id'] for _, r in old}
        comparison.update(old=len(old), new=len(chosen), common=len(common),
                          old_used=sum(r['parts']['potions_used'] > 0 for _, r in old),
                          new_used=sum(r['parts']['potions_used'] > 0 for _, r in chosen),
                          old_revives=sum(r['parts']['life']['revival_count'] for _, r in old),
                          new_revives=sum(r['parts']['life']['revival_count'] for _, r in chosen),
                          all_revives=sum(r['parts']['life']['revival_count'] for r in runs))
        stats.update(selected_groups=bool(chosen), constant=sd == 0)
        for score, r in chosen:
            delta = mean(losses) - r['parts']['enemy_loss']
            row = {'id': r['job']['id'], 'group': g['id'], 'category': g['category'], 'reward': score,
                   'group_mean': mid, 'group_sd': sd, 'damage_saved': delta, 'rounds': r['parts']['rounds'],
                   'only_win': sum(wins) == 1 and outcome(r['result']) == 'win'}
            by_cat[g['category']].append(row)
            picked.append(row)
    out = directory / 'selection'
    out.mkdir(exist_ok=True)
    tasks = [(sampled / 'traces' / f'{r["id"]}.jsonl.gz', r['id']) for r in picked]
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    path = out / 'turns.jsonl'
    tmp = path.with_suffix('.partial')
    with (ProcessPoolExecutor(args.workers, mp_context=get_context('fork'), initializer=init_encoder, initargs=(tk,)) as pool,
          tmp.open('wb') as stream):
        for item, turns in zip(picked, pool.map(prepare_trace, tasks, chunksize=4), strict=True):
            item.update(turns=len(turns), supervised_tokens=sum(n for _, n in turns))
            for r, _ in turns:
                stream.write(wire(r) + b'\n')
    tmp.replace(path)
    summary = {'groups': plan['size'], 'traces': plan['size'] * K, 'stats': stats, 'status': status,
               'sources': [[s, c, n] for (s, c), n in sorted(sources.items())], 'picked': picked, 'comparison': comparison,
               'first_sequences': first, 'damage_sd': damage_sd, 'rounds': all_rounds, 'battle_seconds': battle_seconds,
               'supervised_tokens': sum(r['supervised_tokens'] for r in picked),
               'sampling_seconds': load(sampled / 'batch.json')['seconds'], 'selection_seconds': monotonic() - started}
    store(out / 'summary.json', summary)
    text = render(summary, by_cat, args.smoke, args.round)
    (out / 'report.md').write_text(text)
    print(text, flush=True)


def render(s, by_cat, smoke, round_name='round-001'):
    stats = s['stats']
    title = ('冒烟选样（不计入结果）' if smoke
             else f'第 {int(round_name[6:])} 轮采样与选样' if round_name.startswith('round-') and round_name[6:].isdigit()
             else f'{round_name} 采样与选样')
    status = '／'.join(str(s['status'].get(k, 0)) for k in ('win', 'loss', 'incomplete', 'timeout'))
    lines = [f'## {title}', '', (f'采样 {s["groups"]:,} 组、{s["traces"]:,} 场，胜／亡／未完／木桩超时 {status}；'
             f'撞上限 {pct(stats["caps"], s["traces"])}，零敌方掉血 {pct(stats["zero_damage"], s["traces"])}。'), '',
             (f'入选组 {pct(stats["selected_groups"], s["groups"])}，入选 {len(s["picked"]):,} 条，'
             f'仅此一胜 {pct(sum(r["only_win"] for r in s["picked"]), len(s["picked"]))}，同回报组 '
             f'{pct(stats["constant"], s["groups"])}；监督 token {s["supervised_tokens"]:,}。'), '',
             (f'首回合不同序列数五数：{five(s["first_sequences"])}；组内敌方战损标准差五数：{five(s["damage_sd"], 2)}；'
             f'合法率 {pct(stats["legal"], stats["requests"])}。'), '',
             (f'所有轨迹回合数五数 {five(s["rounds"])}；单场累计耗时五数 {five(s["battle_seconds"], 2)} 秒。'
             f'采样墙钟 {s["sampling_seconds"]:.1f} 秒；选样与分词 {s["selection_seconds"]:.1f} 秒。'), '',
             '| 类别 | 入选轨迹 | 相对组均值少掉血五数 | 入选轨迹回合数五数 | 回合对话 | 监督 token | 组内唯一胜局 |',
             '|---|---:|---|---|---:|---:|---:|']
    for cat, rs in sorted({'全体': s['picked'], **by_cat}.items()):
        lines.append(f'| {cat} | {len(rs)} | {five(r["damage_saved"] for r in rs)} | {five(r["rounds"] for r in rs)} | '
                     f'{sum(r["turns"] for r in rs)} | {sum(r["supervised_tokens"] for r in rs):,} | {sum(r["only_win"] for r in rs)} |')
    c = Counter(s['comparison'])
    lines += ['', '| 回报口径 | 入选轨迹 | 主动喝药或自动触发 | 自动复活次数 |', '|---|---:|---:|---:|',
              f'| 旧回报 | {c["old"]} | {pct(c["old_used"], c["old"])} | {c["old_revives"]} |',
              f'| 新回报 | {c["new"]} | {pct(c["new_used"], c["new"])} | {c["new_revives"]} |', '',
              f'重合轨迹 {pct(c["common"], c["old"] + c["new"] - c["common"])}（交集／并集）；全批自动复活 {c["all_revives"]} 次。',
              '', '| 入场来源 | 类别 | 组数 |', '|---|---|---:|']
    names = {'A': '随机构建', 'train': '训练池', 'event': '事件小池'}
    lines.extend(f'| {names[source]} | {cat} | {n} |' for source, cat, n in s['sources'])
    return '\n'.join(lines) + '\n'
