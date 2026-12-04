"""同入场、同世界与诚实 MCTS 配对；木桩超时单列，不计作赢或阵亡。"""
import fcntl
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, median, stdev
from typing import Any, TypedDict

from rl.combat.encounters import database
from rl.combat.iteration_plan import load, validation_entries
from rl.combat.iteration_rollout import jobs, run_batch
from rl.combat.iteration_score import outcome
from rl.combat.pool import seed_of, sha, store, wire
from rl.combat.report import ROLE, exact_mcnemar, five, pct


class PairedStats(TypedDict):
    n: int
    counts: Counter[str]
    damage: list[int]
    differences: list[int]
    legal: int
    requests: int
    discordant: list[int]
    completed_discordant: list[int]
    zero_damage: int


def fixed_groups(probe) -> tuple[list[dict[str, Any]], str]:
    val, events = validation_entries(probe)
    db = database()
    groups: list[dict[str, Any]] = [{'entry': e, 'id': e['key'], 'source': source, 'category': db[e['encounter']]['category']}
              for pool, source in ((val, 'fixed'), (events, 'event')) for e in pool['entries']]
    if sum(len(g['entry']['worlds']) for g in groups if g['source'] == 'fixed') != 1482:
        raise ValueError('固定验证池须包含 1,482 场')
    return groups, sha(wire(val))


def smoke_groups(groups, *, small=False):
    ordered = sorted(groups, key=lambda g: seed_of('iteration-validation-order', g['id']))
    fixed, event = (3, 2) if small else (24, 8)
    return [g for g in ordered if g['source'] == 'fixed'][:fixed] + [g for g in ordered if g['source'] == 'event'][:event]


def paired_stats(pairs) -> PairedStats:
    counts = Counter(outcome(model['result']) for model, _ in pairs)
    differences, legal, requests = [], 0, 0
    discordant, completed_discordant = [0, 0], [0, 0]
    for model, teacher in pairs:
        legal += model['legal']
        requests += model['result']['requests']
        m, t = model['result'], teacher['result']
        om, ot = outcome(m), outcome(t)
        done = 'incomplete' not in (om, ot)
        if done:
            differences.append(m['enemy_loss'] - t['enemy_loss'])
        if (om == 'win') != (ot == 'win'):
            index = int(ot == 'win')
            discordant[index] += 1
            completed_discordant[index] += int(done)
    return {'n': len(pairs), 'counts': counts, 'damage': [m['result']['enemy_loss'] for m, _ in pairs],
            'differences': differences, 'legal': legal, 'requests': requests, 'discordant': discordant,
            'completed_discordant': completed_discordant, 'zero_damage': sum(m['result']['enemy_loss'] == 0 for m, _ in pairs)}


def render(pairs, seconds, smoke, round_name='round-000'):
    db = database()
    scopes = {'幕 × 类别': defaultdict(list), '角色 × 类别': defaultdict(list), '事件遭遇': defaultdict(list)}
    for m, t in pairs:
        e = m['job']['entry']
        meta = db[e['encounter']]
        act = f'{e["act"]} 幕' if m['job']['source'] == 'event' else meta['act']
        category = m['job']['category']
        if m['job']['source'] == 'event':
            scopes['事件遭遇'][meta['name']].append((m, t))
        scopes['幕 × 类别'][f'{act} · {category}'].append((m, t))
        scopes['角色 × 类别'][f'{ROLE[e["character"]]} · {category}'].append((m, t))
    title = ('冒烟验证（不计入结果）' if smoke else '第 0 轮验证基线' if round_name == 'round-000'
             else f'第 {int(round_name[6:])} 轮验证' if round_name.startswith('round-') and round_name[6:].isdigit()
             else f'{round_name} 验证')
    lines = [f'## {title}', '',
             (f'已落盘 {len(pairs)} 场，采样墙钟 {seconds:.1f} 秒。敌方掉血五数含已落盘的未完场；'
             '配对差只比较双方均完成的场，方向为模型减老师。木桩超时为完赛非胜。'), '']

    def row(name, ps):
        s = paired_stats(ps)
        diff = s['differences']
        if len(diff) >= 2:
            paired = f'{mean(diff):+.2f} ± {stdev(diff)/sqrt(len(diff)):.2f}；{median(diff):+.1f}'
        else:
            paired = f'{diff[0]:+.1f} ± —；{diff[0]:+.1f}' if diff else '—'
        totals = '／'.join(str(s['counts'][k]) for k in ('win', 'loss', 'incomplete', 'timeout'))
        return (f'| {name} | {s["n"]} | {totals} | {five(s["damage"])} | {pct(s["zero_damage"], s["n"])} | '
                f'{len(diff)} | {paired} | {pct(s["legal"], s["requests"])} |')

    for title, groups in {'合计': {'全池': pairs, '固定验证池': [p for p in pairs if p[0]['job']['source'] == 'fixed'],
                                  '事件验证池': [p for p in pairs if p[0]['job']['source'] == 'event']}, **scopes}.items():
        lines += [f'### {title}', '', '| 范围 | 场 | 胜／亡／未完／木桩超时 | 敌方掉血五数 | 零掉血 | 配对场 | 差：均值 ± 标准误；中位 | 合法 |',
                  '|---|---:|---:|---|---:|---:|---|---:|',
                  *(row(k, ps) for k, ps in sorted(groups.items()) if ps), '']
    s = paired_stats(pairs)
    for label, values in [('全池（未完按未胜）', s['discordant']), ('完赛配对', s['completed_discordant'])]:
        a, b = values
        lines += [f'{label}双侧精确 McNemar：仅模型胜 {a}、仅老师胜 {b}，p={exact_mcnemar(a, b):.6g}。', '']
    return '\n'.join(lines)


def validate(args):
    out = args.root / (args.round or 'round-000') / 'validation'
    event_out = args.event_teacher_dir or args.root / 'event-teacher-v1'
    full, digest = fixed_groups(args.probe)
    event_jobs = list(jobs([g for g in full if g['source'] == 'event'], 'event-teacher', model=None, digest=None, sampling=False))
    if args.event_teacher_dir:
        if load(event_out / 'jobs.json')['sha256'] != sha(wire(event_jobs)):
            raise ValueError('事件老师轨迹与冻结入场不匹配')
    else:
        with (args.root / 'event-teacher-v1.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_batch(event_out, event_jobs, min(args.workers, 16))
    if args.event_teacher_only:
        return
    teacher_dir = args.probe / 'encounters/rl-split/mcts'
    if load(teacher_dir / 'batch.json')['validation_sha256'] != digest:
        raise ValueError('固定池与老师基线指纹不同')
    groups = sorted(full, key=lambda g: seed_of('iteration-validation-order', g['id']))
    if args.smoke or args.smoke_small:
        groups = smoke_groups(full, small=args.smoke_small)
    batch = list(jobs(groups, 'validation-fixed-v1', model=args.model, digest=sha(args.adapter.read_bytes()), sampling=False))
    if args.life_ledger:
        for job in batch:
            job['life_schema'] = 2
    report_out = out / ('smoke-small' if args.smoke_small else 'smoke' if args.smoke else 'full')
    trial = args.round == 'trial-d'
    run_batch(report_out, batch, args.workers, args.endpoint, args.key_file, tolerate_data_errors=trial)
    pairs, previous, discarded = [], [], {}
    baseline = args.compare_dir or args.root / 'round-000/validation/full/metrics'
    compare = not (args.smoke or args.smoke_small) and args.round != 'round-000'
    for j in batch:
        ident = j['id']
        try:
            m = load(report_out / 'metrics' / f'{ident}.json')
            t = load((event_out if j['source'] == 'event' else teacher_dir) / 'metrics' / f'{ident}.json')
            if trial and (m.get('retryable') or m.get('model_errors') or
                          not (report_out / 'traces' / f'{ident}.jsonl.gz').is_file()):
                raise ValueError('验证轨迹缺失或模型请求异常')
            if t['job']['world_seed'] != j['world_seed'] or t['job']['entry']['key'] != j['entry']['key']:
                raise ValueError('模型和老师未按同一入场、同一世界配对')
            if compare:
                prev = load(baseline / f'{ident}.json')
                if any(prev['job'][k] != j[k] for k in ('entry', 'world_seed', 'sampling_seed', 'protocol')):
                    raise ValueError('上一轮验证与本轮入场、种子或工具协议不同')
                previous.append(prev)
            pairs.append((m, t))
        except (FileNotFoundError, ValueError, TypeError, KeyError) as exc:
            if not trial:
                raise
            # 文件名以入场 ID 单列；字典值保留便于聚合的理由。
            discarded[ident] = type(exc).__name__ if isinstance(exc, (FileNotFoundError, KeyError)) else str(exc)
    if trial:
        store(report_out / 'discarded.json', discarded)
        if len(discarded) * 20 > len(batch):
            raise ValueError(f'验证丢弃 {len(discarded)}/{len(batch)}，超过 5%：{dict(Counter(discarded.values()))}')
    timing = load(report_out / 'batch.json')['seconds']
    store(report_out / 'summary.json', paired_stats(pairs))
    text = render(pairs, timing, args.smoke or args.smoke_small, args.round)
    if trial and discarded:
        text += f'\n验证配对丢弃 {len(discarded)}/{len(batch)} 场：{dict(Counter(discarded.values()))}。\n'
    if compare:
        before, after = ('上轮', '本轮') if args.compare_dir else ('第 0 轮', '第 1 轮')
        rows = [(before, previous), (after, [m for m, _ in pairs]), ('诚实 MCTS', [t for _, t in pairs])]
        extra = ['### 全池并排对照', '', '| 策略 | 场 | 胜／亡／未完／木桩超时 | 敌方掉血五数 |', '|---|---:|---:|---|']
        for name, cohort in rows:
            counts = Counter(outcome(r['result']) for r in cohort)
            status = '／'.join(str(counts[k]) for k in ('win', 'loss', 'incomplete', 'timeout'))
            extra.append(f'| {name} | {len(cohort)} | {status} | {five(r["result"]["enemy_loss"] for r in cohort)} |')
        vs_start = paired_stats([(m, prev) for (m, _), prev in zip(pairs, previous, strict=True)])
        delta = vs_start['differences']
        only_new, only_prev = vs_start['discordant']
        delta_text = (f'{mean(delta):+.2f} ± {stdev(delta)/sqrt(len(delta)):.2f}；中位 {median(delta):+.1f}。'
                      if len(delta) > 1 else f'{delta[0]:+.2f}。' if delta else '—。')
        extra += ['', f'{after}减{before}：完赛配对 {len(delta)} 场，敌方掉血差 {delta_text}',
                  f'全池仅{after}胜 {only_new}、仅{before}胜 {only_prev}，双侧精确 McNemar p={exact_mcnemar(only_new, only_prev):.6g}。', '']
        text += '\n' + '\n'.join(extra)
    (report_out / 'report.md').write_text(text)
