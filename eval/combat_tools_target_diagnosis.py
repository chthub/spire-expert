"""逐场定位目标错误、回合内重复调用，并核对训练端的目标示范和掩码。"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datagen.combat_tools.collect import rows

TARGET = re.compile(r'^停在: 第(\d+)项不合法：(.*目标.*)$', re.MULTILINE)
ENEMY = re.compile(r'^敌\d+ [^\n]*?: (\d+)/\d+\|', re.MULTILINE)
HAND = re.compile(r'^手牌:[^\n]*\n((?:\d+\. [^\n]*\n?)+)', re.MULTILINE)
MASK_CONTEXT = re.compile(r'^停在: 第\d+项不合法：', re.MULTILINE)


def enemies(text):
    return sum(int(hp) > 0 for hp in ENEMY.findall(text))


def visible(messages):
    for m in reversed(messages):
        content = m.get('content') or ''
        if content.startswith('v0.') or '\n第' in content and '\n玩家:' in content:
            return content
    return ''


def spell(call):
    return json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def consecutive(records):
    runs = Counter()
    cap = 0
    prev = None
    n = 0
    for r in records:
        m = MASK_CONTEXT.search(r.get('return', ''))
        key = (r['segment'], spell(r['call'])) if m and not r.get('applied') and r.get('call') else None
        if n and prev != key:
            runs[n] += 1
            n = 0
        if key is not None:
            n += 1
            cap += n == 30
        prev = key
    if n:
        runs[n] += 1
    return runs, cap


def fight_evidence(directory):
    details = defaultdict(list)
    counts, room, start, repeated, stats = (Counter() for _ in range(5))
    for path in sorted(directory.glob('*.jsonl')):
        data = list(rows(path))
        if data[-1]['type'] != 'result':
            continue
        reqs = [r for r in data if r['type'] == 'request']
        if not reqs:
            continue
        h = data[0]
        room_name = {'monster': '普通', 'elite': '精英', 'boss': '首领'}[h['room']]
        start[room_name, enemies(visible(reqs[0]['messages'])) >= 2] += 1
        runs, cap = consecutive(reqs)
        repeated.update(runs)
        stats['同一非法原调用连发30'] += cap
        stats['回合调用上限'] += data[-1]['stop'] == '回合调用上限'
        stats['场次'] += 1
        for r in reqs:
            ret = r.get('return', '')
            m = TARGET.search(ret)
            if not m:
                continue
            index, text = int(m[1]), m[2]
            page = visible(r['messages'])
            counts[text] += 1
            room[room_name, text] += 1
            call = r.get('call')
            seq = call[1].get('序列', []) if call and call[0] == '出牌' else []
            item = seq[index-1] if 1 <= index <= len(seq) else None
            if text.startswith('需要指定目标'):
                stats['缺目标'] += 1
                stats['缺目标且当前页多敌裸牌号'] += enemies(page) >= 2 and type(item) is int
            stats['目标错误且合法前缀已执行'] += bool(r.get('applied'))
            hand = HAND.search(page)
            if len(details[text]) < 3:
                wire = r.get('wire') or {}
                # 保留原文，只截取 harness 返回到停点和未执行项；牌面取调用前模型看到的手牌。
                stop = '\n'.join(ret.splitlines()[:next(i for i, v in enumerate(ret.splitlines()) if v.startswith('停在: '))+1])
                if rest := next((x for x in ret.splitlines() if x.startswith('未执行: ')), ''):
                    stop += '\n' + rest
                details[text].append((path.name, r['number'], hand[0].rstrip() if hand else '（本页未显示手牌）',
                                      str(wire.get('response_content') or spell(call)), stop))
    return counts, room, start, repeated, stats, details


def train_evidence(path):
    from datagen.combat_tools.v1_audit import calls
    from train.sft.combat_tools_train import BASE, features, render

    with path.open('rb') as f:
        offsets = []
        while (offset := f.tell()) >= 0 and f.readline():
            offsets.append(offset)
    random.Random(42).shuffle(offsets)
    sample = set(offsets[:10000])
    stats = Counter()
    by_group = Counter()
    examples = []
    with path.open('rb') as f:
        while (offset := f.tell()) >= 0 and (line := f.readline()):
            r = json.loads(line)
            selected = offset in sample
            messages = r['messages']
            correction = r['kind'] == 'correction'
            row_calls = list(calls(r)) if selected or correction else []
            bad = [i for i, _, _, result in row_calls if MASK_CONTEXT.search(result)]
            if correction:
                stats['纠错对话'] += 1
                stats['非法调用'] += len(bad)
                stats['掩码命中非法'] += sum(i in r['supervise'] for i in bad)
                if bad:
                    stats['监督纠错前调用'] += sum(i < max(bad) for i in r['supervise'])
                    stats['监督纠错后调用'] += sum(i > max(bad) for i in r['supervise'])
                    if not any(e[0]['subtype'] == r['subtype'] for e in examples):
                        examples.append((r, bad[0]))
            if not selected:
                continue
            stats['训练抽样回合'] += 1
            for i, name, args, result in row_calls:
                if i not in r['supervise'] or name != '出牌' or MASK_CONTEXT.search(result):
                    continue
                multi = enemies(visible(messages[:i])) >= 2
                # 用实际执行动作行的箭头区分无目标牌与合法省略目标；以调用前敌人数分层。
                played = re.findall(r'^\d+\. \d+号 [^\n]+', result.split('停在: ', 1)[0], re.MULTILINE)
                for item, text in zip(args['序列'], played, strict=False):
                    arrow = re.match(r'^\d+\. \d+号 [^：\n]+→(?:敌|友)\d+(?:：|$)', text)
                    kind = '显式目标' if isinstance(item, list) else '裸号（有目标）' if arrow else '裸号（无目标）'
                    by_group[multi, kind] += 1
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    verified = []
    for r, bad in examples:
        f = features(tk, r)
        text = render(tk, r['messages'], r['tools'], False)
        offsets = tk(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        def selected_count(j, r=r, offsets=offsets, f=f):
            start = len(render(tk, r['messages'][:j], r['tools'], True))
            end = len(render(tk, r['messages'][:j+1], r['tools'], False))-1
            return sum(m for (a, b), m in zip(offsets, f['completion_mask'], strict=True) if start <= a < b <= end)
        j = min(r['supervise'])
        assert not selected_count(bad) and selected_count(j)
        verified.append([r['id'], r['subtype'], bad, selected_count(bad), j, selected_count(j)])
    return stats, by_group, verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fights', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--train', type=Path)
    a = p.parse_args()
    counts, room, start, repeated, stats, examples = fight_evidence(a.fights)
    lines = ['# 10,000-final 目标类非法诊断', '', f'已落盘 {stats["场次"]}/70 场。', '',
             '| 原始报错 | 总次数 | 普通 | 精英 | 首领 |', '|---|---:|---:|---:|---:|']
    for text, n in counts.most_common():
        lines.append(f'| {text} | {n} | ' + ' | '.join(str(room[k, text]) for k in ('普通', '精英', '首领')) + ' |')
    lines.extend(('', '## 多敌、目标省略及重复', '', '| 房型 | 多敌入场 | 总入场 |', '|---|---:|---:|'))
    for k in ('普通', '精英', '首领'):
        lines.append(f'| {k} | {start[k, True]} | {start[k, True]+start[k, False]} |')
    lines.extend(('', (f'返回「需要指定目标」、调用前可见多敌且失败项是裸牌号：{stats["缺目标且当前页多敌裸牌号"]}/{stats["缺目标"]} 次。'
                  f'目标错误时已有合法前缀的调用：{stats["目标错误且合法前缀已执行"]}/{sum(counts.values())} 次。'), '',
                  f'因达到回合上限结束：{stats["回合调用上限"]}/{stats["场次"]} 场；同一回合连续 30 次完全相同的零执行非法调用：{stats["同一非法原调用连发30"]} 段。', '',
                  '| 连续提交次数（含第一次） | 段数 |', '|---:|---:|', *(f'| {k} | {v} |' for k, v in sorted(repeated.items())), '',
                  '重复以同一回合、相邻请求、同一解析后调用且零动作执行为准；工具不同、参数变化、有合法前缀时分开计数。'))
    if a.train:
        st, groups, mask = train_evidence(a.train)
        lines.extend(('', '## 训练对照与纠错掩码', '', f'按训练时的种子 42、行号抽样重现 {st["训练抽样回合"]} 段；只计监督的合法实际出牌项。', '',
                      '| 出牌调用前敌人数 | 显式目标 | 裸号（执行时有目标） | 裸号（无目标） |', '|---|---:|---:|---:|'))
        for m, label in ((False, '少于 2'), (True, '至少 2')):
            lines.append(f'| {label} | ' + ' | '.join(str(groups[m, k]) for k in ('显式目标', '裸号（有目标）', '裸号（无目标）')) + ' |')
        lines.extend(('', (f'训练全文件 {st["纠错对话"]} 段纠错、{st["非法调用"]} 个非法调用中，监督索引命中 {st["掩码命中非法"]} 个；'
                      f'纠错前监督 {st["监督纠错前调用"]} 项，纠错后监督 {st["监督纠错后调用"]} 项。'), '',
                      '| 来源 | 纠错类型 | 错误消息索引 | 错误监督 token | 改正消息索引 | 改正监督 token |', '|---|---|---:|---:|---:|---:|',
                      *(' | '.join(['', *map(str, r), '']) for r in mask)))
    lines.extend(('', '## 原始样例', ''))
    for text, records in sorted(examples.items()):
        lines.extend((f'### {text}', ''))
        for path, i, hand, call, stop in records:
            lines.extend((f'`{path}` 第 {i} 次调用。', '', '```text', hand, '', '模型原文：', call, '', 'harness 返回（至停点）：', stop, '```', ''))
    tmp = a.out.with_suffix('.partial')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(a.out)


if __name__ == '__main__':
    main()
