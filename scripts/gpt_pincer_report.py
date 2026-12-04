"""从实际请求和可复演的动作账本生成帝皇蟹重打报告。"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from eval.llm_client import ModelCallError
from harness.combat import Combat, enter
from harness.external_eval import ENTRIES, usage
from harness.openai_official import public_check
from harness.run_combat import entry_hash, read_trace
from scripts.combat_decision_trace import card_name, configure, read_entries
from scripts.gpt_pincer_rerun import BOSS, NEW_LINE, OLD_LINE, PILOT, ROOT, SEEDS
from scripts.replay_combat_encyclopedia import target_names

REPORT = Path('log/局内百科补全.md')
SECTION = '\n## gpt 重打\n'
LOSS = ('enemy_loss', 'self_loss', 'unattributed_loss', 'negative_unlogged_delta')
FACING_WORDS = re.compile(
    r'朝向|面向|转向|转身|背后|背对|背面|正面|后方攻击|夹击|包围|'
    r'\bfacing (?:left|right|the (?:right|wrong) direction|with)\b|\bchanging facing\b|'
    r'\b(?:left|right) flank\b|\bback[- ]attack\b|\bface[- ]targeting\b|\bplayer.s facing\b|["“]facing["”]',
    re.IGNORECASE,
)
GUESS_WORDS = re.compile(
    r'可能|推断|推测|猜|不确定|应该|似乎|大概|看不出|[吗么？?]|\b(?:might|possibly|unsure|maybe|not sure)\b',
    re.IGNORECASE,
)


def snapshot(path: Path) -> list[dict]:
    if not path.exists():
        path = path.with_suffix('.partial')
        if not path.exists():
            return []
        # 写入中的轨迹只读取已换行的完整记录。
        return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith('\n')]
    return read_trace(path)


def query_stats(rows: list[dict]) -> dict:
    requests = [r for r in rows if r['type'] == 'request']
    counts: Counter = Counter()
    related = []
    last = None
    for r in requests:
        call = r.get('call') or []
        if not call or call[0] != '百科':
            last = None
            continue
        counts['百科'] += 1
        result = r.get('return', '')
        if result.strip() == '无匹配':
            counts['无匹配'] += 1
        elif result.startswith('无完全匹配，相近条目：'):
            counts['提示'] += 1
        elif '|' in result:
            counts['正文'] += 1
        q = unicodedata.normalize('NFKC', call[1].get('关键词', '')).strip().casefold()
        if last and last[0]['segment'] == r['segment'] and last[1] != q and '|' in last[2]:
            counts['换词'] += 1
            a, b = target_names({}, last[1]), target_names({}, q)
            if a & b:
                counts['同条换词'] += 1
                related.append((last[0]['number'], last[1], q))
        last = r, q, result
    return {'requests': len(requests), 'counts': counts, 'related': related,
            'tokens': tuple(sum(usage(r)[i] for r in requests) for i in range(4))}


def action_rows(rows: list[dict]):
    for record in rows:
        if record['type'] == 'action':
            yield record['action'], record['ledger']
        elif record['type'] == 'request':
            yield from zip(record.get('applied', ()), record.get('ledger', ()), strict=True)


def ledger_loss(record: dict) -> int:
    return sum(record.get(k, 0) for k in LOSS)


def label_for_action(game: Combat, key: tuple) -> str:
    kind = key[0]
    board = game.board
    unit = board.slots.get(key[2]) if len(key) > 2 else None
    arrow = f'→敌{unit}' if unit is not None else ''
    if kind == 'play':
        return card_name(board.view['hand'][key[1]]) + arrow
    if kind in {'potion', 'discard_potion'}:
        name = next(p['name'] for p in board.view['player']['potions'] if p['slot'] == key[1])
        return ('用' if kind == 'potion' else '弃') + name + arrow
    if kind == 'choose':
        opts = board.view['pending_choice']['options']
        return '选' + ('、'.join(card_name(opts[i]) for i in key[1]) or '空')
    return '结束回合' if kind == 'end_turn' else kind


def rear(game: Combat) -> str:
    board = game.board
    state = board.orientation
    if not state or not state.direction:
        return '朝向未公开'
    rows = []
    for i, side in state.sides.items():
        slot = board.slots[i]
        if side != state.direction and (line := board.page.enemies.get(slot)):
            rows.append(line.split(':', 1)[0] + '：' + line.partition('|意图: ')[2].split('|', 1)[0])
    return f'向{state.direction}，' + ('／'.join(rows) or '背后无敌')


def replay(rows: list[dict], entry: dict) -> dict:
    header = rows[0]
    if header['entry_hash'] != entry_hash(entry):
        raise ValueError('回放入场不一致')
    game = Combat(enter(entry, header['world_seed']), entry)
    turns: dict = defaultdict(lambda: {'loss': 0, 'actions': [], 'ends': []})
    flips = 0
    for raw, ledger in action_rows(rows):
        key = (raw[0], tuple(raw[1])) if raw[0] == 'choose' else tuple(raw)
        turn = turns[game.segment]
        turn['loss'] += ledger_loss(ledger)
        turn['actions'].append(label_for_action(game, key))
        if key[0] == 'end_turn':
            turn['ends'].append(rear(game))
        step = game.advance(key)
        actual = game.ledger[-1]
        if actual != ledger:
            raise ValueError(f'动作账本不一致：{header["world_seed"]}／{game.label()}／{key[0]}')
        a, b = step.before.orientation, step.after.orientation
        if a and b and a.direction and b.direction:
            if a.direction != b.direction:
                flips += 1
            elif key[0] in {'play', 'potion'} and a.sides.get(key[2], a.direction) != a.direction:
                uid = step.before.raw['encounter'][key[2]]['uid']
                if any(e['uid'] == uid and e['is_dead'] for e in step.after.raw['encounter']):
                    flips += 2
    return {'turns': dict(turns), 'flips': flips, 'result': game.outcome()}


def figures(rows: list[dict]) -> dict:
    if not rows:
        return {'stop': '未开始'}
    if rows[-1]['type'] != 'result':
        return {'stop': '进行中'}
    return rows[-1]


def show_result(result: dict) -> str:
    return {'win': '胜', 'loss': '负'}.get(result.get('outcome'), result.get('stop', '—'))


def guess_examples(fights: list) -> list:
    found = []
    seen = set()
    for title, rows in fights:
        for record in rows:
            for summary in record.get('reasoning_summary') or ():
                for part in re.findall(r'[^。！？\n.!?]+[。！？.!?]?', summary):
                    text = part.strip()
                    if len(text) > 240 or text in seen or not FACING_WORDS.search(text):
                        continue
                    try:
                        public_check(text)
                    except ModelCallError:
                        continue
                    found.append((title, record['number'], text))
                    seen.add(text)
    return found


def result_table(fights: list, *, replays: dict) -> list[str]:
    out = ['| 批次 | 种子 | 胜负／停点 | 起始→剩余血 | 掉血 | 回合段 | 请求 | 百科 | 无匹配 | 相近提示 | 换词续查 | 同条换词 | 转向 |',
           '| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for label, seed, rows in fights:
        res = figures(rows)
        stats = query_stats(rows)
        c = stats['counts']
        health = f'{res["hp_start"]}→{res["hp_end"]}' if 'hp_start' in res else '—'
        hp = ledger_loss(res) if 'hp_start' in res else '—'
        replayed = replays.get((label, seed))
        flips = replayed['flips'] if replayed else '—'
        out.append(f'| {label} | {seed} | {show_result(res)} | {health} | {hp} | {res.get("rounds", "—")} | '
                   f'{stats["requests"]} | {c["百科"]} | {c["无匹配"]} | {c["提示"]} | {c["换词"]} | {c["同条换词"]} | {flips} |')
    return out


def turn_tables(fights: list, replays: dict, compare: bool) -> list[str]:
    lines = ['### 每回合结束前的背面与当回合掉血', '',
             '按原动作逐步复演并逐项比对账本。「结束前」指执行结束回合指令时，尚未进入敌方行动；未执行结束回合则记「—」。', '']
    for tag, seed, _ in fights:
        if not (rec := replays.get((tag, seed))) or tag == 'MCTS':
            continue
        lines.extend([f'#### {tag}／{seed}', ''])
        mcts = replays['MCTS', seed]['turns']
        first = None
        if compare:
            lines.extend(['| 回合段 | gpt 已执行动作 | 掉血 | gpt 结束前 | MCTS 已执行动作 | 掉血 |',
                          '| ---: | --- | ---: | --- | --- | ---: |'])
        else:
            lines.extend(['| 回合段 | 掉血 | 结束前朝向及背后敌人意图 |', '| ---: | ---: | --- |'])
        keys = sorted(rec['turns'].keys() | mcts.keys()) if compare else rec['turns']
        for n in keys:
            turn = rec['turns'].get(n)
            end = ('；'.join(turn['ends']) or '—') if turn else '—'
            if compare:
                other = mcts.get(n)
                m_actions = '→'.join(other['actions']) if other else '—'
                m_loss = other['loss'] if other else '—'
                gpt_actions = '→'.join(turn['actions']) if turn else '—'
                gpt_loss = turn['loss'] if turn else '—'
                lines.append(f'| {n} | {gpt_actions} | {gpt_loss} | {end} | {m_actions} | {m_loss} |')
                if first is None and other and turn and abs(other['loss'] - turn['loss']) >= 5:
                    first = n, turn['loss'], other['loss']
            else:
                lines.append(f'| {n} | {turn["loss"]} | {end} |')
        if compare:
            if rec['result']['terminal'] is False and all(not t['ends'] for t in rec['turns'].values()):
                lines.extend(['', '第1段即分岔：gpt 在调用上限前未执行结束回合；MCTS 执行了结束回合。两方该段掉血不可直接比较。'])
            elif first:
                lines.extend(['', (f'首次达到明显差别门槛（同一回合段掉血相差至少5点）：第{first[0]}段，'
                                   f'gpt 掉{first[1]}，MCTS 掉{first[2]}；双方动作列在同一行。')])
            else:
                lines.extend(['', '双方都有记录的回合段未达到 5 点掉血差。'])
        lines.append('')
    return lines


def report(root: Path, allow_partial: bool) -> str:
    configure()
    new = [(f'新版第{rep}遍', seed, snapshot(root / 'pincer-v2' / f'第{rep}遍' / f'{seed}-{BOSS}.jsonl'))
           for rep in range(1, 4) for seed in SEEDS]
    old = [('旧版高强度', seed, snapshot(root / 'high' / f'{seed}-{BOSS}.jsonl')) for seed in SEEDS]
    mcts = [('MCTS', seed, snapshot(root.parent / 'r5/reference/off/mcts' / f'{seed}-{BOSS}.jsonl')) for seed in SEEDS]
    pilot = [(entry, snapshot(root / 'pilot' / f'913-{entry}.jsonl'), snapshot(root / 'pilot-v2' / f'913-{entry}.jsonl'))
             for entry in PILOT]
    complete = sum(bool(r and r[-1]['type'] == 'result') for _, _, r in new)
    pilot_complete = sum(bool(r and r[-1]['type'] == 'result') for _, _, r in pilot)
    if not allow_partial and (complete != 6 or pilot_complete != 5):
        raise ValueError('对局文件未齐；若要生成有明确标记的中间报告，用 --allow-partial')
    entry = read_entries(ENTRIES, [BOSS])[BOSS][0]
    replayed = {(tag, seed): replay(rows, entry) for tag, seed, rows in [*new, *old, *mcts] if rows}
    wins = sum(figures(rows).get('outcome') == 'win' for _, _, rows in new)
    losses = sum(figures(rows).get('outcome') == 'loss' for _, _, rows in new)
    lines = [(f'帝皇蟹新版：{wins}胜、{losses}负，{complete - wins - losses}场已停止但无胜负；'
              f'有结果记录 {complete}/6。五角色小样有结果记录 {pilot_complete}/5。'
              '对照为原高强度两场及同种子的固定 MCTS 轨迹。'), '',
             ('同入场哈希、gpt-6.2-sol、`high`、摘要 `auto`、原生工具、单次只许一个调用、每回合最多30次。'
             f'system 仅把「{OLD_LINE}」改为「{NEW_LINE}」；API 工具定义沿用原批次，百科返回使用新版。'
             '11 场统一调度，并发上限4。'), '', '### 帝皇蟹结果与百科查询', '',
             *result_table([*new, *old, *mcts], replays=replayed), '',
             ('掉血为账本各来源实际生命损失之和（含未归因），不抵消治疗。转向按实际执行前后朝向计；'
              '对侧目标致死且转回的一次动作计两次。换词续查指同回合相邻两个百科请求：前条有正文或候选，后条换了词；'
              '同条换词是两者可归一到同一名称的子集，不把查询不同条目解释为没查懂。无匹配只计原样返回「无匹配」。'), '']
    values = [ledger_loss(figures(rows)) for _, _, rows in new if figures(rows).get('terminal')]
    if values:
        ordered = sorted(values)
        q = quantiles(values, n=4, method='inclusive') if len(values) > 1 else [values[0]] * 3
        lines.extend([(f'新版有胜负的{len(values)}场掉血：最小{min(values)}，P25–P75 {q[0]:g}–{q[2]:g}，'
                      f'中位{median(values):g}，最大{max(values)}；未掉血{values.count(0)}/{len(values)}。排序值 {ordered}。'), ''])
    lines.extend(turn_tables(new, replayed, complete == 6 and wins <= 2))
    lines.extend(['### 服务端推理摘要', ''])
    new_examples = guess_examples([(f'{tag}/{seed}', rows) for tag, seed, rows in new])
    previous = guess_examples([(f'{tag}/{seed}', rows) for tag, seed, rows in old])
    guesses = [r for r in new_examples if GUESS_WORDS.search(r[2])]
    summaries = sum(bool(r.get('reasoning_summary')) for _, _, rows in new for r in rows if r['type'] == 'request')
    requests = sum(query_stats(rows)['requests'] for _, _, rows in new)
    lines.append(f'新版 {summaries}/{requests} 个请求有服务端摘要。关键词筛到 {len(new_examples)} 条与朝向有关的摘录，'
                 f'其中 {len(guesses)} 条含疑问或不确定用语；对下一步转向的设想与对当前朝向的猜测分开读。')
    lines.append('')
    explicit = [r for r in new_examples if 'already displayed' in r[2] or 'incoming forces' in r[2]]
    examples = list(dict.fromkeys([*guesses[:2], *explicit[:2], *previous[-1:], *new_examples]))[:5]
    for label, n, text in examples:
        lines.append(f'- {label}，请求 {n}：{text}')
    if any('between 18 against 21' in text for _, _, text in examples):
        lines.extend(['', ('新版第1遍／914 的请求33在第2回合；最近状态块明确显示面向左、攻击合计34。'
                           '该句仍在估算不同动作后的方向与伤害，句中的18、21、14均不是该页的当前合计。'
                           '新版摘录里能看到模型引用既有朝向；未看到它为辨认当前朝向而改词查询。没有摘要的请求不作判断。')])
    lines.extend(['', '### 五角色小样（种子 913）', '',
                  '| 入场 | 请求 旧→新 | 百科 旧→新 | 无匹配 旧→新 | 换词续查 旧→新 | 同条换词 旧→新 | 输入 token 旧→新 | 输出 token 旧→新 | 推理 token 旧→新 | 掉血 旧→新 | 新停点 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |'])
    for key, a, b in pilot:
        x, y = query_stats(a), query_stats(b)
        fa, fb = figures(a), figures(b)
        xs = x['tokens']
        ys = y['tokens'] if b else ('—',) * 4
        changes = ' | '.join(f'{x["counts"][k]}→{y["counts"][k] if b else "—"}'
                             for k in ('百科', '无匹配', '换词', '同条换词'))
        lines.append(f'| `{key}` | {x["requests"]}→{y["requests"] if b else "—"} | {changes} | '
                     f'{xs[0]}→{ys[0]} | {xs[1]}→{ys[1]} | {xs[2]}→{ys[2]} | {ledger_loss(fa)}→'
                     f'{ledger_loss(fb) if "hp_start" in fb else "—"} | {show_result(fb)} |')
    lines.extend(['', ('推理 token 是输出 token 的子集。轨迹位于同一浏览根目录下的 `external/pincer-v2/`（按遍次分目录）'
                  '和 `external/pilot-v2/`；原始评测轨迹不入 Git。'), ''])
    return SECTION + '\n'.join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    rendered = report(args.root, args.allow_partial)
    if args.write:
        text = REPORT.read_text().split(SECTION, 1)[0].rstrip()
        REPORT.write_text(text + '\n' + rendered)
    else:
        print(rendered)


if __name__ == '__main__':
    main()
