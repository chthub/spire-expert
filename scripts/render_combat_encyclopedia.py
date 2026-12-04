"""把实跑证据、本地化和经核对的补充整理为局内静态条目。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from scripts.encyclopedia_enemy_patterns import NON_ACTIONS, PATTERNS
from sim.combat_encyclopedia import DB, clean, hp_text, load

FOLDER = 'MegaCrit.Sts2.Core.Models.Monsters/'


def key(value: str) -> str:
    return value.replace('_', '').upper()


def spans(values: list[int]) -> str:
    runs: list[list[int]] = []
    for n in values:
        if runs and runs[-1][-1] == n - 1:
            runs[-1].append(n)
        else:
            runs.append([n])
    return '、'.join(str(r[0]) if len(r) == 1 else f'{r[0]}–{r[-1]}' for r in runs)


def bands(values: dict[int, str]) -> str:
    groups: dict[str, list[int]] = {}
    for asc, text in sorted(values.items()):
        groups.setdefault(text, []).append(asc)
    if not groups:
        return ''
    base, *rest = groups.items()
    if len(values) == 11:
        return base[0] + ''.join(f'（进阶{spans(v)}：{s}）' for s, v in rest)
    return '；'.join(f'进阶{spans(v)}：{s}' for s, v in groups.items())


def effect_bands(values: dict[int, list[str]]) -> str:
    if not values:
        return ''
    first = next(iter(values.values()))
    # 各档效果结构一致时，只在发生变化的那部分标进阶。
    if all(len(row) == len(first) for row in values.values()):
        def same_slot(values: dict[int, str]) -> str:
            text = bands(values)
            return re.sub(r'（进阶([0-9–、]+)：对你造成(\d+)点伤害(\d+次)?）',
                          lambda m: f'（进阶{m[1]}：{m[2]}）' if not m[3] else m[0], text)

        return '，'.join(same_slot({a: row[i] for a, row in values.items()}) for i in range(len(first)))
    return bands({a: '，'.join(row) for a, row in values.items()})


class Local:
    def __init__(self) -> None:
        terms = load('terms')['terms']
        self.names = {(r['category'], key(r['id'])): r['zhs'] for r in terms if r.get('zhs')}
        for category in ('cards', 'monsters', 'powers'):
            self.names.update({(category[:-1], key(r['id'])): r['name']['zhs'] for r in load(category)})
        self.extra = load('encyclopedia_notes').get('terms', {})
        self.names.update({(kind, key(i)): row['name'] for kind, rows in self.extra.items() for i, row in rows.items()})

    def name(self, kind: str, identifier: str, refs: set[str], issues: set[str]) -> str:
        token = key(identifier)
        found = self.names.get((kind, token)) or self.names.get((kind, token.removesuffix('CARD')))
        if not found:
            issues.add(f'{kind} {identifier} 缺官方名称或可查询条目')
            return {'monster': '未核实名称的单位', 'power': '未核实名的状态', 'card': '未核实名的牌',
                    'affliction': '未核实名的侵蚀'}.get(kind, '名称未核实')
        found = clean(found)
        refs.add(found)
        return found

    def render(self, effects: list[list], refs: set[str], issues: set[str], modifier: int = 0) -> list[str]:
        def name(kind: str, ident: str) -> str:
            return self.name(kind, ident, refs, issues)

        def target(ident: str) -> str:
            if ident == 'player':
                return '你'
            if ident == 'self':
                return '自身'
            return name('monster', ident)

        counts = Counter(tuple(e) for e in effects if e[0] != 'event')
        died = ('death',) in counts
        out = []
        for event, count in counts.items():
            kind, *v = event
            if kind == 'damage':
                if v[0] == 'self' and died:
                    continue
                number = v[1] - modifier if v[0] == 'player' else v[1]
                text = f'对{target(v[0])}造成{number}点伤害'
                out.append(text + (f'{count}次' if count > 1 else ''))
            elif kind == 'block':
                out.append(f'{target(v[0])}获得{v[1] * count}点格挡')
            elif kind == 'heal':
                out.append(f'{target(v[0])}回复{v[1] * count}点生命')
            elif kind == 'power':
                label = name('power', v[2])
                if v[1] > 0:
                    recipient = '自身' if v[0] == 'self' else f'使{target(v[0])}'
                    out.append(f'给予你{v[1] * count}层{label}' if v[0] == 'player'
                               else f'{recipient}获得{v[1] * count}层{label}')
                elif v[1] < 0:
                    out.append(f'{target(v[0])}的{label}减少{-v[1] * count}层')
            elif kind == 'card':
                pile = {'draw': '抽牌堆', 'discard': '弃牌堆', 'exhaust': '消耗堆', 'hand': '手牌'}.get(v[1])
                if pile is None:
                    issues.add(f'{v[0]} 的目的牌堆缺失')
                out.append(f'将{count}张{name("card", v[0])}加入你的{pile or "牌堆（去向未确认）"}')
            elif kind == 'spawn':
                out.append(f'召唤{v[1] * count}个{name("monster", v[0])}')
            elif kind == 'affliction':
                out.append(f'使你的{v[2]}张牌各获得{v[1]}层{name("affliction", v[0])}')
            elif kind == 'gold':
                out.append(f'夺走你{v[0]}金币' if v[0] > 0 else f'你获得{-v[0]}金币')
            elif kind == 'stolen':
                out.append(f'偷走你的{name("card", v[0])}')
            elif kind == 'max_hp':
                out.append(f'最大生命从{v[0]}变为{v[1]}')
            elif kind == 'death':
                out.append('然后自身死亡' if out else '自身死亡')
            elif kind == 'escape':
                out.append('逃跑并离场')
        return out


CONDITIONS = {
    'CanLay': '还有空位可以产卵', '!CanLay': '没有空位可以产卵',
    'CanFabricate': '还能制造单位', '!CanFabricate': '不能再制造单位',
    'HasAmalgamDied': '火炬头聚合体已死亡', '!HasAmalgamDied': '火炬头聚合体仍存活',
    'GetAllyCount() > 0': '有存活友军', 'GetAllyCount() == 0': '没有存活友军',
    'Respawns < 2': '已重生不足2次', 'Respawns >= 2': '已重生2次',
    '_curseOfKnowledgeCounter < 3': '知识诅咒使用不足3次', '_curseOfKnowledgeCounter >= 3': '知识诅咒已使用3次',
    'HasBeetleCharged || base.Creature.CurrentHp >= base.Creature.MaxHp / 2': '已用过甲虫冲锋或生命不少于一半',
    '!HasBeetleCharged && base.Creature.CurrentHp < base.Creature.MaxHp / 2': '生命低于一半且尚未用过甲虫冲锋',
}


def condition(value: str) -> str:
    if value in CONDITIONS:
        return CONDITIONS[value]
    if value.endswith('.IsAlone'):
        return '单独出现'
    if value.endswith('.IsFront'):
        return '不在最前位' if value.startswith('!') else '处在最前位'
    if match := re.search(r'SlotName == "(\w+)"', value):
        slot = match[1]
        number = {'first': '1', 'second': '2', 'third': '3', 'fourth': '4'}.get(slot, slot[-1])
        return f'处在第{number}个指定站位'
    return '条件未核实'


def pattern(row: dict, names: dict[str, str], opening: dict) -> tuple[str, list[str]]:
    data = row.get('attack_pattern') or {}
    states = {s['id']: s for s in data.get('states') or ()}
    for state in tuple(states.values()):
        if state.get('move_id'):
            states.setdefault(state['move_id'], state)
    state = states.get(data.get('initial_move'))
    if not state:
        beginnings = {states.get(m, {}).get('id', m) for _, m, _ in opening.get('0', [])}
        if len(beginnings) == 1:
            state = states.get(next(iter(beginnings)))
    chain = []
    seen = {}
    while state and state.get('move_id') in names:
        if state['id'] in seen:
            i = seen[state['id']]
            loop = '→'.join(chain[i:])
            prefix = f'第1回合：{chain[0]}；之后' if i == 1 else f'开场依次：{"→".join(chain[:i])}；之后' if i else ''
            return prefix + f'循环：{loop}', []
        seen[state['id']] = len(chain)
        chain.append(names[state['move_id']])
        state = states.get(state.get('next'))
    text = [f'第1回合：{chain[0]}' if len(chain) == 1 else f'开场依次：{"→".join(chain)}'] if chain else []
    branches = list({s['id']: s for s in states.values() if s['type'] != 'move'}.values())
    if state is not None and state in branches:
        branches.remove(state)
        branches.insert(0, state)
    for node in branches:
        if not node['branches']:
            continue
        options = []
        for b in node['branches']:
            label = names.get(b['move_id'], '（分支终点未核实）')
            if c := b['condition']:
                label += f'（{condition(c)}）'
            if b['weight'] is not None:
                label += f'（权重{b["weight"]:g}'
                restriction = {'CannotRepeat': '、不可连续重复', 'UseOnlyOnce': '、只可用一次',
                               'CanRepeatXTimes': f'、最多连用{b["max_times"]}次'}.get(b['repeat'], '')
                label += restriction + '）'
            options.append(label)
        text.append(('随机抽取（只在合资格选项间按权重分配）' if node['type'] == 'random' else '按条件选择')
                    + '：' + '／'.join(options))
    if not branches and not text and len(names) == 1:
        return '每回合：' + next(iter(names.values())), []
    gaps = []
    if any(not s['branches'] for s in branches) or not text or (chain and state is None and len(names) > len(chain)):
        gaps.append('部分转移条件、权重或后续行动未核实')
        text.extend(gaps)
    return '；'.join(text), gaps


def match_moves(row: dict, term: dict, observed: dict, override: dict) -> list[tuple[dict, list[str]]]:
    aliases = {m['engine_move']: {m['state_id'], *m['engine_aliases']} for m in term.get('moves', ())}
    remaining = set(observed)
    matches = []
    for m in row.get('moves') or ():
        mid = m['id']
        ids = {mid, mid + '_MOVE', *aliases.get(mid, ()), *override.get(mid, ())}
        selected = sorted(remaining & ids)
        remaining.difference_update(selected)
        matches.append((m, selected))
    for mid in sorted(remaining):
        matches.append(({'id': mid, 'name': {'zhs': ''}}, [mid]))
    return matches


def choose(samples: list[dict], intent: str) -> dict:
    def score(s: dict) -> tuple:
        es = s['effects']
        damage = next((i for i in s['intents'] if i['kind'] in {'Attack', 'DeathBlow'}), {})
        return ('Heal' in intent and not any(e[0] == 'heal' for e in es),
                'Summon' in intent and not any(e[0] == 'spawn' for e in es),
                'Escape' in intent and not any(e[0] == 'escape' for e in es),
                not bool(es), s['context'][0] == 'forced', bool(damage.get('modifiers')),
                abs(s['context'][-1]), s['context'][3])
    return min(samples, key=score)


def missing_effect(intent: str, values: dict[int, list[list]]) -> list[str]:
    expected = {'Attack': 'damage', 'Defend': 'block', 'Buff': 'power', 'Debuff': 'power', 'Status': 'card',
                'Summon': 'spawn', 'Heal': 'heal', 'Escape': 'escape', 'CardDebuff': 'affliction'}
    kinds = {e[0] for v in values.values() for e in v}
    return [f'预期效果「{k}」未在选用样本中观测到' for k in intent.split(' + ')
            if k in expected and expected[k] not in kinds]


def render_move(row: dict, move: dict, ids: list[str], observed: dict, locals_: Local, note: dict) -> dict:
    refs: set[str] = set(note.get('refs', ()))
    issues: set[str] = set()
    samples: dict[int, list[dict]] = {}
    for sid in ids:
        for asc, values in observed[sid].items():
            samples.setdefault(int(asc), []).extend(values)
    chosen = {asc: choose(ss, move.get('intent') or '') for asc, ss in samples.items()}
    by_asc = {asc: s['effects'] for asc, s in chosen.items()}
    display = {}
    for asc, es in by_asc.items():
        base = next((i for i in chosen[asc]['intents'] if i['kind'] in {'Attack', 'DeathBlow'}), {})
        modifier = 0
        if ('effective_amount' in base and base.get('amount') is not None
                and any(e[:2] == ['damage', 'player'] and e[2] == base['effective_amount'] for e in es)):
            modifier = base['effective_amount'] - base['amount']
        display[asc] = locals_.render(es, refs, issues, modifier)
    issues.update(missing_effect(move.get('intent') or '', by_asc))
    evidence_exception = NON_ACTIONS.get((row['id'], move['id']))
    if len(samples) != 11 and not evidence_exception:
        issues.add('进阶' + spans(sorted(set(range(11)) - samples.keys())) + '未观测到该行动')
    title = clean(move['name']['zhs'])
    if not title:
        title = note.get('label') or '无正式名称的行动'
    text = effect_bands(display)
    if not text and not note.get('text'):
        if samples and (move.get('intent') in {'Sleep', 'Stun'} or all(
            s['intents'] and all(i['kind'] in {'Sleep', 'Stun'} for i in s['intents']) for s in chosen.values()
        )):
            text = '本次行动不攻击；睡眠或眩晕等状态的变化另行结算'
        else:
            issues.add('实跑未记录可归属的效果')
    if note.get('replace'):
        text = note['text']
    elif note.get('text'):
        text = '；'.join(filter(None, (text, note['text'])))
    issues.difference_update(note.get('resolves', ()))
    if issues:
        text += ('；' if text else '') + '待核实：' + '、'.join(sorted(issues))
    text = re.sub(r'(?<![\u4e00-\u9fff])攻击(\d+)(?:×(\d+))?',
                  lambda m: f'对你造成{m[1]}点伤害' + (f'{m[2]}次' if m[2] else ''), text)
    return {'id': move['id'], 'name': title, 'effect': text, 'references': sorted(refs), 'observed_ascensions': sorted(samples),
            'by_ascension': {str(a): es for a, es in sorted(by_asc.items())},
            'engine_ids': ids, 'sources': note.get('sources', []), 'gaps': sorted(issues),
            'evidence_exception': evidence_exception, 'index': bool(move['name']['zhs'])}


def render(raw: dict) -> dict:
    notes = load('encyclopedia_notes')
    locals_ = Local()
    terms = {m['monster']: m for m in load('terms')['move_map']}
    power_overrides = notes.get('descriptions', {}).get('powers', {})
    power_text = {key(r['id']): power_overrides.get(r['id'], clean(r['desc']['zhs'])) for r in load('powers')}
    power_text.update({key(pid): r['text'] for pid, r in notes.get('terms', {}).get('power', {}).items()})
    out = {}
    for row in load('monsters'):
        mid = row['id']
        r = raw['monsters'][mid]
        note = notes.get('monsters', {}).get(mid, {})
        moves = [render_move(row, m, ids, r['moves'], locals_, note.get('moves', {}).get(m['id'], {}))
                 for m, ids in match_moves(row, terms.get(mid, {}), r['moves'], note.get('aliases', {}))]
        names = {m['id']: m['name'] for m in moves}
        for m in moves:
            names.update({sid: m['name'] for sid in m['engine_ids']})
        action, action_gaps = pattern(row, names, r['opening'])
        if 'pattern' in note:
            action, action_gaps = note['pattern'], []
        sources = list(note.get('sources', ()))
        passive = list(note.get('passive', ()))
        if mid in PATTERNS:
            source, action, extra = PATTERNS[mid]
            action_gaps = []
            sources.append('sts2-content/src/monsters/' + source + '＋核对行动顺序、分支和联动。')
            if extra:
                passive.append(extra)
        refs = set(note.get('refs', ()))
        issues: set[str] = set(action_gaps)
        by_asc: dict[int, dict] = {}
        for asc, variants in r['opening'].items():
            powers: dict = {}
            for _, _, ps in variants:
                for pid, amount in ps:
                    powers.setdefault(pid, set()).add(amount)
            by_asc[int(asc)] = powers
        innate = []
        for pid in sorted({p for ps in by_asc.values() for p in ps}):
            label = locals_.name('power', pid, refs, issues)
            amounts = {a: '／'.join(str(n) for n in sorted(ps[pid])) for a, ps in by_asc.items() if pid in ps}
            description = power_text.get(key(pid))
            if not description:
                issues.add(f'{label}缺效果描述')
            innate.append(f'{label} {bands(amounts)}层' + (f'：{description}' if description else ''))
        hp = hp_text(row.get('hp') or {})
        if not hp:
            amounts = {int(a): '–'.join(map(str, sorted({min(v[0] for v in variants), max(v[0] for v in variants)})))
                       for a, variants in r['opening'].items() if variants}
            hp = '生命（实跑观测）：' + bands(amounts) if amounts else '生命未收录'
            if not amounts:
                issues.add('生命未收录')
        record = {'hp': note.get('hp', hp), 'opening': note.get('opening', innate),
                  'pattern': action, 'moves': moves, 'passive': passive, 'sources': sources,
                  'hp_bands': row.get('hp') or {}, 'opening_by_ascension': r['opening'],
                  'references': sorted(refs), 'gaps': sorted(issues)}
        out[mid] = record
    return {'engine': raw['engine'], 'monsters': out, 'run_errors': raw['errors']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=release_path('RENDER_COMBAT_ENCYCLOPEDIA_OUTPUTS_ENCYCLOPEDIA_ENEMY_RUNS_JSON', 'outputs/encyclopedia/enemy_runs.json'))
    args = parser.parse_args()
    output = render(json.loads(args.runs.read_text()))
    # 分档的观测事件是每个招式的证据，按进阶紧凑写出，避免把日志放进局内文本。
    text = json.dumps(output, ensure_ascii=False, indent=2)
    text = re.sub(r'(^( +)"(?:by_ascension|opening_by_ascension)": )(\{\n.*?\n\2\})',
                  lambda m: m[1] + json.dumps(json.loads(m[3]), ensure_ascii=False, separators=(',', ':')),
                  text, flags=re.DOTALL | re.MULTILINE)
    (DB / 'encyclopedia_enemies.json').write_text(text + '\n')


if __name__ == '__main__':
    main()
