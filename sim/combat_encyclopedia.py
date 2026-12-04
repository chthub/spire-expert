"""v0.111.0 静态百科；不接收战斗状态，也不访问网络。"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from typing import Any

from gamedb.game_loc import strip_markup
from release_config import path

DB = path('CONTENT_DB', 'gamedb/public/v0.111.0')
LIMIT = 8
CATEGORIES = {'cards': '卡牌', 'relics': '遗物', 'potions': '药水', 'powers': '能力与状态', 'monsters': '敌人'}
TERMS = {'keywords': '关键词', 'intents': '意图', 'orbs': '充能球', 'afflictions': '侵蚀', 'enchantments': '附魔'}
INTENTS = {
    'ATTACK': ('攻击', '敌人将造成伤害；数字是每击伤害，×后是次数，等号后是合计。'),
    'BUFF': ('强化', '敌人将给予自己或友军强化；图标不说明状态或层数。'),
    'CARD_DEBUFF': ('侵蚀卡牌', '敌人将对你的牌施加侵蚀；图标不说明种类或影响哪些牌。'),
    'DEATH_BLOW': ('濒死一击', '敌人会在自己的行动中攻击，然后自毁。'),
    'DEBUFF': ('施加负面效果', '敌人将对你施加负面效果；图标不说明种类或层数。'),
    'DEBUFF_STRONG': ('强力负面效果', '敌人将对你施加强力负面效果；图标不说明种类或层数。'),
    'DEFEND': ('防御', '敌人将获得或分配格挡；有数字时显示预计数值。'),
    'ESCAPE': ('逃跑', '敌人将离开战斗；是否带走被盗物品取决于敌人的机制。'),
    'HEAL': ('治疗', '敌人将回复自己或友军的生命；有数字时显示预计数值。'),
    'SLEEP': ('睡眠', '该敌人当前不行动；何时醒来取决于敌人的机制。'),
    'STATUS': ('塞入状态牌', '敌人将把状态牌加进你的手牌或牌堆；图标不说明牌名、张数或去向。'),
    'STUN': ('眩晕', '敌人将跳过这次行动；后续招式取决于敌人的机制。'),
    'SUMMON': ('召唤', '敌人将尝试叫来其他单位；名称、数量及条件由具体招式决定。'),
    'UNKNOWN': ('未知', '界面未公开招式的具体效果。'),
}
INTENT_FALLBACKS = {
    '未知意图': '模拟器未提供可识别的意图类别。',
    '无': '界面没有显示这名敌人的意图。',
    '攻击（伤害未知）': '能确定敌人将攻击，界面没有提供每击伤害。',
    '濒死一击（伤害未知）': '敌人将攻击后自毁，界面没有提供每击伤害。',
}
INTENT_HINT = '可查敌人名或已知招式名看具体效果。'


@dataclass(frozen=True)
class Entry:
    name: str
    category: str
    description: str
    details: str = ''

    def text(self) -> str:
        description, _, details = annotated(self).partition('\n')
        first = f'{self.name}|{self.category}|{description}'
        return first + ''.join(f'\n  {line}' for line in details.splitlines())


def clean(value: str | None) -> str:
    return ' '.join(strip_markup(value or '').split()).replace('|', '｜')


def load(name: str) -> Any:
    source = DB / f'{name}.json'
    # 两份人工整理的附加注记不属于九张基础表。
    if name in {'encyclopedia_notes', 'encyclopedia_enemies'} and not source.is_file():
        return {'monsters': {}, 'descriptions': {}}
    return json.loads(source.read_text(encoding='utf-8'))


def cost_text(cost: int | str | None, *, x_cost: bool = False) -> str:
    if x_cost or cost == 'X':
        return 'X费'
    if isinstance(cost, int) and cost < 0:
        return '不可打出'
    return '费用未收录' if cost is None else f'{cost}费'


def card_entry(row: dict, roles: dict[str, str], keywords: dict[str, str]) -> Entry:
    desc = row['desc']['zhs']
    cost = cost_text(row.get('cost'), x_cost=row.get('x_cost', False))
    if row.get('star_cost'):
        cost += f"＋{row['star_cost']}辉星"
    meta = [cost, row['type_zhs'], row['rarity_zhs'], roles.get(row['character']), *row.get('keywords_zhs', [])]
    description = '，'.join(dict.fromkeys(x for x in meta if x)) + '；' + (clean(desc.get('base')) or '只有列出的关键词效果。')
    changes = []
    if (new_cost := row.get('upgraded_cost')) is not None and new_cost != row.get('cost'):
        changes.append(f'费用改为{cost_text(new_cost)}')
    for field, enabled in (row.get('upgrade') or {}).items():
        mode, _, key = field.partition('_')
        if enabled and mode in {'add', 'remove'} and key.upper() in keywords:
            changes.append(('获得' if mode == 'add' else '失去') + keywords[key.upper()])
    if (upgraded := clean(desc.get('upgraded'))) and upgraded != clean(desc.get('base')):
        changes.append(upgraded)
    if not changes and (row.get('upgrade') or row.get('upgraded_cost') is not None):
        changes.append('无其他已收录的牌面差异')
    return Entry(clean(row['name']['zhs']), '卡牌', description, '升级：' + '；'.join(changes) if changes else '')


def hp_text(hp: dict) -> str:
    def bounds(low: int | None, high: int | None) -> str:
        if low is None:
            return f'至{high}' if high is not None else ''
        return f'{low}–{high}' if high is not None and high != low else str(low)

    normal = bounds(hp.get('min'), hp.get('max'))
    high = bounds(hp.get('min_ascension'), hp.get('max_ascension'))
    if normal and high and normal != high:
        return f'生命：进阶0–7 {normal}；进阶8–10 {high}'
    if normal:
        return f'生命：进阶0–10 {normal}'
    return f'生命：进阶8–10 {high}' if high else ''


@cache
def enemy_data() -> dict:
    records = load('encyclopedia_enemies')['monsters']
    notes = load('encyclopedia_notes')['monsters']
    # These combat-economy notes are settlement explanations, independent of
    # the measured damage bands in the generated encyclopedia data.
    for ident in ('GREMLIN_MERC', 'FAT_GREMLIN'):
        if ident not in notes or ident not in records:
            continue
        extra = notes[ident]
        record = records[ident]
        record['passive'] = list(dict.fromkeys([*record['passive'], *extra['passive']]))
        for move in record['moves']:
            if override := extra['moves'].get(move['id']):
                move['effect'] = override['text']
    return records


@cache
def power_description(ident: str) -> str:
    notes = load('encyclopedia_notes')['descriptions'].get('powers', {})
    if ident in notes:
        return notes[ident]
    return next((clean(row['desc']['zhs']) for row in load('powers') if row['id'] == ident), '')


def enemy_entries(row: dict) -> list[Entry]:
    name = clean(row['name']['zhs'])
    data = enemy_data().get(row['id'])
    if data is None:
        titles = []
        for move in row.get('moves', ()):
            title = move.get('name', {})
            title = title.get('zhs', '') if isinstance(title, dict) else title
            if title:
                titles.append(clean(title))
        return [Entry(name, '敌人', hp_text(row.get('hp', {})), '招式：' + '、'.join(dict.fromkeys(titles)) if titles else '')]
    details = []
    if data['opening']:
        details.append('开场：' + '；'.join(data['opening']))
    if data['pattern']:
        details.append('行动规律：' + data['pattern'])
    details.extend(f"{m['name']}：{m['effect']}" for m in data['moves'])
    details.extend('被动机制：' + text for text in data['passive'])
    return [Entry(name, '敌人', data['hp'], '\n'.join(details)),
            *(Entry(m['name'], f'招式·{name}', m['effect']) for m in data['moves'] if m['index'])]


def intent_entries(misc: dict) -> list[Entry]:
    result = []
    for row in misc['intents']:
        label, explanation = INTENTS[row['id']]
        result.append(Entry(clean(row['zhs']['name']), '意图', explanation + INTENT_HINT))
        if label != row['zhs']['name']:
            result.append(Entry(label, '意图', explanation + INTENT_HINT))
    return result + [Entry(label, '意图', text + INTENT_HINT) for label, text in INTENT_FALLBACKS.items()]


@cache
def entries() -> tuple[Entry, ...]:
    misc = load('misc')
    notes = load('encyclopedia_notes')
    roles = {c['id'].lower(): clean(c['zhs']['name']) for c in misc['characters']}
    keywords = {c['id']: clean(c['zhs']['name']) for c in misc['keywords']}
    result = []
    for file, category in CATEGORIES.items():
        overrides = notes.get('descriptions', {}).get(file, {})
        scopes = notes.get('random_scope', {}).get(file, {})
        for row in load(file):
            scope = f' 随机范围：{scopes[row["id"]]}。' if row['id'] in scopes else ''
            if file == 'cards':
                entry = card_entry(row, roles, keywords)
                if row['id'] in overrides:
                    entry = Entry(entry.name, category, entry.description.split('；', 1)[0] + '；' + overrides[row['id']], entry.details)
                result.append(Entry(entry.name, category, entry.description + scope, entry.details))
            elif file == 'monsters':
                result.extend(enemy_entries(row))
            else:
                result.append(Entry(clean(row['name']['zhs']), category,
                                    overrides.get(row['id'], clean(row['desc']['zhs']) or '描述未收录') + scope))
    for field, category in TERMS.items():
        if field == 'intents':
            result.extend(intent_entries(misc))
            continue
        for row in misc.get(field, ()):
            if zh := row.get('zhs'):
                desc = notes.get('descriptions', {}).get(field, {}).get(row['id'], clean(zh.get('description')))
                result.append(Entry(clean(zh['name']), category, desc or '描述未收录'))
    for row in load('encounters'):
        if description := notes.get('encounters', {}).get(row['id']):
            result.append(Entry(clean(row['zhs']['name']), '遭遇', description))
    for kind, rows in notes.get('terms', {}).items():
        category = {'power': '能力与状态', 'affliction': '侵蚀', 'card': '卡牌', 'keyword': '关键词'}[kind]
        result.extend(Entry(row['name'], category, row['text']) for row in rows.values())
    return tuple(result)


# 这些词作普通语法成分时不标；已明确用于招式标题或行动序列时仍可标。
COMMON_WORDS = frozenset(['无', '攻击', '治疗', '逃跑', '熟睡', '强化', '状态', '防御', '回复', '策略', '消耗', '保留', '技能', '能力', '沉睡', '自身', '未知', '突然', '等待', '手', '手牌', '目标', '循环', '召唤', '死亡', '炸弹', '选择', '冲撞', '格挡'])


def reference_pattern() -> re.Pattern:
    return compile_reference_pattern(entries())


@cache
def compile_reference_pattern(rows: tuple[Entry, ...]) -> re.Pattern:
    names = {entry.name for entry in rows if entry.name}
    # 用最长名称优先，避免把「烟雾弥漫」切成「烟雾」。常用词在上下文中另判。
    return re.compile('|'.join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n))) or r'(?!)')


@cache
def annotated(entry: Entry) -> str:
    seen = {entry.name}
    body = entry.description + ('\n' + entry.details if entry.details else '')

    enemy_moves = set()
    if entry.category == '敌人':
        enemy_moves = {line.partition('：')[0] for line in entry.details.splitlines()} - {'开场', '行动规律', '被动机制'}

    def mark(match: re.Match) -> str:
        name = match[0]
        at = match.start()
        if name in COMMON_WORDS:
            prior = body[max(0, at - 20):at]
            next_char = body[match.end():match.end() + 1]
            in_sequence = ('行动规律：' in body[body.rfind('\n', 0, at) + 1:at] and name in enemy_moves
                           and next_char in '→；，。' and next_char != '')
            explicit = (prior.endswith(('层', '关键词：', '状态：', '张')) or name in enemy_moves
                        and (in_sequence or prior.endswith(('使用', '用', '回合：', '→'))))
            if not explicit:
                return name
        if name in seen:
            return name
        seen.add(name)
        return f'【{name}】'

    return reference_pattern().sub(mark, body)


@dataclass(frozen=True)
class Index:
    rows: tuple[Entry, ...]
    names: tuple[str, ...]
    bodies: tuple[str, ...]
    exact: dict[str, list[int]]
    by_character: dict[str, set[int]]
    char_counts: tuple[Counter, ...]
    aliases: dict[str, str]
    hints: dict[str, tuple[str, ...]]


@cache
def make_index(rows: tuple[Entry, ...]) -> Index:
    names = tuple(e.name.casefold() for e in rows)
    bodies = tuple((e.description + '\n' + e.details).casefold() for e in rows)
    exact: dict = defaultdict(list)
    char_index: dict = defaultdict(set)
    counts = tuple(characters(n) for n in names)
    for idx, (name, cs) in enumerate(zip(names, counts, strict=True)):
        exact[name].append(idx)
        for char in cs:
            char_index[char].add(idx)
    notes = load('encyclopedia_notes')
    aliases = {k.casefold(): v.casefold() for k, v in notes.get('aliases', {}).items()}
    for i, row in enumerate(rows):
        if row.category in {'充能球', '能力与状态', '关键词'}:
            suffixes = ('充能球',) if row.category == '充能球' else ('状态', '能力') if row.category == '能力与状态' else ('关键词',)
            for suffix in suffixes:
                aliases.setdefault(names[i] + suffix, names[i])
    hints = {q.casefold(): tuple(names) for q, names in notes.get('hints', {}).items()}
    return Index(rows, names, bodies, exact, char_index, counts, aliases, hints)


def characters(text: str) -> Counter:
    return Counter(c for c in text if c.isalnum())


def similar(needle: str, index: Index, *, exclude: set[int] | None = None, limit: int = 5) -> str:
    chars = characters(needle)
    weights = {c: 1 / len(index.by_character[c]) ** 0.5 for c in chars if c in index.by_character}
    candidates = set().union(*(index.by_character[c] for c in weights)) - (exclude or set())
    preferred = [i for name in index.hints.get(needle, ()) for i in index.exact.get(name.casefold(), ())]
    candidates.difference_update(preferred)

    def rank(idx: int) -> tuple[float, int, int, int]:
        count = sum(min(n, index.char_counts[idx][c]) * weights.get(c, 0) for c, n in chars.items())
        name = index.names[idx]
        return (-count, abs(len(needle) - len(name)), len(name), idx)

    labels = list(dict.fromkeys(f'{index.rows[i].name}|{index.rows[i].category}'
                                for i in (*preferred, *sorted(candidates, key=rank))))
    return '无完全匹配，相近条目：\n' + '\n'.join(labels[:limit]) if labels and limit else '无匹配'


def encyclopedia(keyword: str) -> str:
    needle = keyword.strip().casefold()
    if not needle:
        return '无匹配'
    index = make_index(entries())
    canonical = needle if needle in index.exact else index.aliases.get(needle, needle)
    # 只剥去回合页常见的费用和升级后缀，不把任意文字映射到猜测的实体。
    if canonical not in index.exact:
        short = re.split(r'\s|[+＋|（(×]|(?<=\D)\d', canonical, maxsplit=1)[0]
        normal = index.aliases.get(short, short)
        if normal in index.exact:
            canonical = normal
    priority = {'充能球', '关键词'}
    if needle.endswith(('状态', '能力')) and needle != canonical:
        priority.add('能力与状态')
    exact = sorted(index.exact.get(canonical, ()), key=lambda i: index.rows[i].category not in priority)
    if not exact:
        # 无完全匹配时，短词只返回候选名称；完整的描述片段仍可查。
        hits = [i for i, text in enumerate(index.bodies) if needle in text]
        if needle in index.hints or not (len(needle) >= 6 and hits):
            return similar(needle, index)
    named, described = [], []
    for i, name in enumerate(index.names):
        if name == canonical:
            continue
        if needle in name:
            named.append(i)
        elif needle in index.bodies[i]:
            described.append(i)
    matches = exact + named + described
    lines = [index.rows[i].text() for i in matches[:LIMIT]]
    if len(matches) > LIMIT:
        lines.append(f'另有{len(matches) - LIMIT}条，请用更具体的关键词')
    return '\n'.join(lines) or '无匹配'
