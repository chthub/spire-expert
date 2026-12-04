"""把局内百科导出为知识实体 JSONL，不导出轨迹、查询或评测样本。"""
from __future__ import annotations

import json
from collections import defaultdict, deque

from scripts.render_combat_encyclopedia import Local, key
from sim import combat_encyclopedia as book

PATH = book.DB / 'encyclopedia.jsonl'


def data_rows() -> list[dict]:
    mechanics: dict = defaultdict(deque)
    locals_ = Local()
    notes = book.load('encyclopedia_notes')
    for file, kind in book.CATEGORIES.items():
        for raw in book.load(file):
            name = raw['name']['zhs']
            rid = raw['id']
            if file == 'monsters':
                rec = book.enemy_data()[rid]
                fields = {'hp': rec['hp_bands'], 'opening_by_ascension': {}, 'pattern': rec['pattern'],
                          'passives': rec['passive'], 'moves': [m['id'] for m in rec['moves']], 'gaps': rec['gaps']}
                for asc, variants in rec['opening_by_ascension'].items():
                    fields['opening_by_ascension'][asc] = sorted({(
                        hp, tuple((locals_.names.get(('power', key(p)), '名称未核实'), n) for p, n in ps)
                    ) for hp, _, ps in variants})
                mechanics[name, kind].append({'id': rid, **fields})
                for move in rec['moves']:
                    tiers = {}
                    for asc, events in move['by_ascension'].items():
                        tiers[asc] = {'rendered_effects': locals_.render(events, set(), set()),
                                      'observed_events': events}
                    mechanics[move['name'], f'招式·{name}'].append({
                        'id': f'{rid}:{move["id"]}', 'enemy': name, 'effect_by_ascension': tiers,
                        'observed_ascensions': move['observed_ascensions'], 'gaps': move['gaps'],
                        'evidence_exception': move['evidence_exception'], 'references': move['references'],
                    })
            else:
                out = {'id': rid, 'ascension': None}
                if file == 'cards':
                    out['card'] = {k: raw.get(k) for k in ('cost', 'upgraded_cost', 'star_cost', 'x_cost', 'vars', 'vars_upgraded')}
                if scope := notes.get('random_scope', {}).get(file, {}).get(rid):
                    out['random_scope'] = scope
                mechanics[name, kind].append(out)
    for raw in book.load('encounters'):
        if raw['id'] in notes.get('encounters', {}):
            mechanics[book.clean(raw['zhs']['name']), '遭遇'].append({
                'id': raw['id'], 'ascension': None,
                'monsters': [m['name'] for m in raw['zhs']['monsters']],
            })
    rows = []
    for entry in book.entries():
        kind = entry.category.partition('·')[0]
        queue = mechanics[entry.name, entry.category]
        fields = queue.popleft() if queue else {'ascension': None}
        rows.append({'schema': 1, 'game_version': 'v0.111.0', 'category': kind, 'name': entry.name,
                     'fields': fields, 'text': entry.text()})
    # 无官方标题的行动也随父级挂接；不把说明性标签当作官方可查询名称。
    for (name, kind), queue in mechanics.items():
        if kind.startswith('招式·'):
            for fields in queue:
                mid, _, move_id = fields['id'].partition(':')
                move = next(m for m in book.enemy_data()[mid]['moves'] if m['id'] == move_id)
                rows.append({'schema': 1, 'game_version': 'v0.111.0', 'category': '招式', 'name': None,
                             'fields': {**fields, 'label': name}, 'text': book.Entry(name, kind, move['effect']).text()})
    return rows


if __name__ == '__main__':
    PATH.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n' for row in data_rows()))
