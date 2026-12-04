"""回合标记核验与重复签名测算；不改变语料。"""
import hashlib
import json
import re
from collections import Counter, defaultdict

from scripts.combat_turn_preview import card_name, target_ref

ROUND_LINE = re.compile(r'^第(?P<number>\d+)回合(?P<suffix>[^|]*)\|本场已掉', re.MULTILINE)


def round_mark(board, text, extra, *, opening=False):
    matches = list(ROUND_LINE.finditer(text))
    if len(matches) != 1:
        raise ValueError('原生状态页没有唯一回合标题')
    suffix = matches[0]['suffix']
    number = int(matches[0]['number'])
    return Counter({'回合标题页': 1, '带额外标志页': int(suffix == '（额外）'),
                    '开场额外回合': int(opening and suffix == '（额外）'),
                    '引擎额外回合开场': int(opening and extra),
                    '普通页误标额外': int(suffix == '（额外）' and not extra),
                    '真实额外开场漏标': int(opening and extra and suffix != '（额外）'),
                    '回合号不符': int(number != board.view['turn']),
                    '开场待选择有后缀': int(board.turn_start_choice and board.choice_kind is not None and suffix not in ('', '（额外）'))})


def step_signature(step):
    b, k = step.before, step.key
    if k[0] == 'play':
        return '出牌', card_name(b.view['hand'][k[1]]), target_ref(b, k)
    if k[0] == 'choose':
        return '选择', sorted(card_name(b.view['pending_choice']['options'][i]) for i in k[1])
    if k[0] in {'potion', 'discard_potion'}:
        name = next(p['name'] for p in b.view['player']['potions'] if p['slot'] == k[1])
        return k[0], name, target_ref(b, k) if k[0] == 'potion' else None
    return '结束回合',


def signature(turn):
    # 用出处标题中的公开名字，忽略动态数值、楼层、种子及牌号排列。
    raw = json.dumps([turn['hand_names'], turn['enemy_names'], turn['teacher_items']], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode()).hexdigest()


def cap_three(items):
    """同一簇最多三段；簇内预留给全库最罕见的特征，哈希平局。"""
    groups = defaultdict(list)
    before = Counter()
    for key, identifier, labels in items:
        groups[key].append((identifier, labels))
        before.update(labels)
    after = Counter()
    sizes = Counter(map(len, groups.values()))
    kept = 0
    for cluster in groups.values():
        used = Counter()
        for _ in range(min(3, len(cluster))):
            def priority(item, used=used):
                identifier, labels = item
                rarity = sum(1 / (before[label] * (1 + 5 * used[label])) for label in labels if not label.startswith('房型：'))
                return -rarity, hashlib.sha256(identifier.encode()).digest()

            item = min(cluster, key=priority)
            cluster.remove(item)
            after.update(item[1])
            used.update(item[1])
            kept += 1
    return {'signatures': len(groups), 'rows': sum(k * v for k, v in sizes.items()), 'sizes': dict(sorted(sizes.items())),
            'retained': kept, 'before': before, 'after': after}
