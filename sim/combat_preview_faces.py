"""回合预览专用的牌面文字和遮蔽数值探针。"""
from __future__ import annotations

import re
from importlib import import_module
from typing import Any

DAMAGE = re.compile(r'(?P<value>-?\d+)点(伤害|生命值伤害)')
BLOCK = re.compile(r'(?P<value>-?\d+)点格挡')
DEV_TEXT = re.compile(r'；?(?:未悬停目标牌面值[^；]*|基础(?:伤害|格挡)\d+（非最终预览）)')
AFFIX = re.compile(r'；?\s*(?:附魔|侵蚀)[:：]\s*([^；×]+)(?:×(\d+))?(?:；([^；]+))?')
DUP_PUNCT = re.compile(r'([。！？])\s*[。；;]+')
PLACEHOLDER = re.compile(r'\{[^{}]+\}|\b(?:XXX|TODO)\b|\[blue\]|\[/blue\]')


def clean_face(desc: str) -> str:
    desc = re.sub(r'基础效果(?:（伤害非最终值）)?：', '', DEV_TEXT.sub('', desc))

    def affix(m: re.Match) -> str:
        name, count, effect = m.groups()
        effect = (effect or '').rstrip('。')
        if count:
            # 只替换附魔说明中的量；卡牌自己的 X 费仍是规则本身。
            effect = re.sub(r'(?<![A-Za-z])X(?![A-Za-z])', count, effect)
        if name == '迅速':
            effect = effect.removeprefix('你')
        return f'〔{name}{count or ""}{"：" + effect if effect else ""}〕'

    desc = AFFIX.sub(affix, desc)
    desc = DUP_PUNCT.sub(r'\1', desc)
    return ' '.join(desc.split()).strip('； ')


def put_value(desc: str, pattern: re.Pattern, value: int, suffix: str) -> str:
    def replace(m: re.Match) -> str:
        start, end = m.span('value')
        return m[0][:start - m.start()] + str(value) + m[0][end - m.start():]

    result, changed = pattern.subn(replace, desc, count=1)
    return result if changed else f'{desc}｜{suffix}'.lstrip('｜')


def probe(cs: Any, raw: dict, index: int, actions: list[dict]) -> tuple[dict[int, int], int | None, bool]:
    """只有不读随机流的试打可以公布；副本来自 belief_view，绝不推进真局。"""
    engine: Any = import_module('sts2_rs')
    card = raw['deck']['hand'][index]['id']
    damage: dict[int, int] = {}
    blocks: list[int] = []
    random = False
    for a in actions:
        mapped = {'action': 'play', 'card_index': index, 'target_index': a.get('target_index')}
        belief = cs.belief_view(0)
        before = belief.rng_fingerprint()
        check = belief.clone()
        status = check.apply_step(mapped)
        if status in {'illegal_play', 'invalid_target'}:
            continue
        if check.rng_fingerprint() != before:
            random = True
            continue
        manager = engine.RunManager(seed=0, character=raw['player']['class'], ascension_level=10, game_version=cs.game_version)
        manager.debug_enter_combat(belief, 'monster')
        lookup = {e['uid']: i for i, e in enumerate(engine.state_to_dict(manager.combat_state())['encounter'])}
        manager.set_record_combat_log(True)
        manager.take_action({'action': 'play_card', 'hand_idx': index, 'target_index': a.get('target_index')})
        if manager.combat_log_dropped():
            raise RuntimeError('试打事件溢出')
        hit: dict[int, int] = {}
        block = None
        for e in manager.combat_log():
            if (e.get('source') or {}).get('id') != card:
                continue
            if e['kind'] == 'damage' and e['receiver']['kind'] == 'monster' and e['receiver']['uid'] in lookup:
                # 球激发也可能被标在同一张牌下；基础攻击由玩家／奥斯提造成。
                dealer = e.get('dealer') or {}
                if dealer.get('kind') not in {'player', 'ally', 'osty'} and dealer.get('id') != 'OSTY':
                    continue
                hit.setdefault(lookup[e['receiver']['uid']], e['blocked'] + e['unblocked'])
            elif e['kind'] == 'block' and e['receiver']['kind'] == 'player' and block is None:
                block = e['amount']
        damage.update(hit)
        if block is not None:
            blocks.append(block)
    return damage, blocks[0] if blocks and len(set(blocks)) == 1 else None, random
