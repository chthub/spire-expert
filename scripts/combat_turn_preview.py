"""只读重打老师战斗并排成回合对话；不向模型服务发请求。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from importlib import import_module
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

from jinja2 import TemplateError

from eval.input_metrics import common_prefix_length
from eval.token_count import DEFAULT_TOKENIZER, load_local_tokenizer
from scripts.combat_decision_trace import (
    ROOMS,
    SAMPLES,
    SIMS,
    PublicView,
    action_key,
    card_name,
    configure,
    read_entries,
    run_action,
)
from sim.combat_batch_checks import AUDIT, record_batch
from sim.combat_encyclopedia import encyclopedia, power_description
from sim.combat_preview_faces import (
    BLOCK,
    DAMAGE,
    REPEAT_DAMAGE,
    audit_public_text,
    calculation_face,
    clean_face,
    current_star_cost,
    probe,
    put_value,
)
from sim.combat_preview_names import PreviewPublicView, monster_display
from sim.combat_preview_visibility import Facing, enemy_stage, facing, revival_pending
from sim.combat_trigger_events import events_since
from sim.compact_relics import _CARRIED, relic_id
from sim.compact_view import _relic_text, format_plan_line
from sim.mapfmt import room_label

if TYPE_CHECKING:
    from sim.env import SpireEnv

DEFAULT_OUT = Path('log/提示词预览/局内回合对话预览.md')
DEFAULT_ENTRIES = release_path('COMBAT_TURN_PREVIEW_DATA_COMBAT_PRIOR_ENTRIES', 'data/combat_prior/entries')
DEFAULT_KEYS = (*SAMPLES, 'A_Silent_00_12')
MAX_CALLS_PER_TURN = 12
SYSTEM = '''你在打《杀戮尖塔2》的一个回合，用工具行动。
每次调用一个工具，读结果再继续；看到“新回合开始”或“战斗结束”时停止。'''


def tool_def(name: str, description: str, properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'parameters': {'type': 'object', **({'properties': properties} if properties else {}),
                           **({'required': list(required)} if required else {})}}}


TARGET = {'type': ['integer', 'string']}
NUMBER = {'type': 'integer'}
TOOLS = [
    tool_def('出牌', '按序打出手牌。',
             {'序列': {'type': 'array', 'description': '填牌号或[牌号,目标号]。',
                       'items': {'anyOf': [NUMBER, {'type': 'array', 'items': TARGET, 'minItems': 2, 'maxItems': 2}]}},
              '结束回合': {'type': 'boolean', 'default': False, 'description': '全部打完且未提前停下时结束回合。'}}, '序列'),
    tool_def('药水', '使用或丢弃一瓶药水。',
             {'药水': {**NUMBER, 'description': '当前药水行的栏位号。'},
              '动作': {'enum': ['使用', '丢弃'], 'default': '使用'},
              '目标': {**TARGET, 'description': '使用时的单体目标号。'}}, '药水'),
    tool_def('选择', '提交当前选择的编号。',
             {'选项': {'type': 'array', 'items': NUMBER}}, '选项'),
    tool_def('结束回合', '结算当前回合。', {}),
    tool_def('查看', '查看指定牌堆。', {'对象': {'enum': ['抽牌堆', '弃牌堆', '消耗堆']}}, '对象'),
    tool_def('百科', '按名称或关键词查询游戏规则。', {'关键词': {'type': 'string'}}, '关键词'),
]

FINISHED, CHOICE, REVEAL, INVALID, TERMINAL = ('执行完', '需要选择', '抽到新牌', '下一项不合法', '战斗结束')
RANDOM_REVEAL = '随机结果已揭晓'
NEW_TURN = '新回合开始'
STOP_REASONS = (FINISHED, NEW_TURN, REVEAL, CHOICE, INVALID, TERMINAL)
PREVIOUS_CALLS: dict[str, int] = dict(zip(DEFAULT_KEYS, (6, 6, 11, 24), strict=True))
PREVIOUS_OUTPUT: dict[str, int] = dict(zip(DEFAULT_KEYS, (165, 149, 270, 608), strict=True))
PREVIOUS_TOOL_TOKENS = 665  # 同一 tokenizer 的整场续接版实测值。

# 每种引擎选择都给出其公开用途；选项编号按当前可见菜单重编。
CHOICES = {
    'card_select': '选择卡牌', 'put_back': '放到抽牌堆顶', 'exhaust_pile': '选择消耗堆的牌',
    'add_generated_to_hand': '选择生成牌加入手牌',
    'add_generated_retained_to_hand': '选择生成牌加入手牌并赋予保留',
    'add_generated_free_to_hand': '选择生成牌加入手牌，本回合免费',
    'paels_tooth_stash': '选择牌组的牌暂存', 'upgrade_in_hand': '升级手牌',
    'add_from_draw_by_type': '从抽牌堆选牌加入手牌', 'add_from_discard_free': '从弃牌堆选牌加入手牌并变为免费',
    'discard_from_hand': '弃掉手牌', 'exhaust_from_hand': '消耗手牌',
    'entropy_transform': '熵：变化手牌', 'discard_from_hand_and_draw': '弃掉手牌并抽牌',
    'make_free_in_hand': '使手牌免费', 'monster_curse_select': '选择诅咒',
    'add_from_draw_to_hand': '从抽牌堆选牌加入手牌',
    'foregone_conclusion_from_draw': '从抽牌堆选牌，下回合加入手牌',
    'add_from_discard_to_hand': '从弃牌堆选牌加入手牌', 'apply_retain_in_hand': '赋予手牌保留',
    'apply_sly_in_hand': '赋予手牌奇巧', 'apply_ethereal_in_hand': '赋予手牌虚无',
    'transform_in_hand_to_minion_strike': '将手牌变化为爪牙攻击牌',
    'transform_in_hand_to_minion_sacrifice': '将手牌变化为爪牙牺牲牌',
    'transfigure_card_in_hand': '选择要变化的手牌', 'transform_draw_card_to_soul': '将抽牌堆的牌变化为灵魂',
    'transform_draw_cards_to_minion_dive_bomb': '变化抽牌堆中的牌',
    'clone_chosen_card_next_turn': '选择下回合复制的牌', 'retain_at_turn_end': '选择回合结束时保留的手牌',
    'auto_play_skill_from_hand': '选择自动打出的技能牌',
}
DISCOVERY = {key for key in CHOICES if key.startswith('add_generated_')} | {'monster_curse_select'}
PILES = {'抽牌（无序）': 'draw_pile', '弃牌': 'discard_pile', '消耗': 'exhaust_pile'}
SOURCES = {'draw': '抽牌堆', 'discard': '弃牌堆', 'exhaust': '消耗堆', 'hand': '手牌', 'play': '打出区'}
RANDOM_STREAMS = {
    'combat_targets': '随机目标', 'combat_card_generation': '随机生成／变化',
    'transformations': '随机生成／变化', 'combat_potion_generation': '随机生成／变化',
    'combat_energy_costs': '随机费用', 'combat_orbs': '随机充能球',
    'combat_card_selection': '随机选牌', 'monster_ai': '敌方随机行动／意图',
    'shuffle': '牌堆随机变动',
}
CATEGORIES = (
    '效果抽牌', '起手抽牌', '发现／生成选择', '已有牌选择',
    '生成牌', '自动打出', '随机目标', '随机生成／变化', '随机选牌', '随机费用', '随机充能球',
    '牌堆随机变动', '敌方随机行动／意图', '其他随机效果', '敌人退场／入场／复活',
    '公开牌堆位置变化', '公开行动阶段变化', '回合切换', '非法动作', '战斗终局',
)


def pack(items: Counter[str]) -> str:
    return ', '.join(f'{name}×{n}' if n != 1 else name for name, n in sorted(items.items()) if n) or '无'


def effects(who: dict[str, Any], *, omit: str = '') -> str:
    names = []
    for key in ('buffs', 'debuffs', 'other_effects'):
        for p in who.get(key, ()):
            if p['name'] == omit:
                continue
            n = p.get('amount')
            text = p['name'] + ('' if n is None else str(n))
            if (visible := p.get('display_amount')) is not None and visible != n:
                text += f'（图标{visible}）'
            names.append(text)
    return '、'.join(names) or '无'


def face(card: dict[str, Any], slots: dict[int, int], *, targets: list[str] | None = None, subset: bool = False) -> str:
    cost = '不可打出' if '不能被打出' in card.get('keywords', ()) else f"{card['cost']}费"
    if card.get('star_cost') not in (None, 0):
        cost += f"·{card['star_cost']}辉星"
    desc = clean_face(card['description'])
    for old, new in (('你最右侧的充能球', '你的1号充能球'), ('你最右侧的一个充能球', '你的1号充能球'),
                     ('你最左侧的充能球', '你的最后一个充能球')):
        desc = desc.replace(old, new)
    damage = sorted((slots[d['target']], d['damage']) for d in card.get('per_target_damage', ()))
    if damage:
        default = damage[0][1]
        desc = put_value(desc, DAMAGE, default, f'每击{default}伤害')
        desc += ''.join(f'｜对敌{i}: {value}' for i, value in damage if value != default)
    if totals := card.get('damage_totals'):
        desc += '｜本次合计' + '、'.join(f'对敌{slots[i]} {n}点伤害' for i, n in sorted(totals.items()))
    if (block := card.get('block')) is not None:
        desc = put_value(desc, BLOCK, block, f'获得{block}点格挡')
    desc = re.sub(r'(?<=\d)★', '辉星', desc)
    desc = re.sub(r'(?<=\d) +(?=点)', '', desc)
    if card.get('random_preview') and not any(word in desc for word in ('随机', '抽')):
        desc += '｜随机'
    flags = [v for v in card.get('keywords', ()) if v != '不能被打出' and v not in desc]
    info = '·'.join([cost, *flags])
    suffix = '｜可选目标: ' + '、'.join(targets) if targets and subset else ''
    return f'{card_name(card)}（{info}）{desc}{suffix}'


def relic_count_text(raw_relics: list[dict[str, Any]], public_relics: list[dict[str, Any]], *, counted_only: bool = False) -> str:
    """列出所有遗物；计数沿用局外已核验的清单、周期和方向。"""
    rows = []
    for raw, public in zip(raw_relics, public_relics, strict=True):
        row: dict[str, Any] = {'名称': public['name']}
        rows.append(row)
        key = relic_id(raw['id'])
        if raw.get('is_melted'):
            row['名称'] += '（已融化）'
            continue
        if raw.get('is_wax'):
            row['名称'] += '（蜡制）'
            continue
        if key not in _CARRIED:
            continue
        count = raw.get('counter', 0)  # 模拟器不序列化零值。
        if type(count) is not int or count < 0 or (key == 'EMBER_TEA' and count == 0):
            continue
        _, period = _CARRIED[key]
        if key == 'SWORD_OF_STONE':
            if count > 5:
                continue
            count = 5 - count
        elif period is not None:
            count %= period
        row['可见计数'] = count
    if counted_only:
        return _relic_text([r for r in rows if '可见计数' in r]) if any('可见计数' in r for r in rows) else ''
    return _relic_text(rows)


@dataclass
class Page:
    head: str
    fields: dict[str, str]
    enemies: dict[int, str]
    hand: list[str]
    piles: dict[str, Counter[str]]
    options: tuple[str, ...] = ()
    hand_ids: tuple[int, ...] = ()
    hp_lost: int = 0
    last_moves: dict[int, str] = field(default_factory=dict)
    relic_counts: str = ''
    route: str = ''
    combat_start: tuple[str, ...] = ()
    player_start: tuple[str, ...] = ()

    def text(self, round_label: str, *, opening: bool = False) -> str:
        lines = [self.head] if opening else []
        if opening and self.route:
            lines.append(f'计划路线: {self.route}')
        if opening and round_label == '第1回合' and self.combat_start:
            lines.extend(('战斗开始:', *self.combat_start))
        lines.append(f'{round_label}|本场已掉{self.hp_lost}血')
        if opening and self.player_start:
            lines.extend(('回合开始:', *self.player_start))
        if not opening and self.relic_counts:
            lines.append(f'遗物计数: {self.relic_counts}')
        pins = ('已知置顶', '已知置底')
        lines.extend(f'{key}{value}' if key in {'药水', '充能球'} else f'{key}: {value}'
                     for key, value in self.fields.items() if key not in pins and (opening or key != '金币'))
        lines.extend(f'敌{i} {display}' + (f'|上回合: {self.last_moves.get(i, "无行动")}'
                      if round_label != '第1回合' else '')
                     for i, display in self.enemies.items())
        lines.append('手牌:' if self.hand else '手牌: 空')
        lines.extend(f'{i}. {s}' for i, s in enumerate(self.hand, 1))
        pinned = sum(len(self.fields[k].split('、')) for k in pins if k in self.fields)
        drawn = self.piles['抽牌（无序）'].total() + pinned
        discard, exhaust = self.piles['弃牌'].total(), self.piles['消耗'].total()
        if opening:
            lines.append(f"抽牌堆（无序，{drawn}张）: {pack(self.piles['抽牌（无序）'])}")
            lines.extend(f'{k}: {self.fields[k]}' for k in pins if k in self.fields)
            lines.extend(f'{k}堆（{count}张）: {pack(self.piles[k])}' for k, count in (('弃牌', discard), ('消耗', exhaust)))
        else:
            lines.append(f'牌堆: 抽牌{drawn}|弃牌{discard}|消耗{exhaust}')
        lines.extend(self.options)
        return audit_public_text('\n'.join(lines))


def page_round(board: Board, started_round: int, extra: bool) -> str:
    """标签取引擎轮号，同轮号的额外回合加后缀。"""
    turn = board.view['turn']
    suffix = '（额外）' if turn == started_round and extra else ''
    return f'第{turn}回合{suffix}'


@dataclass
class Board:
    page: Page
    raw: dict[str, Any]
    view: dict[str, Any]
    slots: dict[int, int]
    choices: tuple[int, ...]
    choice_kind: str | None
    legal: set[tuple[Any, ...]]
    suspended: bool
    choice_groups: tuple[tuple[int, ...], ...] = ()
    orientation: Facing | None = None
    turn_start_choice: bool = False

    def option_number(self, raw_index: int) -> int:
        return next(i for i, group in enumerate(self.choice_groups, 1) if raw_index in group)


class Preview:
    def __init__(self, row: dict[str, Any], *, env: SpireEnv | None = None) -> None:
        self.public = PreviewPublicView()
        self.row = row
        self.env = env
        self.enemy_ids: dict[int, int] = {}

    def current_route(self) -> str:
        env = self.env
        if (env is None or env.rm is None or (plan := env.route_group) is None
                or plan.act != env.rm.act_index or plan.current is None):
            return ''
        node = plan.graph.nodes[plan.current]
        current = room_label(node.kind, plan.current)
        return format_plan_line(env, plan, current, mark_current=True)

    def squeeze_preview(self, cs: Any, raw: dict[str, Any], index: int, legal: list[dict[str, Any]]) -> dict[str, Any]:
        """只读遮蔽副本中榨取自身的伤害事件，不使用后续状态。"""
        engine: Any = import_module('sts2_rs')
        damage = []
        for action in legal:
            if action_key(action)[:2] != ('play', index) or action.get('target_index') is None:
                continue
            target = action['target_index']
            manager = engine.RunManager(seed=0, character='Necrobinder', ascension_level=self.row['rm']['ascension'],
                                        game_version=cs.game_version)
            manager.debug_enter_combat(cs.belief_view(0), 'monster')
            manager.set_record_combat_log(True)
            offset = len(manager.combat_log())
            manager.take_action({'action': 'play_card', 'hand_idx': index, 'target_index': target})
            uid = raw['encounter'][target]['uid']
            events = [e for e in manager.combat_log()[offset:] if e['kind'] == 'damage' and e['receiver']['uid'] == uid
                      and (e.get('source') or {}).get('id') == 'SQUEEZE']
            if events:
                event = events[0]
                damage.append({'target': target, 'damage': event['unblocked'] + event['blocked']})
            elif not raw['player'].get('osty', {}).get('alive', False):
                damage.append({'target': target, 'damage': 0})
        return {'per_target_damage': damage}

    def board(self, cs: Any, legal: list[dict[str, Any]]) -> Board:
        engine: Any = import_module('sts2_rs')
        state_to_dict = engine.state_to_dict
        if 'include_star_costs' in (state_to_dict.__text_signature__ or ''):
            raw = state_to_dict(cs, include_star_costs=True)
        else:
            raw = state_to_dict(cs)
        choice = cs.pending_choice()
        kind = choice['kind'] if choice else None
        if kind and kind not in CHOICES:
            raise ValueError(f'本版本未覆盖的选择类型：{kind}')
        view = self.public.snapshot(cs, raw)
        slots = {i: self.enemy_ids.setdefault(e['uid'], len(self.enemy_ids) + 1)
                 for i, e in enumerate(raw['encounter'])}
        p = view['player']
        relics = relic_count_text(raw['player']['relics'], p['relics'])
        row = self.row
        head = (f"{row['rm']['game_version']}|{p['name']}|进阶{row['rm']['ascension']}|"
                f"第{row['act']}幕第{row['floor']}层·{ROOMS[row['room_type']]}|{relics}")
        potions = ', '.join(f"{i}.{v['name']}" for i, v in enumerate(p['potions'], 1)) or '无'
        orientation = facing(raw)
        status = effects(p)
        if orientation:
            status += f'|面向{orientation.direction or "未知"}'
        fields = {
            '玩家': f"{p['hp']}/{p['max_hp']}|{p['block']}挡|{status}",
            '能量': f"{p['energy']}/{p['energy_per_turn']}",
            '药水': f"（{len(p['potions'])}/{p['potion_slots']}）: {potions}",
        }
        fields['金币'] = str(p['gold'])
        if 'stars' in p:
            fields['能量'] += f"|辉星: {p['stars']}"
        raw_p = raw['player']
        if 'orbs' in p or raw_p['class'] == 'defect':
            orb_values = raw_p.get('orbs', ())
            capacity = p.get('orb_slots', 0)
            queue = sorted(zip(p.get('orbs', ()), orb_values, strict=True), key=lambda item: item[1]['index'])
            orbs = [f"{n}.{o['name']}（被动{v['passive']}／激发{v['evoke']}）"
                    for n, (o, v) in enumerate(queue, 1)]
            rule = '（先生成的先激发）' if orbs else ''
            fields['充能球'] = f" {len(orbs)}/{capacity}{rule}: " + (', '.join(orbs) or '无')
        if raw_p['class'] == 'necrobinder':
            fields['灵魂'] = '手牌{}|抽牌{}|弃牌{}|消耗{}'.format(*(
                sum(c['id'] == 'SOUL' for c in raw['deck'][pile])
                for pile in ('hand', 'draw_pile', 'discard_pile', 'exhaust_pile')
            ))
        played = raw_p.get('cards_played_this_turn', (0, 0, 0))
        fields['本回合'] = f'出牌{sum(played)}|攻击{played[0]}|技能{played[1]}|能力{played[2]}'
        for label, key in (('消耗', 'cards_exhausted_this_turn'), ('牌获格挡', 'card_block_gains_this_turn')):
            if raw_p.get(key):
                fields['本回合'] += f'|{label}{raw_p[key]}'
        if hits := raw_p.get('powered_hits_this_turn'):
            active_hits = sorted((slots[h['enemy']], h['hits']) for h in hits
                                 if h['enemy'] in slots and not view['enemies'][h['enemy']]['out_of_combat'])
            if active_hits:
                fields['本回合命中'] = ', '.join(f'敌{i}:{n}' for i, n in active_hits)
        for label, key in (('受伤', 'hp_lost_this_turn'), ('已打魂缚牌', 'bound_card_played_this_turn')):
            if raw_p.get(key):
                fields['本回合'] += f'|{label}'
        for label, key in (('抽牌', 'cards_drawn_this_combat'), ('出牌', 'card_plays_this_combat'),
                           ('消耗', 'cards_exhausted_this_combat'), ('未挡受击', 'unblocked_hits_this_combat')):
            if raw_p.get(key):
                fields['本场计数'] = '|'.join(filter(None, (fields.get('本场计数'), f'{label}{raw_p[key]}')))
        if 'osty' in p:
            o = p['osty']
            if o['alive']:
                powers = self.public.effect_view(raw_p['osty'].get('powers', ()), '奥斯提')
                fields['友1 奥斯提'] = f"{max(0, o['hp'])}/{o['max_hp']}|{o['block']}挡|{effects(powers)}"
        for i, ally in enumerate(raw.get('allies', ()), 2):
            if ally.get('hp', 0) > 0:
                powers = self.public.effect_view(ally.get('powers', ()), '队友')
                ended = '|已结束回合' if ally.get('ended_turn') else ''
                fields[f'友{i} 队友'] = f"{ally['hp']}/{ally['max_hp']}|{ally['block']}挡|{effects(powers)}{ended}"
        if resolving := raw['deck'].get('play_pile'):
            fields['结算中'] = '、'.join(card_name({'name': self.public.name('cards', c['id']),
                                                   'upgraded': c.get('upgraded')}) for c in resolving)
        fields['敌方攻击合计'] = str(view['total_intent_damage'])
        enemies = {}
        telegraphs = cs.telegraph()
        countdowns = []
        for e in view['enemies']:
            i = e['index']
            unit = raw['encounter'][i]
            reviving = revival_pending(unit)
            if e['out_of_combat'] and not reviving:
                continue
            intents = []
            for info, raw_intent in zip(e['intents'], telegraphs[i], strict=not e['out_of_combat']):
                value = raw_intent.get('effective_amount', raw_intent.get('amount'))
                if 'per_hit' in info:
                    hit, times = info['per_hit'], info['hits']
                    intents.append(f'攻击 {hit}' + (f'×{times}={hit * times}' if times > 1 else ''))
                else:
                    suffix = f' {value}' if raw_intent['kind'] in {'Defend', 'Heal'} and type(value) is int else ''
                    intents.append(info['description'] + suffix)
            if (unit['kind'] == 'GremlinMerc' and any('per_hit' in info for info in e['intents'])
                    and (cap := next((pr['amount'] for pr in unit['powers'] if pr['name'] == 'THIEVERY'), 0))):
                intents.append(f'偷至多{cap}金币（仅扣已有余额）；击杀后胖地精接手赃款，醒来后会逃跑')
            if unit['kind'] == 'FatGremlin' and (held := sum(pr['amount'] for pr in unit['powers'] if pr['name'] == 'HEIST')):
                intents.append(f'携带{held}赃款；醒来后的下一次行动会逃跑，逃走前击杀可在战后领取赃款')
            intend = ' + '.join(intents) or '无'
            stolen = '|被盗牌: ' + '、'.join(map(card_name, e['stolen_cards'])) if e.get('stolen_cards') else ''
            name = monster_display(self.public.name('monsters', unit['kind']))
            position = orientation.label(i) if orientation else ''
            stage = f'|{form}' if (form := enemy_stage(unit)) else ''
            restriction = '|待复活·不可选中' if reviving else ''
            if reviving and any(intent['kind'] == 'Heal' for intent in telegraphs[i]):
                intend = '复活'
            status = effects(e, omit='后方攻击' if position else '')
            for power in unit['powers']:
                ident = power['name']
                if ident in COUNTDOWN_POWERS and power['amount'] > 0:
                    title = self.public.name('powers', ident)
                    description = power_description(ident)
                    first = description.partition('。')[0]
                    if ident == 'SANDPIT':
                        # 首句是设为4的条件；同送百科的归零后果，避免把4读成当前值。
                        first = next((s for s in description.split('。') if '减到0' in s and '击杀' in s), first)
                    suffix = f'（{first}）' if first and not first.endswith('的能力') else ''
                    countdowns.append(f"敌{slots[i]} {title}{power['amount']}{suffix}")
            enemies[slots[i]] = (f"{name}{position}: {e['hp']}/{e['max_hp']}|{e['block']}挡|{status}"
                                 f"{stage}{restriction}|意图: {intend}{stolen}")
        for power in raw_p['powers']:
            if power['name'] == 'THE_BOMB' and power['amount'] > 0:
                title = self.public.name('powers', power['name'])
                first = power_description(power['name']).partition('。')[0]
                countdowns.append(f"你的{title}{power['amount']}" + (f'（{first}）' if first else ''))
        if countdowns:
            fields['倒计时'] = '；'.join(countdowns)
        # 常规敌人按引擎列序；固定编号和列序不必相同。
        enemy_order = [n for n in enemies if '待复活·不可选中' not in enemies[n]]
        if enemy_order != sorted(enemy_order):
            fields['敌方顺序'] = '→'.join(f'敌{n}' for n in enemy_order)
        enemies = dict(sorted(enemies.items()))
        piles = {label: Counter({card_name(c): c['count'] for c in view[key]}) for label, key in PILES.items()}
        for key, title in (('known_top', '已知置顶'), ('known_bottom', '已知置底')):
            if key in view:
                pins = [card_name(c) for c in view[key]]
                fields[title] = '、'.join(pins)
                piles['抽牌（无序）'].subtract(pins)
        if any(n < 0 for n in piles['抽牌（无序）'].values()):
            raise ValueError('已知置顶、置底位置重复或不在抽牌堆')
        options: tuple[str, ...] = ()
        order: tuple[int, ...] = ()
        groups: tuple[tuple[int, ...], ...] = ()
        if choice and kind:
            v = view['pending_choice']
            texts = [face({**c, 'cost': 0} if kind == 'add_generated_free_to_hand' else c, slots)
                     for c in v['options']]
            locs = [o.get('pile') for o in choice['cards']]
            # 选牌菜单也可能按真实抽牌堆位置遍历；对所有抽牌选项按公开牌面重排。
            original = list(range(len(texts)))
            draw_positions = [i for i, key in enumerate(locs) if key == 'draw']
            for i, j in zip(draw_positions, sorted(draw_positions, key=texts.__getitem__), strict=True):
                original[i] = j
            selections = [key[1] for a in legal if (key := action_key(a))[0] == 'choose']
            available = {n for selection in selections for n in selection}
            by_face: dict[tuple[Any, ...], list[int]] = {}
            for j in original:
                key = (locs[j], texts[j], j in available) if locs[j] in {'draw', 'discard', 'exhaust'} else (j,)
                by_face.setdefault(key, []).append(j)
            groups = tuple(tuple(g) for g in by_face.values())
            order = tuple(g[0] for g in groups)
            sources = '、'.join(sorted({SOURCES[k] for k in locs if k in SOURCES}))
            low, high = choice['min_select'], choice['max_select']
            count = str(low) if low == high else f'{low}–{high}'
            purpose = choice_text(kind, sources, count)
            instructions = '，每次选1张' if high > 1 else ''
            if () in selections:
                instructions += '，可用[]确认或跳过'
            options = (f'选择: {purpose}{instructions}',
                       *(f"{i}. {texts[j]}{' ×' + str(len(g)) if len(g) > 1 else ''}"
                         f"{'〔已选〕' if j not in available else ''}"
                         for i, (j, g) in enumerate(zip(order, groups, strict=True), 1)))
        for i, (card, raw_card) in enumerate(zip(view['hand'], raw['deck']['hand'], strict=True)):
            card['star_cost'] = current_star_cost(raw, raw_card, card.get('star_cost'), cs.game_version)
            hits, block = {}, None
            if raw_card['id'] == 'SQUEEZE':
                card.update(self.squeeze_preview(cs, raw, i, legal))
                hits = {d['target']: d['damage'] for d in card['per_target_damage']}
            else:
                actions = [a for a in legal if a['action'] == 'play' and a['card_index'] == i and 'ally_index' not in a]
                if actions and (raw_card.get('calculated_value') is not None or raw_card.get('base_damage') or
                                raw_card.get('base_block') or card.get('type') == '攻击' or BLOCK.search(card['description']) or
                                '充能球' in card['description'] or raw_card['id'] in {'OUTBREAK_CARD', 'MIMIC'}):
                    totals: dict[int, int] = {}
                    hits, block, random = probe(cs, raw, i, actions, totals=totals if raw_card['id'] in REPEAT_DAMAGE else None)
                    if totals and not random:
                        card['damage_totals'] = totals
                    if hits:
                        card['per_target_damage'] = [{'target': k, 'damage': v} for k, v in sorted(hits.items())]
                    elif raw_card['id'] == 'SWEEPING_GAZE':
                        # 印刷数值是奥斯提的基础伤害，不能由玩家攻击伤害的估值覆盖。
                        card.pop('per_target_damage', None)
                    if block is not None:
                        card['block'] = block
                    if random:
                        card['random_preview'] = True
            calculation_face(card, raw_card, raw_p, hits, block)
        ids = tuple(c['stable_idx'] for c in raw['deck']['hand'])
        counts = relic_count_text(raw_p['relics'], p['relics'], counted_only=True)
        page = Page(head, fields, enemies, [], piles, options, ids, relic_counts=counts, route=self.current_route())
        keys = {('discard_potion', a['potion_slot']) if a['action'] == 'discard_potion' else
                (*action_key(a), a['ally_index']) if 'ally_index' in a else action_key(a) for a in legal}
        board = Board(page, raw, view, slots, order, kind, keys, cs.has_suspended_walk(), groups, orientation,
                      raw['phase'] == 'PlayerDraw')
        for i, card in enumerate(view['hand']):
            plays = target_keys(board, 'play', i)
            targets = target_labels(board, plays)
            enemy_labels = {f'敌{n}' for n in enemy_order}
            line = face(card, slots, targets=targets, subset=bool(targets) and set(targets) < enemy_labels)
            if not plays and not kind and '不可打出' not in line and keys:
                line += ' 当前不可打出'
            page.hand.append(line)
        if (options and len(options) == len(page.hand) + 1 and all(pile == 'hand' for pile in locs)
                and list(options[1:]) == [f'{i}. {line}' for i, line in enumerate(page.hand, 1)]):
            page.options = (options[0] + '；本次用上方手牌编号选择',)
        return board


def target_ref(board: Board, key: tuple[Any, ...]) -> int | str | None:
    if len(key) == 4:
        return f'友{key[3] + 2}'
    return board.slots[key[2]] if key[2] is not None else None


def target_keys(board: Board, kind: str, index: int) -> list[tuple[Any, ...]]:
    return [k for k in board.legal if k[:2] == (kind, index)]


def target_labels(board: Board, keys: list[tuple[Any, ...]]) -> list[str]:
    refs = {v for key in keys if (v := target_ref(board, key)) is not None}
    return [f'敌{n}' for n in sorted(v for v in refs if type(v) is int)] + sorted(v for v in refs if isinstance(v, str))


def bind(board: Board, tool: str, item: Any, hand_ids: tuple[int, ...], spent: set[int]) -> tuple[Any, ...]:
    """公开牌号只做寻址；动作合法性由模拟器决定。"""
    legal = board.legal
    if board.choice_kind and tool != '选择':
        raise ValueError('当前须先选择；' + board.page.options[0])
    if tool == '选择':
        numbers = item['选项']
        if any(type(n) is not int or not 1 <= n <= len(board.choices) for n in numbers):
            raise ValueError(f'选项号不存在；当前选项为1至{len(board.choices)}')
        selected = tuple(sorted(board.choices[n - 1] for n in numbers))
        key = next((k for k in legal if k[0] == 'choose' and tuple(sorted(k[1])) == selected), None)
        if key is not None:
            return key
        raise ValueError('选择数量或组合不合法；' + (board.page.options[0] if board.choice_kind else '当前无选择'))
    if tool == '结束回合' or item == '结束回合':
        if ('end_turn',) in legal:
            return ('end_turn',)
        raise ValueError('当前不可结束回合')
    target = None
    if tool == '药水':
        n, target = item['药水'], item.get('目标')
        pots = board.view['player']['potions']
        if type(n) is not int or not 1 <= n <= len(pots):
            raise ValueError('瓶号不存在；药水' + board.page.fields['药水'])
        slot = pots[n - 1]['slot']
        verb = item.get('动作', '使用')
        if verb == '丢弃':
            if target is None and ('discard_potion', slot) in legal:
                return 'discard_potion', slot
            raise ValueError('当前不能丢弃该药水，丢弃不指定目标')
        if verb != '使用':
            raise ValueError('药水动作只能是使用或丢弃')
        keys = target_keys(board, 'potion', slot)
    else:
        if isinstance(item, list):
            if len(item) != 2 or type(item[1]) not in (str, int):
                raise ValueError('指定目标时填写[牌号,目标]')
            n, target = item
        else:
            n = item
        if type(n) is not int or not 1 <= n <= len(hand_ids):
            raise ValueError('牌号不在最近一次显示的手牌中')
        if n in spent:
            raise ValueError(f'{n}号牌已打出')
        if hand_ids[n - 1] not in board.page.hand_ids:
            raise ValueError(f'{n}号牌已不在手中')
        index = board.page.hand_ids.index(hand_ids[n - 1])
        keys = target_keys(board, 'play', index)
        card, player = board.view['hand'][index], board.view['player']
        if not keys:
            short = [f'{name}不足，需要{need}，现有{have}' for name, need, have in (
                ('能量', card['cost'], player['energy']), ('辉星', card.get('star_cost'), player.get('stars', 0)),
            ) if type(need) is int and need > have]
            if short:
                raise ValueError('；'.join(short))
    if target is None and len(keys) == 1:
        return keys[0]
    for key in keys:
        if target is not None and target_ref(board, key) == target:
            return key
    if targets := target_labels(board, keys):
        reason = '需要指定目标' if target is None else '目标当前不合法'
        raise ValueError(f'{reason}（可选：{"、".join(targets)}）')
    if keys:
        raise ValueError('这个动作不指定目标')
    raise ValueError('当前状态不允许执行该动作')


def query(board: Board, public: PublicView, args: dict[str, Any]) -> list[str]:
    ident = args['对象']
    piles = {'抽牌堆': 'draw_pile', '弃牌堆': 'discard_pile', '消耗堆': 'exhaust_pile'}
    if ident not in piles:
        raise ValueError('查看只接受抽牌堆、弃牌堆、消耗堆；状态和敌人说明请用百科查名称')
    pile = piles[ident]
    cards = Counter(face(public.builder._card(c), board.slots) for c in board.raw['deck'][pile])
    label = {'draw_pile': '抽牌（无序）', 'discard_pile': '弃牌', 'exhaust_pile': '消耗'}[pile]
    lines = [f'{label}: {pack(board.page.piles[label])}']
    lines.extend(f'{k}: {board.page.fields[k]}' for k in ('已知置顶', '已知置底')
                 if pile == 'draw_pile' and k in board.page.fields)
    return [*lines, *(f'{line} ×{n}' if n > 1 else line for line, n in sorted(cards.items()))]


def breakpoints(before: Board, after: Board, events: list[dict[str, Any]], key: tuple[Any, ...], *,
                end: bool, terminal: bool) -> set[str]:
    tags = set()
    old_rng, new_rng = before.raw['rng_counters'], after.raw['rng_counters']
    streams = {name for name in new_rng.keys() | old_rng.keys() if new_rng.get(name) != old_rng.get(name)}
    drawn = [e for e in events if e['kind'] == 'card_drawn']
    deck = before.raw['deck']
    pins = deck.get('pinned_top', [])
    if len(pins) + len(deck.get('pinned_bottom', [])) == len(deck['draw_pile']):
        pins = [*pins, *reversed(deck.get('pinned_bottom', []))]
    for i, e in enumerate(drawn):
        pin = deck['draw_pile'][pins[i]] if i < len(pins) else None
        if 'shuffle' in streams or not pin or (e['card'], e['upgraded']) != (pin['id'], bool(pin.get('upgraded'))):
            tags.add(REVEAL)
        tags.add('起手抽牌' if e['from_hand_draw'] else '效果抽牌')
    for e in events:
        if e['kind'] == 'card_generated':
            tags.add('生成牌')
        elif e['kind'] == 'card_play_started' and e['auto_played']:
            tags.add('自动打出')
    if choice := after.choice_kind:
        tags.add('发现／生成选择' if choice in DISCOVERY else
                 '已有牌选择')
    tags.update(RANDOM_STREAMS.get(name, '其他随机效果') for name in streams)
    if streams and not (terminal or after.choice_kind or REVEAL in tags):
        hand = deck['hand']
        if key[0] == 'play':
            hand = hand[:key[1]] + hand[key[1] + 1:]
        generated = bool(streams & {'combat_card_generation', 'combat_potion_generation', 'transformations'}) and (
            '生成牌' in tags or before.page.piles != after.page.piles
            or before.view['player']['potions'] != after.view['player']['potions'])
        if generated or (streams - {'shuffle', 'monster_ai'} and hand != after.raw['deck']['hand']):
            tags.add(RANDOM_REVEAL)
    for pin_key in ('known_top', 'known_bottom'):
        if before.view.get(pin_key) != after.view.get(pin_key):
            tags.add('公开牌堆位置变化')
    def roster(b: Board) -> dict[int, str]:
        return {b.slots[e['index']]: e['name'] for e in b.view['enemies'] if not e['out_of_combat']}

    death = any(e['kind'] == 'damage' and e['receiver']['kind'] == 'monster'
                and e['hp_before'] > 0 >= e['hp_after'] for e in events)
    if death or roster(before) != roster(after):
        tags.add('敌人退场／入场／复活')
    if end or before.view['turn'] != after.view['turn']:
        tags.add('回合切换')
    elif before.raw['phase'] != after.raw['phase'] and not (terminal or before.choice_kind or after.choice_kind):
        tags.add('公开行动阶段变化')
    if terminal:
        tags.add('战斗终局')
    return tags


DUMMY_TIMEOUT = '战斗结束：限时已到，敌人离开，未击杀'


def replay_stop_matches(actual: str, archived: str) -> bool:
    """旧轨迹的超时停点迁移不改变动作或模拟器结算。"""
    return actual == archived or (actual == DUMMY_TIMEOUT and archived == '战斗结束：胜利')


def timed_challenge(before: Board, after: Board, events: list[dict], key: tuple) -> dict | None:
    """只用公开倒计时和已结算事件，区分木桩的击杀与超时退场。"""
    targets = {e['uid']: p['amount'] for e in before.raw.get('encounter', ()) for p in e['powers']
               if p['name'] == 'BATTLEWORN_DUMMY_TIME_LIMIT'}
    phase = after.raw['phase']
    if not targets or phase not in {'Victory', 'Defeat'}:
        return None
    # 当前 wire 将超时木桩清零且不输出逃跑标志。只有敌方回合末能耗尽倒计时，
    # 当步有致死伤害／处决时仍算击杀（如结束回合触发的伤害）。
    lethal = any(e['kind'] == 'damage' and e['receiver'].get('uid') in targets and e['hp_before'] > 0 >= e['hp_after']
                 or e['kind'] == 'execution' and e.get('receiver', {}).get('uid') in targets for e in events)
    expired = phase == 'Victory' and 1 in targets.values() and (key[0] == 'end_turn' or before.suspended) and not lethal
    return {'killed_in_time': phase == 'Victory' and not expired, 'rounds_used': after.view['turn'],
            'timed_out': expired}


def mark_challenge(step: Step) -> dict | None:
    result = timed_challenge(step.before, step.after, step.events, step.key) if '战斗终局' in step.tags else None
    if result and result['timed_out']:
        step.after.page.fields['挑战结果'] = DUMMY_TIMEOUT.split('：', 1)[1]
        step.after.page.fields.pop('倒计时', None)
    return result


def stop_reason(step: Step) -> str:
    if '战斗终局' in step.tags:
        challenge = mark_challenge(step)
        if challenge and challenge['timed_out']:
            return DUMMY_TIMEOUT
        return '战斗结束：胜利' if step.after.raw['phase'] == 'Victory' else '战斗结束：失败'
    if step.new_turn:
        return NEW_TURN
    if step.after.choice_kind:
        return CHOICE
    if step.next_round != step.round_label:
        return NEW_TURN
    if REVEAL in step.tags:
        return REVEAL
    if RANDOM_REVEAL in step.tags:
        return RANDOM_REVEAL
    return FINISHED


def creature(public: PublicView, step: Step, unit: dict[str, Any]) -> str:
    if unit['kind'] == 'monster':
        for board in (step.after, step.before):
            for i, raw in enumerate(board.raw['encounter']):
                if raw['uid'] == unit['uid']:
                    return f'敌{board.slots[i]}'
        return public.name('monsters', unit['id'])
    if str(unit.get('id', '')).upper() == 'OSTY':
        return '友1 奥斯提'
    return '你' if unit['kind'] == 'player' else '友方'


def event_card_name(public: PublicView, ident: str, upgraded: bool = False) -> str:
    return public.name('cards', ident) + ('+' if upgraded else '')


def choice_text(kind: str, source: str, count: str) -> str:
    label = CHOICES[kind]
    if label.startswith('从') and '选牌' in label:
        return label.replace('选牌', f'选{count}张牌', 1)
    if kind == 'put_back' and source:
        return f'从{source}选{count}张牌放到抽牌堆顶'
    return f'{label}，选{count}张'


CHOICE_EFFECT = {
    'put_back': '放到抽牌堆顶',
    'add_generated_to_hand': '加入手牌', 'add_generated_free_to_hand': '加入手牌，本回合免费',
    'add_generated_retained_to_hand': '加入手牌并获得保留', 'add_from_draw_to_hand': '加入手牌',
    'add_from_discard_to_hand': '加入手牌', 'add_from_draw_by_type': '加入手牌',
    'add_from_discard_free': '加入手牌并变为免费',
}


def trigger_text(public: PublicView, step: Step, trigger: dict[str, Any], children: list[dict[str, Any]]) -> str | None:
    source = trigger['source']
    kind = source['kind']
    label = public.name({'relic': 'relics', 'card': 'cards', 'potion': 'potions'}.get(kind, 'powers'), source['id'])
    if kind == 'enemy_power' and source['id'] not in COUNTDOWN_POWERS:
        label = f"{creature(public, step, source['owner'])}的{label}"
    elif kind == 'move':
        owner = source['owner']
        title = move_name(public, {'monster': owner, 'move_id': source['id']}) or '招式'
        label = f'{creature(public, step, owner)}的{title}'
    folded = [e for e in children if e['kind'] == 'card_drawn' and e['from_hand_draw']]
    payload = event_effects(public, step, [e for e in children if e['kind'] not in {'power_flash', 'execution'}], attributing=False)
    if folded:
        payload.append(f'抽{len(folded)}张')
    if reduction := trigger.get('draw_reduction', 0):
        payload.append(f'回合抽牌数减少{reduction}张')
    if trigger.get('choice') and not any(e['kind'] in {'card_generated', 'card_drawn'} for e in children):
        added = [event_card_name(public, ident, upgraded) for ident, upgraded in trigger.get('hand_added', ())]
        if added:
            payload.append('将' + '、'.join(added) + '加入手牌')
    if trigger['hp'] > 0:
        losses = sum(e['hp_before'] - e['hp_after'] for e in children
                     if e['kind'] == 'damage' and e['receiver']['kind'] == 'player')
        payload.append(f"你回复{trigger['hp'] + losses}生命")
    if (block := trigger.get('block', 0)) > 0 and not any(e['kind'] == 'block' for e in children):
        payload.append(f'你获得{block}格挡')
    if (delta := trigger.get('hp_loss_change', 0)) < 0:
        payload.append(f'少掉{-delta}血')
    elif delta > 0:
        payload.append(f'多掉{delta}血')
    if trigger.get('double_attack'):
        payload.append('本次伤害翻倍')
    resources = {e['resource'] for e in children if e['kind'] == 'resource_gained'}
    if trigger['energy'] > 0 and 'energy' not in resources:
        payload.append(f"你获得{trigger['energy']}能量")
    if trigger['stars'] > 0 and 'stars' not in resources:
        payload.append(f"你获得{trigger['stars']}辉星")
    if source['id'] == 'STONE_CALENDAR' and payload:
        payload.insert(0, f"第{step.before.view['turn']}回合结束")
    if trigger['counter'] is not None:
        before, after = trigger['counter']
        if before != after:
            payload.append(f'计数{before}→{after}')
    return f'→ 触发 {label}：' + '，'.join(payload) if payload else None


def event_effects(public: PublicView, step: Step, events: list[dict[str, Any]], *, enemy: str = '',
                  attributing: bool = True) -> list[str]:
    impacts: list[str] = []
    by_trigger: dict[int, list[dict[str, Any]]] = {}
    if attributing:
        for e in events:
            if e['kind'] != 'trigger' and 'trigger_id' in e:
                by_trigger.setdefault(e['trigger_id'], []).append(e)

    def generation_key(event: dict[str, Any]) -> tuple[Any, ...]:
        return event['card'], event['upgraded'], event['pile'], tuple(sorted((event.get('source') or {}).items()))

    generated = Counter(generation_key(e) for e in events if e['kind'] == 'card_generated'
                        and (not attributing or 'trigger_id' not in e))
    shares: Counter[int] = Counter()
    first_share: dict[tuple[Any, ...], int] = {}
    for e in events:
        if e['kind'] != 'trigger':
            continue
        group = by_trigger.get(e['trigger_id'], [])
        if len(group) == 1 and group[0]['kind'] == 'card_drawn' and group[0]['from_hand_draw']:
            source = e['source']
            identity = (source['kind'], source['id'], source.get('instance'), e['phase'], e['side'])
            shares[first_share.setdefault(identity, e['trigger_id'])] += 1
    for e in events:
        kind = e['kind']
        if kind == 'trigger':
            scope = e['trigger_id']
            group = by_trigger.get(scope, [])
            if len(group) == 1 and group[0]['kind'] == 'card_drawn' and group[0]['from_hand_draw']:
                if count := shares[scope]:
                    group = group * count
                else:
                    continue
            changes = [row for row in group if row['kind'] == 'countdown_changed']
            impacts.extend(event_effects(public, step, changes, attributing=False))
            if trace := trigger_text(public, step, e, [row for row in group if row['kind'] != 'countdown_changed']):
                impacts.append(trace)
            for execution in (row for row in group if row['kind'] == 'execution'):
                label = public.name('powers', execution['power'])
                impacts.append(f'→ 触发 {label}：计数归零，你被直接击杀')
            continue
        if attributing and 'trigger_id' in e:
            continue
        unit = e.get('receiver') or e.get('creature')
        who = creature(public, step, unit) if unit else ''
        if kind == 'damage':
            damage = e['blocked'] + e['unblocked']
            blocked = f"，格挡{e['blocked']}" if e['blocked'] else ''
            lost = e['hp_before'] - e['hp_after']
            if enemy and e.get('dealer') and creature(public, step, e['dealer']) == enemy:
                impacts.append(f'攻击{damage}{blocked}，{who}掉{lost}血')
            else:
                impacts.append(f'{who}掉{lost}血' + (f'（格挡{e["blocked"]}）' if blocked else ''))
            if e['hp_before'] > 0 >= e['hp_after'] and unit and unit['kind'] == 'monster':
                impacts.append(f'{who}阵亡')
        elif kind == 'countdown_changed':
            power = public.name('powers', e['power'])
            impacts.append(f"{power}计数{e['before']}→{e['after']}")
            if e['after'] <= 0 and (resolution := COUNTDOWN_RESOLUTION.get(e['power'])):
                impacts.append(f'→ 触发 {power}：{resolution}')
        elif kind == 'execution':
            impacts.append('计数归零，你被直接击杀')
        elif kind == 'gold_changed':
            impacts.append(f"金币{e['before']}→{e['after']}")
        elif kind == 'gold_rewarded':
            impacts.append(f"{e['amount']}金币加入战后奖励")
        elif kind == 'resource_gained' and not attributing:
            label = {'energy': '能量', 'stars': '辉星'}.get(e['resource'])
            if label:
                impacts.append(f"你获得{e['amount']}{label}")
        elif kind == 'block' and e['amount']:
            impacts.append(f"{who}获得{e['amount']}格挡")
        elif kind in {'power', 'power_flash'}:
            power = public.name('powers', e['power'])
            if kind == 'power_flash':
                impacts.append(f'{who}触发了{power}')
            elif e['amount']:
                verb = '获得' if e['amount'] > 0 else '失去'
                impacts.append(f"{who}{verb}{abs(e['amount'])}层{power}")
        elif kind == 'card_generated':
            count = generated.pop(generation_key(e), 0)
            if count:
                pile = SOURCES.get(e['pile'], '牌堆')
                impacts.append(f"{count}张{event_card_name(public, e['card'], e['upgraded'])}加入你的{pile}")
        elif kind == 'card_drawn' and not e['from_hand_draw']:
            impacts.append('抽到 ' + event_card_name(public, e['card'], e['upgraded']))
        elif kind in {'orb_channeled', 'orb_evoked'}:
            verb = '生成' if kind == 'orb_channeled' else '激发'
            impacts.append(verb + public.name('orbs', e['orb']) + '充能球')
        elif kind == 'card_play_started' and e['auto_played']:
            impacts.append('自动打出 ' + event_card_name(public, e['card'], e['upgraded']))
        elif kind in {'card_discarded', 'card_exhausted'} and (step.key[0] != 'end_turn' or kind == 'card_exhausted'):
            verb = '弃掉' if kind == 'card_discarded' else '消耗'
            impacts.append(f"{verb} {event_card_name(public, e['card'], e['upgraded'])}")
    # 只有整行是重复伤害时才汇总，避免掩盖伤害之间的状态变化。
    if not enemy and len(impacts) >= 4 and all(re.fullmatch(r'敌\d+掉\d+血', text) for text in impacts):
        hits = Counter(impacts)
        if len(hits) < len(impacts):
            return [f'{text}×{count}' if count > 1 else text for text, count in hits.items()]
    return impacts


def split_enemy_events(step: Step) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[dict[str, Any]]]]]:
    own: list[dict[str, Any]] = []
    moves: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    placements = {}
    active = None
    for e in step.events:
        if e['kind'] == 'monster_move':
            active = e
        if e['kind'] == 'trigger':
            placements[e['trigger_id']] = active if e['side'] == 'enemy' else None
    for e in step.events:
        if e['kind'] == 'monster_move':
            moves.append((e, []))
        elif moves and ('trigger_id' in e and placements.get(e['trigger_id']) is moves[-1][0]
                        or 'trigger_id' not in e and e.get('side') == 'enemy'
                        and (e.get('trigger_source') or e.get('source') or {}).get('kind') == 'move'):
            moves[-1][1].append(e)
        else:
            own.append(e)
    return own, moves


def turn_start_events(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按引擎记录的结算阶段分段；不从相邻的招式或回合数字推断。"""
    phases = {'PlayerTurnStart', 'EnemyTurnStart'}
    scopes = {e['trigger_id'] for e in events if e['kind'] == 'trigger' and e.get('phase') in phases}
    return ([e for e in events if e.get('trigger_id') not in scopes],
            [e for e in events if e.get('trigger_id') in scopes])


def player_start_events(step: Step) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按已记录的阶段分出玩家起手；敌方起手与整次敌方行动仍属于旧段。"""
    events = step.events
    scopes = {e['trigger_id'] for e in events if e['kind'] == 'trigger' and e.get('phase') == 'PlayerTurnStart'}
    start = len(events)
    if step.new_turn or '战斗终局' in step.tags:
        last_enemy = max((i for i, e in enumerate(events) if e.get('side') == 'enemy'), default=-1)
        start = next((i for i, e in enumerate(events) if i > last_enemy and (
            e.get('trigger_id') in scopes or e.get('side') == 'player' and (
                (step.new_turn and last_enemy >= 0) or e['kind'] == 'card_drawn' and e['from_hand_draw']
            )
        )), start)
    return ([e for e in events[:start] if e.get('trigger_id') not in scopes],
            [e for e in events[:start] if e.get('trigger_id') in scopes] + events[start:])


def effect_lines(public: PublicView, step: Step, events: list[dict[str, Any]]) -> list[str]:
    impacts = event_effects(public, step, events)
    return [*(s for s in impacts if not s.startswith(TRIGGER_PREFIX)), *merge_trigger_impacts(impacts)]


def player_start_lines(public: PublicView, step: Step) -> list[str]:
    _, starting = player_start_events(step)
    return effect_lines(public, step, starting)


def live_enemy_events(step: Step, regular: list[dict[str, Any]]):
    """招式外的敌方起手、结尾及恢复选牌效果也在敌方行动区显示。"""
    enemy_end = {e['trigger_id'] for e in regular if e['kind'] == 'trigger' and e.get('phase') == 'EnemyTurnEnd'}
    tail = [e for e in regular if e.get('trigger_id') in enemy_end]
    active = [e for e in regular if e.get('trigger_id') not in enemy_end]
    own, moves = split_enemy_events(replace(step, events=active))
    return [e for e in own if e.get('side') != 'enemy'], moves, [e for e in own if e.get('side') == 'enemy'], tail


def show_combat_start(public: PublicView, board: Board, events: list[dict[str, Any]]) -> None:
    step = Step(board, board, ('start',), events, set(), 1, '第1回合', '第1回合')
    board.page.combat_start = tuple(merge_trigger_impacts([
        line for line in event_effects(public, step, events) if line.startswith('→ 触发 ')
    ]))
    board.page.hp_lost = sum(e['hp_before'] - e['hp_after'] for e in events
                             if e['kind'] == 'damage' and e['receiver']['kind'] == 'player')


def move_name(public: PublicView, move: dict[str, Any]) -> str | None:
    if isinstance(public, PreviewPublicView):
        return public.move_title(move['monster']['id'], move['move_id'])
    return public.moves.get((public.name('monsters', move['monster']['id']), move['move_id']))


def enemy_summaries(public: PublicView, step: Step, moves: list[tuple[dict[str, Any], list[dict[str, Any]]]]) -> list[str]:
    lines = []
    # 单次来袭且只有奥斯提的生命下降时，可从公开结算补回事件未包含的代受量。
    old_osty, new_osty = (b.raw['player'].get('osty') or {} for b in (step.before, step.after))
    hits = [e for e in step.events if e['kind'] == 'damage']
    redirected = (old_osty.get('hp', 0) - new_osty.get('hp', 0)
                  if len(moves) == len(hits) == 1 and hits[0]['receiver']['kind'] == 'player'
                  and step.key[0] == 'end_turn' and old_osty.get('uid') == new_osty.get('uid')
                  and not any(e['kind'] in {'power', 'trigger'} for e in step.events) else 0)
    for move, events in moves:
        who = creature(public, step, move['monster'])
        name = move_name(public, move)
        impacts = event_effects(public, step, events, enemy=who)
        if redirected > 0 and hits[0] in events:
            for i, impact in enumerate(impacts):
                if match := re.fullmatch(r'攻击(\d+)(，格挡\d+)?，(你掉\d+血)', impact):
                    impacts[i] = f'攻击{int(match[1]) + redirected}{match[2] or ""}，奥斯提代受{redirected}，{match[3]}'
                    break
        label = f'{who} {name}' if name else who
        lines.append(f'{label}：{join_impacts(impacts)}' if impacts else label)
    return lines


@dataclass
class Step:
    before: Board
    after: Board
    key: tuple[Any, ...]
    events: list[dict[str, Any]]
    tags: set[str]
    turn: int
    round_label: str
    next_round: str
    stop_ns: int = 0
    new_turn: bool = False


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


TRIGGER_PREFIX = '→ 触发 '
COUNTDOWN_RESOLUTION = {
    'ASLEEP': '计数归零，结束沉睡',
    'SLUMBER': '计数归零，苏醒',
    'FLUTTER': '计数归零，敌人被眩晕',
    'BATTLEWORN_DUMMY_TIME_LIMIT': '计数归零，敌人离场',
}
COUNTDOWN_POWERS = {'SANDPIT', 'HATCH', 'ESCAPE_ARTIST', 'THE_BOMB', *COUNTDOWN_RESOLUTION}


def merge_trigger_impacts(impacts: list[str]) -> list[str]:
    """仅归并同一个执行项的效果片段；不读取其他执行项的结果行。"""
    groups: dict[str, list[str]] = {}
    for impact in impacts:
        if impact.startswith(TRIGGER_PREFIX):
            title, _, payload = impact.removeprefix(TRIGGER_PREFIX).partition('：')
            if title and payload:
                groups.setdefault(title, []).append(payload)
    return [f'{TRIGGER_PREFIX}{title}' + (f'×{len(values)}' if len(values) > 1 else '') + '：' + '，'.join(values)
            for title, values in groups.items()]


def join_impacts(impacts: list[str]) -> str:
    direct = ''
    for impact in impacts:
        if impact and not impact.startswith(TRIGGER_PREFIX):
            delimiter = ' → ' if impact.startswith('金币') and direct.endswith('阵亡') else '，'
            direct += (delimiter if direct else '') + impact
    triggered = '；'.join(merge_trigger_impacts(impacts))
    return ' '.join(filter(None, (direct, triggered)))


@dataclass
class Result:
    reason: str
    summaries: list[str]
    rest: list[Any]
    state: str
    enemy_moves: list[str] = field(default_factory=list)
    turn_start: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = ['结果:', *(f'{i}. {s}' for i, s in enumerate(self.summaries, 1))]
        if self.enemy_moves:
            lines.extend(['敌方行动:', *self.enemy_moves])
        if self.turn_start:
            lines.extend(['回合开始:', *self.turn_start])
        lines.append(f'停在: {self.reason}')
        if self.rest:
            lines.append('未执行: ' + dumps(self.rest))
        if self.state:
            lines.append(self.state)
        return audit_public_text('\n'.join(lines))


def bind_batch(board: Board, tool: str, items: list[Any], index: int,
               hand_ids: tuple[int, ...] | None = None, spent: set[int] | None = None) -> tuple[Any, ...]:
    """只校验当前项；工具参数里的结束回合布尔值另行处理。"""
    return bind(board, tool, items[index], board.page.hand_ids if hand_ids is None else hand_ids,
                set() if spent is None else spent)


def query_result(board: Board, public: PublicView, args: dict[str, Any]) -> str:
    try:
        return audit_public_text('\n'.join(query(board, public, args)))
    except ValueError as exc:
        return str(exc)


def step_summary(public: PublicView, step: Step, item: Any, events: list[dict[str, Any]]) -> str:
    key = step.key
    impacts = event_effects(public, step, events)
    old, new = step.before.raw['player'], step.after.raw['player']
    prior, current = step.before.orientation, step.after.orientation
    if prior and current and current.direction and prior.direction != current.direction:
        impacts.insert(0, f'你转向{current.direction}侧')
    elif prior and current and prior.direction and key[0] in {'play', 'potion'} and len(key) >= 3:
        # 击杀对侧目标可先转向该目标，再转回到仅剩的一侧。
        idx = key[2]
        if type(idx) is int and (side := prior.sides.get(idx)) and side != prior.direction:
            uid = step.before.raw['encounter'][idx]['uid']
            if any(unit['uid'] == uid and unit['is_dead'] for unit in step.after.raw['encounter']):
                impacts.insert(0, f'你转向{side}侧；结算后面向{prior.direction}')
    if (old['potions'].count('FAIRY_IN_A_BOTTLE') > new['potions'].count('FAIRY_IN_A_BOTTLE')
            and any(e['kind'] == 'damage' and e['receiver']['kind'] == 'player' and e['hp_after'] <= 0
                    for e in step.events)):
        impacts.append(f"→ 触发 瓶中精灵：免于死亡，结算后生命{new['hp']}")
    if key[0] in {'play', 'potion'}:
        target = target_ref(step.before, key)
        arrow = f'→敌{target}' if type(target) is int else f'→{target}' if target else ''
    else:
        arrow = ''
    if key[0] == 'play':
        number = item[0] if isinstance(item, list) else item
        title = f'{number}号 {card_name(step.before.view["hand"][key[1]])}{arrow}'
    elif key[0] in {'potion', 'discard_potion'}:
        potion = next(p['name'] for p in step.before.view['player']['potions'] if p['slot'] == key[1])
        verb = '丢弃' if key[0] == 'discard_potion' else '使用'
        title = f'{verb}{item["药水"]}号药水 {potion}{arrow}'
    elif key[0] == 'choose':
        options = step.before.view['pending_choice']['options']
        selection = [card_name(options[step.before.choices[i - 1]]) for i in item['选项']]
        title = '选择 ' + '、'.join(selection) if selection else '不再选牌'
        if selection and (step.new_turn or not step.after.choice_kind) and (effect := CHOICE_EFFECT.get(step.before.choice_kind or '')):
            added = any((e['kind'] == 'trigger' and e.get('choice') and e.get('hand_added'))
                        or (e['kind'] == 'card_generated' and e['pile'] == 'hand') for e in events)
            if added and effect.startswith('加入手牌'):
                detail = effect.removeprefix('加入手牌').lstrip('，')
                if detail:
                    impacts.insert(0, detail)
            else:
                impacts.insert(0, effect)
    else:
        title = '结束回合'
    # 选择说明只在选项前列一次。
    if key[0] != 'end_turn' and not step.before.suspended:
        traced = [event for event in step.events if event['kind'] == 'trigger']
        old_p, new_p = (b.view['player'] for b in (step.before, step.after))
        if (energy := new_p['energy'] - old_p['energy'] - sum(event['energy'] for event in traced)) > 0:
            impacts.append(f'你获得{energy}能量')
        if (hp := new_p['hp'] - old_p['hp'] - sum(event['hp'] for event in traced)) > 0:
            impacts.append(f'你回复{hp}生命')
        if (stars := new_p.get('stars', 0) - old_p.get('stars', 0) - sum(event['stars'] for event in traced)) > 0:
            impacts.append(f'你获得{stars}辉星')
        old_osty, new_osty = old.get('osty') or {}, new.get('osty') or {}
        if new_osty.get('alive') and (growth := new_osty['max_hp'] - old_osty.get('max_hp', 0)) > 0:
            if old_osty.get('alive'):
                impacts.append(f'奥斯提的生命上限增加{growth}')
            else:
                impacts.append(f"召唤奥斯提：生命{new_osty['hp']}/{new_osty['max_hp']}")
        elif old_osty.get('alive') and not new_osty.get('alive'):
            impacts.append('奥斯提阵亡')
        if not impacts and key[0] == 'play':
            uid = step.before.page.hand_ids[key[1]]
            destinations = {'discard_pile': '弃牌堆', 'exhaust_pile': '消耗堆', 'draw_pile': '抽牌堆'}
            for pile, label in destinations.items():
                if any(c['stable_idx'] == uid for c in step.after.raw['deck'][pile]):
                    impacts.append(f'此牌进入{label}')
                    break
    payload = join_impacts(impacts)
    return f'{title}：{payload}' if payload else title


@dataclass
class Request:
    anchor: dict[str, Any] | None
    call: dict[str, Any]
    result: dict[str, Any]
    segment: int
    round_label: str
    prefix: int
    added: int
    output: int
    harness_ns: int
    after: Board
    audit_steps: list[Step]


@dataclass
class Fight:
    key: str
    title: str
    source: str
    requests: list[Request] = field(default_factory=list)
    stops: Counter[str] = field(default_factory=Counter)
    reasons: Counter[str] = field(default_factory=Counter)
    turn_asks: Counter[int] = field(default_factory=Counter)
    plays: int = 0
    auto: int = 0
    actions: int = 0
    wall_ns: int = 0
    single_dialogue_input: int = 0
    won: bool = False
    status_samples: dict[str, tuple[str, ...]] = field(default_factory=dict)


class Dialogue:
    def __init__(self, tokenizer: str) -> None:
        self.tokenizer = load_local_tokenizer(tokenizer)
        self.chat_template = self.tokenizer.get_chat_template(tools=TOOLS).replace(
            'You may call one or more functions to assist with the user query.',
            'Call only one function at a time, then read its result.',
        )
        self.arguments_as_object = 'tool_call.arguments|items' in self.chat_template
        self.system = {'role': 'system', 'content': SYSTEM}
        self.stable = self.stable_prefix(TOOLS)
        self.history: list[dict[str, Any]] = []
        self.tokens: list[int] = []
        self.requests, self.segment = 0, 0

    def template_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.arguments_as_object:
            return messages
        return [
            {**m, 'tool_calls': [
                {**c, 'function': {**c['function'], 'arguments': json.loads(c['function']['arguments'])}}
                for c in m['tool_calls']
            ]} if m.get('tool_calls') else m
            for m in messages
        ]

    def render(self, messages: list[dict[str, Any]], *, prompt: bool, tools: list[dict[str, Any]] | None = TOOLS) -> list[int]:
        return list(self.tokenizer.apply_chat_template(self.template_messages(messages), tools=tools,
                                                       chat_template=self.chat_template, tokenize=True,
                                                       add_generation_prompt=prompt))

    def render_text(self, messages: list[dict[str, Any]], *, prompt: bool = False) -> str:
        return self.tokenizer.apply_chat_template(self.template_messages(messages), tools=TOOLS,
                                                  chat_template=self.chat_template, tokenize=False,
                                                  add_generation_prompt=prompt)

    def stable_prefix(self, tools: list[dict[str, Any]] | None) -> list[int]:
        try:
            return self.render([self.system], tools=tools, prompt=False)
        except TemplateError as exc:
            if 'No user query found in messages' not in str(exc):
                raise
        # Qwen3.8 要求有 user；取两条不同开场共同拥有的固定前缀。
        one, two = (self.render([self.system, {'role': 'user', 'content': text}], tools=tools, prompt=False)
                    for text in ('甲', '乙'))
        return one[:common_prefix_length(one, two)]

    def definition_tokens(self) -> int:
        return len(self.stable) - len(self.stable_prefix(None))

    def prepare(self, page: Page, round_label: str, turn: int) -> tuple[dict[str, Any] | None, int, int]:
        anchor = None
        if turn != self.segment:
            anchor = {'role': 'user', 'content': page.text(round_label, opening=True)}
            self.history = [self.system, anchor]
            self.segment, self.requests = turn, 0
        if self.requests >= MAX_CALLS_PER_TURN:
            raise RuntimeError(f'{round_label}超过{MAX_CALLS_PER_TURN}次工具调用，终止战斗')
        self.requests += 1
        self.tokens = self.render(self.history, prompt=True)
        prefix = len(self.stable)
        if self.tokens[:prefix] != self.stable:
            raise ValueError('system 和 tools 不是独立稳定前缀')
        return anchor, prefix, len(self.tokens) - prefix

    def exchange(self, number: int, name: str, args: dict[str, Any], content: str) -> tuple[dict[str, Any], dict[str, Any], int]:
        identifier = f'call_{number}'
        call = {'role': 'assistant', 'tool_calls': [tool_call(name, args, identifier)]}
        result = {'role': 'tool', 'tool_call_id': identifier, 'content': content}
        with_call = self.render([*self.history, call], prompt=False)
        shared = common_prefix_length(self.tokens, with_call)
        output = len(with_call) - shared
        self.history.extend([call, result])
        return call, result, output


def tool_call(name: str, args: dict[str, Any], identifier: str) -> dict[str, Any]:
    return {'id': identifier, 'type': 'function', 'function': {'name': name, 'arguments': dumps(args)}}


def grouped(steps: list[Step]):
    group: list[Step] = []
    spent: set[int] = set()
    for step in steps:
        k = step.key[0]
        uid = step.before.page.hand_ids[step.key[1]] if k == 'play' else None
        if group and (group[0].key[0] != 'play' or k not in {'play', 'end_turn'} or
                      (uid is not None and (uid in spent or uid not in group[0].before.page.hand_ids))):
            yield group
            group = []
            spent.clear()
        group.append(step)
        if uid is not None:
            spent.add(uid)
        if stop_reason(step) != FINISHED or k != 'play':
            yield group
            group = []
            spent.clear()
    if group:
        yield group


def tool_arguments(group: list[Step]) -> tuple[str, dict[str, Any], list[Any]]:
    step = group[0]
    k = step.key
    if k[0] == 'play':
        ids = step.before.page.hand_ids
        items: list[Any] = []
        for s in group:
            if s.key[0] != 'play':
                continue
            n = ids.index(s.before.page.hand_ids[s.key[1]]) + 1
            target = target_ref(s.before, s.key)
            foes = sum(not e['out_of_combat'] for e in s.before.view['enemies'])
            explicit = target is not None and (foes > 1 or len(target_keys(s.before, 'play', s.key[1])) > 1)
            items.append([n, target] if explicit else n)
        return '出牌', {'序列': items, **({'结束回合': True} if group[-1].key[0] == 'end_turn' else {})}, items
    if k[0] == 'end_turn':
        return '结束回合', {}, [{}]
    if k[0] == 'choose':
        params = {'选项': [step.before.option_number(i) for i in k[1]]}
        return '选择', params, [params]
    slots = [p['slot'] for p in step.before.view['player']['potions']]
    params: dict[str, Any] = {'药水': slots.index(k[1]) + 1}
    if k[0] == 'discard_potion':
        params['动作'] = '丢弃'
    elif len(target_keys(step.before, 'potion', k[1])) > 1:
        params['目标'] = target_ref(step.before, k)
    return '药水', params, [params]


def batch_result(public: PublicView, before: Board, name: str, items: list[Any],
                 advance: Callable[[tuple[Any, ...]], Step], timing: list[int] | None = None, *, end_turn: bool = False,
                 round_label: str | None = None, separate_turns: bool = False) -> Result:
    """解释分批请求；运行时把跨回合的起手效果和快照留给新段首屏。"""
    plan = [*items, '结束回合'] if end_turn else items
    spent: set[int] = set()
    summaries: list[str] = []
    batch_audit: list[tuple[Step, list[str]]] = []
    after = before
    enemy_moves: list[str] = []
    turn_start: list[str] = []
    shown_round = round_label or f"第{before.view['turn']}回合"
    reason = FINISHED
    for i, item in enumerate(plan):
        start = perf_counter_ns()
        try:
            if name == '出牌' and i < len(items) and item == '结束回合':
                raise ValueError('结束回合请填写布尔参数，不放在序列内')
            key = bind_batch(after, name, plan, i, before.page.hand_ids, spent)
        except ValueError as exc:
            if timing is not None:
                timing.append(perf_counter_ns() - start)
            record_batch(batch_audit, public)
            return Result(f'第{i + 1}项不合法：{exc}', summaries, items[i:], after.page.text(shown_round), enemy_moves, turn_start)
        if timing is not None:
            timing.append(perf_counter_ns() - start)
        step = advance(key)
        start = perf_counter_ns()
        after = step.after
        shown_round = step.next_round
        if key[0] == 'play':
            number = item[0] if isinstance(item, list) else item
            if isinstance(number, int):
                spent.add(number)
        reason = stop_reason(step)
        if timing is not None:
            timing.append(step.stop_ns + perf_counter_ns() - start)
        if separate_turns:
            regular, starting = player_start_events(step)
            own, moves, enemy_head, enemy_tail = live_enemy_events(step, regular)
            move_lines = [*effect_lines(public, step, enemy_head), *enemy_summaries(public, step, moves),
                          *effect_lines(public, step, enemy_tail)]
            # 起手即终局没有新首屏，保留已经发生的起手效果。
            start_lines = [] if step.new_turn and '战斗终局' not in step.tags else effect_lines(public, step, starting)
        else:
            regular, starting = turn_start_events(step.events)
            own, moves = split_enemy_events(replace(step, events=regular))
            move_lines = enemy_summaries(public, step, moves)
            start_lines = effect_lines(public, step, starting)
        summaries.append(step_summary(public, step, item, own))
        enemy_moves.extend(move_lines)
        turn_start.extend(start_lines)
        if AUDIT and len(plan) > 1:
            batch_audit.append((step, [summaries[-1], *move_lines, *start_lines]))
        if reason != FINISHED:
            break
    if not summaries:
        reason = '第1项不合法：序列需要至少1张牌，现有0张；也可单独调用结束回合'
    if reason == RANDOM_REVEAL:
        reason = FINISHED  # 详见实际结果；未执行项目仍原样列出。
    record_batch(batch_audit, public)
    state = '' if separate_turns and reason == NEW_TURN else after.page.text(shown_round)
    return Result(reason, summaries, items[len(summaries):], state, enemy_moves, turn_start)


def make_exchange(fight: Fight, dialogue: Dialogue, public: PublicView, group: list[Step]) -> None:
    name, args, items = tool_arguments(group)
    trace = iter(group)

    def advance(key: tuple[Any, ...]) -> Step:
        step = next(trace)
        if step.key != key and (key[0] != 'choose' or step.key[0] != 'choose' or
                                {step.before.option_number(i) for i in key[1]} !=
                                {step.before.option_number(i) for i in step.key[1]}):
            raise ValueError('工具没有绑定到老师的实际动作或等价牌面')
        return step

    before = group[0].before
    anchor, prefix, added = dialogue.prepare(before.page, group[0].round_label, group[0].turn)
    timing: list[int] = []
    payload = batch_result(public, before, name, items, advance, timing, end_turn=args.get('结束回合', False),
                           round_label=group[0].round_label)
    reason = payload.reason
    if reason.startswith(TERMINAL):
        reason = TERMINAL
    if reason not in STOP_REASONS or next(trace, None) is not None or payload.rest:
        raise RuntimeError(f'老师轨迹与工具停点不匹配：{payload}')
    fight.reasons[reason] += 1
    fight.turn_asks[group[0].turn] += 1
    call, result, output = dialogue.exchange(len(fight.requests) + 1, name, args, payload.text())
    fight.requests.append(Request(anchor, call, result, dialogue.segment, group[0].round_label,
                                  prefix, added, output, sum(timing), group[-1].after, group))


def last_move_text(public: PublicView, step: Step, move: dict[str, Any], events: list[dict[str, Any]]) -> str:
    code = move['move_id'].upper()
    name = move_name(public, move)
    if 'STUN' in code or name in {'晕眩', '眩晕'}:
        return '无行动'
    unit = move['monster']
    hits: Counter[int] = Counter()
    changes = []
    for event in events:
        kind = event['kind']
        if 'trigger_id' in event:
            continue
        if kind == 'damage' and (event.get('dealer') or {}).get('uid') == unit['uid']:
            hits[event['blocked'] + event['unblocked']] += 1
        elif kind == 'block' and event['receiver']['uid'] == unit['uid'] and event['amount']:
            changes.append(f"获得{event['amount']}格挡")
        elif kind == 'power' and event['amount']:
            power = public.name('powers', event['power'])
            verb = '获得' if event['receiver']['uid'] == unit['uid'] else '给予'
            if event['amount'] < 0:
                verb = '失去' if verb == '获得' else '移除'
            changes.append(f"{verb}{abs(event['amount'])}层{power}")
    generated = Counter(event_card_name(public, e['card'], e['upgraded']) for e in events
                        if e['kind'] == 'card_generated' and 'trigger_id' not in e)
    changes.extend(f'加入{n}张{title}' for title, n in generated.items())
    impacts = [f'攻击{value}' + (f'×{n}' if n > 1 else '') for value, n in hits.items()] + changes
    for i, raw in enumerate(step.before.raw['encounter']):
        if raw['uid'] != unit['uid'] or raw['move_state'] != move['move_id']:
            continue
        intent = step.before.page.enemies.get(step.before.slots[i], '').partition('|意图: ')[2].partition('|')[0]
        for part in intent.split(' + '):
            if part in {'召唤', '逃跑', '睡眠'}:
                impacts.append(part)
        break
    description = ' + '.join(dict.fromkeys(impacts))
    return f'{name}（{description}）' if name and description else name or description or '无行动'


def observe_events(public: PublicView, before: Board, after: Board, events: list[dict[str, Any]],
                   pending_moves: dict[int, str], *, new_turn: bool) -> None:
    """只用实战事件递推累计掉血和上一回合招式。"""
    after.page.hp_lost = before.page.hp_lost + sum(
        e['hp_before'] - e['hp_after'] for e in events if e['kind'] == 'damage' and e['receiver']['kind'] == 'player'
    )
    slots = {e['uid']: b.slots[i] for b in (before, after) for i, e in enumerate(b.raw['encounter'])}
    step = Step(before, after, ('end_turn',), events, set(), 0, '', '')
    _, moves = split_enemy_events(step)
    for move, results in moves:
        if move['monster']['uid'] in slots:
            slot = slots[move['monster']['uid']]
            pending_moves[slot] = last_move_text(public, step, move, results)
    if new_turn:
        after.page.last_moves = pending_moves.copy()
        pending_moves.clear()
    else:
        after.page.last_moves = before.page.last_moves


def battle_dialogue_input(fight: Fight, dialogue: Dialogue) -> int:
    """相同轨迹、格式和工具；对照仅在战斗开场追加一次 user。"""
    assert fight.requests[0].anchor is not None
    messages = [dialogue.system, fight.requests[0].anchor]
    total = 0
    for request in fight.requests:
        total += len(dialogue.render(messages, prompt=True))
        messages.extend([request.call, request.result])
    return total


def replay(row: dict[str, Any], source: str, tokenizer: str) -> Fight:
    from sim.env import CombatTeacher

    engine: Any = import_module('sts2_rs')
    if row.get('pending_choice_turn1'):
        raise ValueError('入场序列化无法恢复已打开的选择屏')
    info = row['rm']
    dialogue = Dialogue(tokenizer)
    started = perf_counter_ns()
    if int(info['ascension']) != 10:
        raise ValueError('只预览进阶10战斗')
    rm = engine.RunManager(seed=int(info['seed']), character=row['character'],
                           ascension_level=10, game_version=info['game_version'])
    rm.debug_enter_combat(engine.state_from_dict(row['state']), row['room_type'])
    rm.set_record_combat_log(True)
    if hasattr(rm, 'set_record_combat_triggers'):
        rm.set_record_combat_triggers(True)
    log_offset, trigger_offset = len(rm.combat_log()), 0
    teacher = CombatTeacher(seed=0, sims=SIMS, boss_sims=SIMS).agent
    view = Preview(row)
    fight = Fight(row['key'], view.public.name('encounters', row['encounter']), source)

    def board(terminal: bool = False) -> Board:
        return view.board(rm.combat_state(), [] if terminal else [run_action(a) for a in rm.available_actions()])

    steps: list[Step] = []
    current = board()
    turn, started_round, extra = 1, current.view['turn'], False
    pending_moves: dict[int, str] = {}

    while fight.actions < 3000:
        record = teacher.step(rm)
        if record is None or rm.combat_log_dropped():
            raise RuntimeError('老师动作或战斗事件缺失')
        action = run_action(record['action'])
        key = action_key(action)
        fight.actions += 1
        fight.plays += key[0] == 'play'
        terminal = rm.phase() != 'combat' or rm.is_over()
        after = board(terminal)
        events, log_offset, trigger_offset = events_since(rm, log_offset, trigger_offset)
        fight.auto += sum(e['kind'] == 'card_play_started' and e['auto_played'] for e in events)
        ended = key[0] == 'end_turn'
        advanced = (after.view['turn'] != current.view['turn'] or (ended or current.suspended) and not after.suspended)
        stop_started = perf_counter_ns()
        tags = breakpoints(current, after, events, key, end=ended or advanced, terminal=terminal)
        stop_ns = perf_counter_ns() - stop_started
        fight.stops.update(tags)
        old_label, old_turn = page_round(current, started_round, extra), turn
        new_turn = advanced and not terminal and not after.suspended
        if new_turn:
            turn += 1
            extra = after.view['turn'] == started_round
            started_round = after.view['turn']
        observe_events(view.public, current, after, events, pending_moves, new_turn=new_turn)
        steps.append(Step(current, after, key, events, tags, old_turn, old_label,
                          page_round(after, started_round, extra), stop_ns, new_turn))
        if not terminal:
            capture_status_examples(fight, after)
        current = after
        if terminal:
            challenge = mark_challenge(steps[-1])
            fight.won = challenge['killed_in_time'] if challenge is not None else current.raw['phase'] == 'Victory'
            if not fight.won and current.raw['phase'] != 'Defeat' and challenge is None:
                raise ValueError('未得到战斗终局')
            for group in grouped(steps):
                make_exchange(fight, dialogue, view.public, group)
            fight.wall_ns = perf_counter_ns() - started
            fight.single_dialogue_input = battle_dialogue_input(fight, dialogue)
            return fight
    raise RuntimeError('超过3000步，战斗未完结')


def capture_status_examples(fight: Fight, board: Board) -> None:
    p = board.view['player']
    examples = fight.status_samples
    statuses = [name for name in ('力量', '虚弱', '敏捷', '脆弱') if name in effects(p)]
    if any('易伤' in effects(e) for e in board.view['enemies'] if not e['out_of_combat']):
        statuses.append('易伤')
    for name in statuses:
        if name in examples:
            continue
        field = 'block' if name in {'敏捷', '脆弱'} else 'per_target_damage'
        lines = [f'{i}. {line}' for i, (card, line) in enumerate(zip(board.view['hand'], board.page.hand, strict=True), 1)
                 if card.get(field) and '当前不可打出' not in line]
        if lines:
            examples[name] = (f"玩家: {board.page.fields['玩家']}",
                              *(f'敌{i} {line}' for i, line in board.page.enemies.items() if name == '易伤'),
                              '手牌摘录:', *lines[:2])


def status_markdown(fights: list[Fight]) -> str:
    parts = ['## 有状态时的手牌实值', '以下为四场实际页面摘录。伤害为结算了修正的每击数值，尚未扣敌人格挡。']
    for name in ('力量', '虚弱', '易伤', '脆弱', '敏捷'):
        for f in fights:
            if sample := f.status_samples.get(name):
                parts.append(f'**{name} · {f.title}**\n\n```text\n' + '\n'.join(sample) + '\n```')
                break
    return '\n\n'.join(parts)


def discard_example(row: dict[str, Any]) -> str:
    engine: Any = import_module('sts2_rs')
    view = Preview(row)
    rm = engine.RunManager(seed=int(row['rm']['seed']), character=row['character'], ascension_level=10,
                           game_version=row['rm']['game_version'], player_choices=True)
    rm.debug_enter_combat(engine.state_from_dict(row['state']), row['room_type'])

    def board() -> Board:
        legal = [a if a['action'] == 'discard_potion' else run_action(a) for a in rm.available_actions()]
        return view.board(rm.combat_state(), legal)

    before = board()
    args = {'药水': 1, '动作': '丢弃'}

    def advance(key: tuple[Any, ...]) -> Step:
        assert rm.take_action({'action': 'discard_potion', 'potion_slot': key[1]}) == 'advanced'
        after = board()
        assert len(after.view['player']['potions']) == len(before.view['player']['potions']) - 1
        assert after.view['turn'] == before.view['turn']
        return Step(before, after, key, [], set(), 1, '第1回合', '第1回合')

    payload = batch_result(view.public, before, '药水', [args], advance)
    assert payload.reason == FINISHED
    return ('## 战斗内丢弃药水（独立实测）\n\n'
            '`sim/patches/0009-player-choices.patch:93–124`：U43 在显式开启 `player_choices` 的可出牌阶段列出弃瓶动作，'
            '执行时从战斗药栏移除该瓶，不饮用。\n\n'
            '在一群史莱姆的同一真实入场另起局演示；不计入四场老师统计。\n\n'
            f"药水{before.page.fields['药水']} → 调用 `药水`：`{dumps(args)}`\n\n```text\n{payload.text()}\n```")


def table(head: list[str], rows: list[list[Any]]) -> str:
    def line(items: list[Any]) -> str:
        return '| ' + ' | '.join(map(str, items)) + ' |'
    return '\n'.join([line(head), line(['---'] * len(head)), *(line(r) for r in rows)])


def round_spreads(turns: list[list[Request]], spread: Callable[[list[int]], str]) -> list[Any]:
    return [len(turns), spread([sum(r.prefix for r in rs) for rs in turns]),
            spread([sum(r.added for r in rs) for rs in turns]),
            spread([sum(r.prefix + r.added for r in rs) for rs in turns]),
            spread([sum(r.output for r in rs) for rs in turns]), spread([len(rs) for rs in turns])]


def stats(fights: list[Fight], tool_tokens: int) -> str:
    compare = all(f.key in PREVIOUS_CALLS for f in fights)

    def values(f: Fight) -> list[int]:
        old = [PREVIOUS_CALLS[f.key], PREVIOUS_OUTPUT[f.key]] if compare else []
        return [f.plays, f.auto, *old, len(f.requests), f.actions, sum(r.prefix for r in f.requests),
                sum(r.added for r in f.requests), sum(r.output for r in f.requests),
                sum(r.call['tool_calls'][0]['function']['name'] == '出牌' for r in f.requests),
                sum(v == 1 for v in f.turn_asks.values()), len(f.turn_asks)]

    def show(v: list[int]) -> list[Any]:
        return [*v[:-3], v[-3], f'{v[0] / v[-3]:.2f}' if v[-3] else '—', f'{v[-2]}/{v[-1]}（{v[-2] / v[-1]:.1%}）']

    vals = [values(f) for f in fights]
    columns = list(zip(*vals, strict=True))
    ratios = [v[-2] / v[-1] for v in vals]
    summaries = [[f.title, *show(v)] for f, v in zip(fights, vals, strict=True)]
    summaries.append(['合计', *show([sum(c) for c in columns])])
    per_play = [v[0] / v[-3] for v in vals if v[-3]]
    for label, stat in (('最小', min), ('中位', median), ('最大', max)):
        summaries.append([label, *(f'{stat(c):g}' for c in columns[:-2]),
                          f'{stat(per_play):.2f}' if per_play else '—', f'{stat(ratios):.1%}'])
    round_rows = []
    comparison = []
    all_turns = []

    def spread(nums: list[int]) -> str:
        return f'{min(nums)}/{median(nums):g}/{max(nums)}'

    for f in fights:
        turns: dict[int, list[Request]] = {}
        for r in f.requests:
            turns.setdefault(r.segment, []).append(r)
        all_turns.extend(turns.values())
        round_rows.append([f.title, *round_spreads(list(turns.values()), spread)])
        comparison.append([f.title, sum(r.prefix + r.added for r in f.requests), f.single_dialogue_input])
    round_rows.append(['四场合并', *round_spreads(all_turns, spread)])
    comparison.append(['合计', sum(r.prefix + r.added for f in fights for r in f.requests),
                       sum(f.single_dialogue_input for f in fights)])
    def count_table(attr: str, keys: tuple[str, ...]) -> str:
        counts = []
        for key in keys:
            group = [getattr(f, attr)[key] for f in fights]
            counts.append([key, *group, sum(group), min(group), f'{median(group):g}', max(group)])
        return table(['类别', *(f.title for f in fights), '合计', '最小', '中位', '最大'], counts)
    return '\n\n'.join([
        '## 实测统计',
        table(['战斗', '手动出牌', '自动出牌', *(['上版调用', '上版输出'] if compare else []), '本版调用', '一动作一问',
               '前缀', '新增输入', '输出', '出牌调用', '张／出牌调用', '一答完回合'], summaries),
        f'本地 Qwen3 工具定义及模板包装（每次请求）：**{PREVIOUS_TOOL_TOKENS} → {tool_tokens} token**，已计入稳定前缀。',
        '**每回合合计：最小／中位／最大**',
        table(['战斗', '回合数', '稳定前缀 token', '新增输入 token', '总输入 token', '输出 token', '调用次数'], round_rows),
        '**同一批调用的总输入对照**（工具、动作、返回相同；整场一段只给一次开场页，不重开、不截历史）',
        table(['战斗', '一回合一段', '一场战斗一段'], comparison),
        '**工具停止原因**（每次调用一个）', count_table('reasons', STOP_REASONS),
        '**结算事件次数**（每步同类计一次；事件不一定停，如击杀或确定生成）', count_table('stops', CATEGORIES),
    ])


def timing_markdown(fights: list[Fight]) -> str:
    rows = []
    for label, group in [*((f.title, [f]) for f in fights), ('合计', fights)]:
        samples = [r.harness_ns / 1000 for f in group for r in f.requests]
        p95 = quantiles(samples, n=100, method='inclusive')[94] if len(samples) > 1 else samples[0]
        wall = sum(f.wall_ns for f in group)
        harness_ms = sum(samples) / 1000
        rows.append([label, len(samples), f'{min(samples):.1f}/{median(samples):.1f}/{p95:.1f}/{max(samples):.1f}',
                     f'{harness_ms:.3f}', f'{wall / 1e9:.3f}', f'{harness_ms * 1e6 / wall:.4%}'])
    return '\n\n'.join([
        '## 执行胶水开销',
        ('单进程、单环境，用 `perf_counter_ns` 按调用累计名称绑定、合法集合查询和停点判定。'
        '不含模拟器调用、老师搜索、观察和结果排版、tokenizer、文件写入与首次模型词表加载。'
        '整场分母从战斗重建到最后一个工具回包构造完毕，包含老师搜索、模拟器与对话渲染；未发在线模型请求。'
         '中间重复计时仅用于这份预览，训练时建议抽样记录。'),
        table(['战斗', '调用数', '每次调用胶水 µs（最小／中位／P95／最大）', '胶水合计 ms', '整场墙钟 s', '胶水／整场墙钟'], rows),
        ('训练验收建议：同一批真实对局分别打点 `模拟器`、`序列化／渲染`、`模型 I/O`、`执行胶水`，'
        '目标执行胶水 P95 < 250 µs／次、总量 < 1% 整局墙钟，再看去掉模型 I/O 的占比。'
        'Python 工具用一个名称到函数的字典，单进程内按顺序推进；扩吞吐时多进程各自独占环境。'
        '不加锁、总线或恢复层。现有 Rust–Python 绑定进程内使用；本预览没有 Node↔Python 桥。'
         '若引入桥，单列编解码、复制、往返与排队耗时，按同一负载比较 P50/P95、吞吐和回放定位难度再决定。'),
    ])


def battle_markdown(f: Fight) -> str:
    lines = [f'## {f.title}', f'入场：`{f.key}`（`{f.source}`） · {"胜利" if f.won else "失败"}', '']
    for i, r in enumerate(f.requests, 1):
        why = ' · 回合开场页' if r.anchor else ''
        lines.extend([f'### 调用 {i} · 第{r.segment}段 · {r.round_label}{why}', ''])
        if r.anchor:
            lines.extend(['```text', r.anchor['content'], '```', ''])
        call = r.call['tool_calls'][0]['function']
        lines.extend([f"调用 `{call['name']}`：`{call['arguments']}`", '',
                      '```text', r.result['content'], '```', ''])
    return '\n'.join(lines)


def opening_example(fights: list[Fight]) -> str:
    sample = next((f for f in fights if f.key == DEFAULT_KEYS[0]), None)
    if sample is None:
        return ''
    request = sample.requests[0]
    assert request.anchor is not None
    call = request.call['tool_calls'][0]['function']
    payload = request.result['content']
    return '\n'.join([
        '## 30 秒示例：一次调用打出三张牌并结束回合', '',
        '开场页：', '', '```text', request.anchor['content'], '```', '',
        f"调用 `{call['name']}`：`{call['arguments']}`", '',
        '工具返回：', '', '```text', payload, '```',
    ])


def route_example(dialogue: Dialogue) -> str:
    """重放紧凑预览第 1 局的开局选择和首个地图动作，不读取其战斗决策。"""
    from sim.env import SpireEnv

    route = ('战(1,1)→战(0,2)→战(0,3)→战(0,4)→战(1,5)→?(2,6)→火(1,7)→精(0,8)→宝(0,9)'
             '→精(0,10)→?(0,11)→?(0,12)→?(0,13)→精(0,14)→火→首领(3,16)')
    env = SpireEnv().reset(35, 'Ironclad', 10, mode='agent', player_choices=True)
    env.step({'action': 'event_choice', 'idx': 0})
    env.set_route_group(route)
    assert env.rm is not None
    if hasattr(env.rm, 'set_record_combat_triggers'):
        env.rm.set_record_combat_triggers(True)
    env.step_route_group()
    assert env.phase == 'combat' and env.rm is not None
    preview = Preview({'rm': {'game_version': env.version, 'ascension': env.ascension},
                       'act': 1, 'floor': 1, 'room_type': 'monster'}, env=env)
    board = preview.board(env.rm.combat_state(), [run_action(a) for a in env.rm.available_actions()])
    opening_events, _, _ = events_since(env.rm, 0, 0)
    show_combat_start(preview.public, board, opening_events)
    page = board.page
    assert page.route.replace('[', '').replace(']', '') == route
    opening = page.text('第1回合', opening=True)
    without = opening.replace('计划路线: ' + page.route + '\n', '', 1)
    one, two = (len(dialogue.render([dialogue.system, {'role': 'user', 'content': text}], prompt=True))
                for text in (without, opening))
    return ('## 带本幕计划的真实战斗\n\n'
            '紧凑预览第 1 局（种子35）第 1 层：选择小型扭蛋并按模型制定的计划进入小啃兽战斗。'
            f'同一开场请求，加入计划路线后由 {one} 增至 {two} token（+{two-one}）；本例不计入四场统计。\n\n'
            f'```text\n{opening}\n```')


def main() -> int:
    # 普查依赖本模块的渲染器；仅在生成预览文档时加载普查夹具。
    audit: Any = import_module('scripts.combat_harness_audit')

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entries', type=Path, default=DEFAULT_ENTRIES)
    parser.add_argument('--keys', nargs='+', default=DEFAULT_KEYS)
    parser.add_argument('--tokenizer', default=DEFAULT_TOKENIZER)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    configure()
    mi = read_entries(args.entries, args.keys)
    fights = []
    for k in args.keys:
        print(f'重打 {k}', flush=True)
        f = replay(*mi[k], args.tokenizer)
        fights.append(f)
        print(f'{f.title}：手动出牌 {f.plays}，问 {len(f.requests)}/{f.actions}，回合 {len(f.turn_asks)}', flush=True)
    dialogue = Dialogue(args.tokenizer)
    tool_tokens = dialogue.definition_tokens()
    summary = stats(fights, tool_tokens)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    performance = timing_markdown(fights)
    discard = discard_example(mi[DEFAULT_KEYS[0]][0]) if DEFAULT_KEYS[0] in mi else ''
    pile_choice = audit.real_hologram(audit.Coverage())
    args.out.write_text('\n\n'.join(['# 局内回合对话预览', opening_example(fights), status_markdown(fights),
                                      INTRO, ROUND_PAGE, PAGE_DIFF, route_example(dialogue), encyclopedia_examples(), pile_choice,
                                      template_example(fights, dialogue, tool_tokens), discard, summary, performance,
                                      audit_markdown(fights), KNOWN, DECISIONS, '## 完整对话',
                                      '每段对应一个回合，首问使用同一个 system 和 tools。以下文本块为该回合首条 user 消息或工具返回的原文。',
                                      *(battle_markdown(f) for f in fights)]) + '\n', encoding='utf-8')
    print(summary + '\n\n' + performance)
    return 0


INTRO = '''## 样本与读法

四场 v0.111.0 进阶10真实入场：铁甲战士的普通、精英、首领各一场，另加一场有发现、抽牌和选牌的静默猎手战斗。使用诚实 MCTS 实打，固定搜索种子0、每步最多1,000次、`c_puct=1.0,leaf_playouts=4`，保留原药栏。老师逐动作重新搜索；这里只将真实动作按公开停点拼成回复，衡量这种排版可合并多少问。样例供人工验收，不入训。

## 写法与读法

- 每回合开一段新对话，整场战斗是外层循环。回合首条 user 消息和行动返回共用完整状态；首条消息列三堆内容，行动返回只列三堆张数。
- 用词表：生命用 `当前/上限`，失去生命写「掉N血」；「格挡」在状态栏记 `N挡`；死亡写「阵亡」，逃跑写「逃离」；手牌用「牌号」，敌人和友方用「目标号」，药水用「栏位号」，选择用「选项号」。
- `出牌({"序列":[[3,1],2],"结束回合":true})`。用最近所见完整手牌的编号；打出3号不会挪动4号，下次整手重发才重编。单体目标用敌号，友方用字符串 `"友1"` 等。按牌面确定是否指定目标；无须指定目标或只有一个合法目标时，只写牌号。可选目标比场上敌人少时才在牌面末尾列出。X费按执行时资源结算。
- 挂起选择用当前选项号，如 `选择({"选项":[2]})`。药水用当前药水行从左到右数瓶号，短且能区分同名瓶；如 `药水({"药水":1})` 默认使用，丢弃填写 `"动作":"丢弃"`。每次只调用一个工具。
- 行动返回依次给结果、敌方行动（发生时才有）、停在、完整状态；需要选择时末尾列用途和选项。`查看` 只查当前三堆：抽牌堆无序归并，已知置顶／置底单列。`百科` 用名称或描述关键词查静态知识。两者只返回内容，不推进战斗或改变牌号。

### 稳定系统消息

```text
''' + SYSTEM + '''
```

## 执行与停点

逐项用模拟器当步的合法动作绑定并执行；已执行不可撤销。未执行的序列项原样返回，空则省略；结束回合布尔值不计作序列项。`结束回合:true` 只在序列走完且没有触发停点时执行。停点只有四种：

| 停点 | 判定 |
| --- | --- |
| 新信息 | 实际抽到此前未知的牌，或随机生成／变形有公开结果，或随机效果改变手牌或选项。用抽牌事件、已知牌位置和随机流变化判定；不知道的顺序和随机游标不进入页面。 |
| 需要选择 | `pending_choice()` 打开即停，列用途、数量和选项，例如发现、弃牌、消耗、保留、升级、取回或变化。 |
| 下一项不合法 | 执行前停，指出哪项和原因，例如能量不足、牌已不在手或目标退场；返回当前可用信息。 |
| 执行完或战斗结束 | 列表用完即返回；终局优先返回胜负。 |

击杀、确定性生成、已知置顶抽取、确定性数值变化都不单独停。终局优先，其次选择、进入新回合、抽到新牌；其他随机结算用「执行完」并列出实际结果及仍未执行的序列项。

同一回合内续接，最多12次工具调用；第13次报错并终止战斗。回合结束动作先返回敌方行动和新状态，再由外层用同一状态发下一回合的开场页。结算中遇到选择时仍留在当前段；选择结算后进入新回合才开下一段。

**统计口径：** 一动作一问包含手动出牌、用药、每次选单和结束回合（含只有一个合法动作）；自动出牌记账不提问。回合含额外回合和终局的最后一个玩家回合；一次答完指该回合从首个请求到结束／终局仅一问。均张数＝手动牌数／`出牌` 调用数，不把末尾的结束标记计作一张牌。合计用合并后的分母，战斗表的最小／中位／最大按四场取。每次请求的稳定前缀只计 system＋tools（含聊天模板包装），其余 token 都计为新增，包括同回合的对话历史；按回合加总后取最小／中位／最大。输出计实际模板追加的助手调用段。每回合最后一次工具返回会展示，但不进入任何后续模型请求；下回合改用新的开场页。计数不等于服务端实测缓存。'''

ROUND_PAGE = r'''## 回合局面信息定义

回合开场与行动返回使用相同的状态顺序；开头和牌堆明细只在开场列出。

| 行 | 来源与取值 |
| --- | --- |
| 开头行 | 版本、官方角色名、进阶、入场幕层与房型、当前遗物。只给已核验的可见计数加 `_计数`（包含有效的0）；无遗物写「无」。工具返回从回合和累计掉血开始，只单列带计数的遗物。 |
| `计划路线:` | 开场总览下一行；本幕已有计划时显示，方括号标出当前房间。已离开的问号房显示实际房型，末火写 `火`。无计划或行动返回不显示。 |
| `战斗开始:` | 第一回合开场前列已结算的开场触发，无触发省略。之后只在行动返回的 `回合开始:` 列回合开始触发，下一回合开场不重复。 |
| `第N回合\|本场已掉M血` | 回合号来自模拟器，额外回合加 `（额外）`、仍单开一段。累计掉血从入场起按已发生的玩家生命损失加总，不含被格挡部分，治疗不冲减。 |
| `遗物计数:` | 行动返回才列，只列带可见计数的遗物；没有则省略。 |
| `玩家`、`能量`、`金币` | 玩家行列生命／上限、格挡和状态；夹击时追加 `面向左` 或 `面向右`。能量为当前／回合基础能量，储君另列辉星。战斗中有债务或生效的黄金印时列金币。 |
| `药水（已用栏位／总栏位）` | 当前装有药水的栏位数和容量；药水逐个标出调用所用的栏位号，空栏写「无」。 |
| 资源与友方 | 故障机器人示例：`充能球 2/3（先生成的先激发）: 1.闪电（被动3／激发8）, 2.冰霜（被动2／激发5）`。有球才写激发顺序，空位不编号。亡灵契约师列灵魂分布。友方行位于计数与敌方攻击合计之间；奥斯提活着时列作 `友1`。 |
| 计数 | 列本回合出牌及攻击／技能／能力数；非零时附消耗、牌获格挡、命中、受伤和已打魂缚牌标记。本场列非零的抽牌、出牌、消耗、未挡受击数。 |
| `敌方攻击合计` | 活敌当前攻击意图的实值总和，多段按每击×次数，未扣格挡。无攻击为0；攻击数值未公开时写「未知」。 |
| `敌N …` | 按整场固定编号列生命、格挡、状态和意图；夹击侧别为 `（左·背后）` 等，攻击合计只用当前朝向。待复活敌人保留原编号并标 `待复活·不可选中`；实验体显示当前形态。引擎列序与编号不同时另列 `敌方顺序`。首个玩家回合省略 `上回合`。此后列实际行动，如 `上回合: 冲撞（攻击4）`；没有官方名只写行动，如 `上回合: 攻击11`。没有行动写 `上回合: 无行动`；有多次行动取最后一次。 |
| `手牌` | 当前顺序逐张列牌号、费用与可见效果；不适用或不可打出的牌标明。整手重列时更新牌号；列表执行中其余牌的牌号不变。 |
| 三堆 | 开场分别列总张数与公开内容；同名同升级状态归并。抽牌堆无序，已知置顶／置底单列，仍计入抽牌堆总数。工具返回只列三堆张数；详情用 `查看`。 |
| `选择` | 只有引擎挂起选择时列用途、张数、编号、费用与效果。三堆候选按当前牌面与可选状态归并，重复显示 `×N`；选项号只用于这次菜单，选完重新列手牌。 |

状态行列名称与层数；图标显示值与层数不同时额外列图标值。友方行也显示已提供的状态；选择期间若有尚在结算的牌，另列 `结算中`。夹击发生转向时在工具结果中提示。用 `百科` 查询夹击、朝向或具体状态。计数依赖和五角色盲读见[计数与 15 条盲读](../局内回合计数与15条盲读.md)。换回合时，行动返回和下一回合开场使用同一份结算后的状态。'''


PAGE_DIFF = '''## 页面改前／改后

| 字段 | 改前 | 改后 |
| --- | --- | --- |
| A.1 手牌 | 伤害在描述前后各写一遍，费用旁标目标类型 | `3. 打击（1费）造成6点伤害。`；合法敌方目标为真子集时只在句末列名单 |
| A.2 选项 | 独立的静态说明与数值说明 | `1. 防御（1费）获得5点格挡。 ×2` |
| A.3 结果 | 每次抽到或生成都复述牌面 | `抽到 模组改造`；`2张黏液加入你的弃牌堆`；`选择 打击：加入手牌` |
| A.5 计数 | 本场额外回合数 | 不列；历史总数没有牌、遗物或能力依赖 |
| A.6 附魔 | 牌面、附魔名称、附魔说明分别拼接 | `〔迅速2：第一次打出这张牌时，抽2张牌〕` |
| A.7 系统 | 从对话分段角度描述 | `每次只调用一个工具，读到结果再继续` |
| A.8 敌人 | 多重意图用顿号；上一回合只列招式名或省略 | `意图: 攻击 7 + 防御`；`上回合: 冲撞（攻击4）`，无名称时如 `上回合: 攻击11` |
| 被动触发 | 只列失去生命、来源分开 | `→ 触发 荆棘：敌2掉3血`；`→ 触发 手里剑：你获得1层力量，计数2→3` |
| 工具返回首行 | 再次输出版本、进阶与遗物总览 | `第2回合｜本场已掉9血`；随后仅另列带计数的遗物 |
| 多重意图 | `攻击 8、增益` | `攻击 8 + 增益` |
| 能量／辉星 | `能量: 3/3` 和 `辉星: 4` 分行 | `能量: 3/3｜辉星: 4`；括号内并列写 `（1费·2辉星）` |
| 充能球 | `1/3｜1.闪电, 2.空, 3.空` | `充能球 1/3（先生成的先激发）: 1.闪电（被动3／激发8）` |
| 自动药水 | 只有药水栏与生命变化 | `→ 触发 瓶中精灵：免于死亡，结算后生命30` |
| 工具次数 | 回合分段规则与 Qwen 单条回复混写 | 每条回复一次工具调用，本回合最多调用12次 |

三堆开场仍是无序内容摘要，逐张牌面可用 `查看`；全库占位符和条件实值的验收见覆盖普查。'''


def encyclopedia_examples() -> str:
    sections = ['## 百科查询示例', '以下返回由本地 v0.111.0 数据直接检索；不计入四场动作统计。']
    for label, keyword in (('牌名', '全息影像'), ('状态名', '脆弱'), ('描述关键词', '无法从你的牌组')):
        args = dumps({'关键词': keyword})
        sections.append(f'**{label}**　`百科`：`{args}`\n\n```text\n{encyclopedia(keyword)}\n```')
    return '\n\n'.join(sections)


def template_example(fights: list[Fight], dialogue: Dialogue, tool_tokens: int) -> str:
    fight = fights[0]
    first = fight.requests[0]
    assert first.anchor is not None
    messages = [dialogue.system, first.anchor]
    for request in fight.requests:
        if request.segment != first.segment:
            break
        messages.extend([request.call, request.result])
    rendered = dialogue.render_text(messages)
    start = rendered.index('\n<tools>\n') + 1
    end = rendered.index('\n</tools>\n', start) + len('\n</tools>')
    tool_block = rendered[start:end]
    assert sum(line.startswith('{') for line in tool_block.splitlines()) == len(TOOLS)
    exact = len(dialogue.tokenizer.encode(tool_block, add_special_tokens=False))
    return ('## 模型实际收到的原文\n\n'
            f'本地 Qwen3 模板：`<tools>` 段正文 {exact} token；加模板包装相对无工具时多 {tool_tokens} token。'
            '下方只含本回合的 system、工具定义、开场消息、工具调用和返回；下回合另开新对话。\n\n'
            f'```text\n{rendered}```')


def audit_markdown(fights: list[Fight]) -> str:
    requests = [(f.title, i + 1, r) for f in fights for i, r in enumerate(f.requests)]
    active = [(name, i, r) for name, i, r in requests if '停在: 战斗结束' not in r.result['content']]
    selectable = [triple for triple in active if triple[2].after.choice_kind]
    n_choice = min(2, len(selectable))
    other = [triple for triple in active if not triple[2].after.choice_kind]
    def spread(rows: list[Any], n: int) -> list[Any]:
        n = min(n, len(rows))
        return [rows[i * (len(rows) - 1) // (n - 1 or 1)] for i in range(n)]

    picks = sorted([*spread(other, 10 - n_choice), *spread(selectable, n_choice)],
                   key=lambda triple: (triple[2].audit_steps[0].before.page.head, triple[1]))
    state_checks = []
    for name, i, r in picks:
        # 只从单条文本取当前状态，公开牌号／选项号须与引擎合法动作一致。
        text = r.result['content']
        label = r.audit_steps[-1].next_round
        board = r.after
        state = board.page.text(label)
        assert text.endswith('\n' + state)
        for marker in ('玩家:', '能量:', '药水（', '敌方攻击合计:', '手牌:', '牌堆:'):
            assert marker in state
        if board.choice_kind:
            key = min(k for k in board.legal if k[0] == 'choose')
            args = {'选项': [board.option_number(n) for n in key[1]]}
            assert state.split('选择:', 1)[1].count('\n') == len(board.choices)
            assert bind_batch(board, '选择', [args], 0) in board.legal
            assert all(f'\n{n}. ' in state and '〔已选〕' not in state.split(f'\n{n}. ')[-1].splitlines()[0]
                       for n in args['选项'])
            action = f'选择 {dumps(args)}'
        elif keys := sorted((k for k in board.legal if k[0] == 'play'), key=str):
            key = keys[0]
            n = key[1] + 1
            target = target_ref(board, key)
            item = [n, target] if len(target_keys(board, 'play', key[1])) > 1 else n
            assert f'\n{n}. {board.page.hand[n-1]}\n' in state and '当前不可打出' not in board.page.hand[n-1]
            if isinstance(item, list) and isinstance(target, int):
                assert f'\n敌{target} ' in state
            assert bind_batch(board, '出牌', [item], 0) == key
            action = f'出牌 {dumps(item)}'
        else:
            assert ('end_turn',) in board.legal
            action = '结束回合（无可打出的牌）'
        state_checks.append([f'{name}第{i}次', action])

    numeric = []
    checked = 0
    for name, i, r in requests:
        text = r.result['content']
        assert '\n停在: ' in text and '已关闭' not in text and '：已执行' not in text and '：回合结算' not in text
        for line in (*r.after.page.hand, *r.after.page.options[1:]):
            assert '（' in line and '）' in line
            assert line.split('）', 1)[-1].strip() or '不可打出' in line
        for j, step in enumerate(r.audit_steps, 1):
            own, _ = split_enemy_events(step)
            line = text.splitlines()[j]
            assert line.startswith(f'{j}. ')
            if step.key[0] != 'play' or not any(e['kind'] in {'damage', 'block'} for e in own):
                continue
            for e in own:
                if e['kind'] == 'damage':
                    lost = e['hp_before'] - e['hp_after']
                    assert f'掉{lost}血' in line
                    if e['blocked']:
                        assert f"格挡{e['blocked']}" in line
                elif e['kind'] == 'block' and e['amount']:
                    assert f"获得{e['amount']}格挡" in line
            numeric.append([f'{name}第{i}次', line])
            checked += 1
    sample = spread(numeric, 10)
    return '\n\n'.join([
        '## 四场页面自查',
        (f'遮住历史，分层抽取 {len(state_checks)} 条未终局返回（其中 {n_choice} 条有挂起选择）：'
         '核对每条的完整页面和可据此发出的合法动作。'),
        table(['返回', '可据此发出的合法动作（仅用于核验）'], state_checks),
        (f'核对 {checked} 条含伤害／格挡的出牌结果与引擎事件，下表均匀抽取 {len(sample)} 条。'
         f'四场全部 {len(requests)} 条返回落实同一状态顺序；手牌和卡牌选项带费用与效果，不可打出的无描述牌保留不可打出标识。'),
        table(['返回', '结果原文'], sample),
    ])


KNOWN = '''## 已知问题

- `AGENTS.md:95`：榨取的常规牌面把自己多算一张。此预览对可打出的榨取只取遮蔽副本里的实际伤害，未核验时省略伤害数值；通用渲染未改。引擎只提供未悬停值的其他计算牌仍标为未悬停。'''

DECISIONS = '''## 需要拍板

1. **页面。** 《回合局面信息定义》是待确认草案；确认后用真实模型测合法率和每回合往返次数。
2. **边界。** 接入前核对中文工具名与引擎随机结算信号；缺少公开引用的选择先不开放。
3. **训练。** 用单进程顺序执行、多进程独占环境；只有同负载测出收益才引入跨语言桥。
4. **局外。** 统一工具可复用校验与审计，也要迁移协议和样本；建议局内验收后再配对比较。'''

if __name__ == '__main__':
    raise SystemExit(main())
