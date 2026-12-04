"""实测 v0.111.0 局内预览：注册表、公开页、回包、真实结算。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns
from typing import Any

from scripts.combat_turn_preview import (
    CHOICES,
    Board,
    Preview,
    Result,
    Step,
    batch_result,
    breakpoints,
    face,
    observe_events,
    show_combat_start,
    target_keys,
    target_ref,
    trigger_text,
)
from sim.combat_encyclopedia import CATEGORIES, TERMS, encyclopedia, entries
from sim.combat_preview_faces import DUP_PUNCT, PLACEHOLDER, direct_events
from sim.combat_trigger_events import events_since

VERSION = 'v0.111.0'
DB = Path('gamedb') / VERSION
OUT = Path('log/局内harness覆盖普查.md')
ROLES = {'ironclad': 'Ironclad', 'silent': 'Silent', 'defect': 'Defect', 'regent': 'Regent', 'necrobinder': 'Necrobinder'}
ENCOUNTER = 'SLIMES_WEAK'
rs: Any = import_module('sts2_rs')
ENGINE_CARDS = set(rs.list_registry_names('card'))


def engine_card(card: str) -> str:
    if card == 'SLOTH' and 'SLOTH_STATUS' in ENGINE_CARDS:
        return 'SLOTH_STATUS'
    return card + '_CARD' if card not in ENGINE_CARDS and card + '_CARD' in ENGINE_CARDS else card


@dataclass
class Check:
    label: str
    status: str = '通过'
    notes: list[str] = field(default_factory=list)

    def fail(self, note: str) -> None:
        self.status = '失败'
        if note not in self.notes:
            self.notes.append(note)

    def unavailable(self, note: str) -> None:
        self.status = '未能构造'
        self.notes.append(note)


@dataclass
class Coverage:
    choices: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    passives: dict[tuple[str, str], tuple[bool, bool, str]] = field(default_factory=dict)
    intents: Counter[str] = field(default_factory=Counter)
    numeric: Counter[str] = field(default_factory=Counter)
    event_gaps: Counter[str] = field(default_factory=Counter)
    missing_moves: set[tuple[str, str]] = field(default_factory=set)

    def trigger(self, kind: str, name: str, source: bool, effect: bool, proof: str) -> None:
        key = kind, name
        old = self.passives.get(key)
        if old is None or (source, effect) > old[:2]:
            self.passives[key] = source, effect, proof


def read_db(kind: str) -> list[dict[str, Any]]:
    return json.loads((DB / f'{kind}.json').read_text(encoding='utf-8'))


def display_name(row: dict[str, Any]) -> str:
    n = row['name']
    return n['zhs'] if isinstance(n, dict) else n


def fixture(role: str, *, card: str | None = None, potion: str | None = None,
            relic: str | None = None, encounter: str = ENCOUNTER, monsters: list[str] | None = None,
            moves: list[str | None] | None = None, trace_start: bool = False) -> Any:
    deck = ([card] if card else []) + ['STRIKE_IRONCLAD', 'DEFEND_IRONCLAD'] * 7
    if role == 'Necrobinder':
        deck.insert(1, 'BODYGUARD')
    relics = ([relic] if relic else []) + (['CRACKED_CORE'] if role == 'Defect' and relic != 'CRACKED_CORE' else [])
    return rs.build_scenario_state(29, role, deck, 80, 100, relics, encounter, ascension=10,
                                   monsters=monsters, move_states=moves, potions=[potion] if potion else [], game_version=VERSION,
                                   **({'record_combat_triggers': True} if trace_start else {}))


ALLY_CARDS = {'BELIEVE_IN_YOU', 'BLAZE', 'CONCOCT', 'CONSTELLATION', 'COORDINATE', 'DEMONIC_SHIELD',
              'FADE', 'IGNITION', 'IMITATION_LEARNING', 'INTERCEPT', 'LARGESSE', 'LIFT', 'MIMIC', 'SOULBOUND', 'TUTOR'}


def prepared(card: str, role: str, upgraded: bool, *, focus: bool = False) -> Any:
    card = engine_card(card)
    fake_upgrade = card == 'WITHER' and upgraded
    token = card + ('+1' if upgraded and not fake_upgrade else '')
    cs = fixture(role, card=token)
    d = rs.state_to_dict(cs)
    piles = d['deck']
    def matches(c: dict[str, Any]) -> bool:
        return c['id'] == card and bool(c.get('upgraded')) == (upgraded and not fake_upgrade)

    loc = next((p for p in ('hand', 'draw_pile', 'discard_pile', 'exhaust_pile')
                if any(matches(c) for c in piles[p])), None)
    if loc is None:
        raise ValueError('建局后没有匹配牌及升级状态')
    picked = next(c for c in piles[loc] if matches(c))
    piles[loc].remove(picked)
    if fake_upgrade:
        # 实验体的凋萎强化独立于正常卡牌升级。
        picked['upgraded'], picked['base_damage'] = True, 6
    # 开始时有手牌、抽牌、重复弃牌和消耗牌，且每个堆的实例仍由引擎创建。
    bank = [c for c in piles['draw_pile'] if c['id'] in {'STRIKE_IRONCLAD', 'DEFEND_IRONCLAD'}]
    for c in bank[:4]:
        piles['draw_pile'].remove(c)
    piles['hand'] = [picked, *piles['hand']]
    piles['discard_pile'].extend(bank[:3])
    piles['exhaust_pile'].extend(bank[3:])
    for k in ('pinned_top', 'pinned_bottom'):
        piles.pop(k, None)
    d['player']['energy'] = 5
    if role == 'Regent':
        d['player']['stars'] = 20
    if role == 'Necrobinder':
        d['player']['osty'] = {'hp': 8, 'max_hp': 8, 'block': 0, 'alive': True}
    if focus and role == 'Defect':
        d['player']['powers'].append({'name': 'FOCUS', 'amount': 2})
    if card.removesuffix('_CARD') in ALLY_CARDS:
        d['coop_full'] = True
        d['allies'] = [
            {'class': cls, 'hp': 60, 'max_hp': 80, 'block': 5, 'energy': 3, 'max_energy': 3,
             'powers': [], 'hand': [], 'draw_pile': [
                 {'id': 'DEFEND_IRONCLAD', 'kind': 'card', 'stable_idx': 1000 + seat * 10 + i, 'upgraded': False}
                 for i in range(5)
             ]}
            # 走局入口只枚举可自动选中的唯一队友；多队友是战斗入口的独立动作。
            for seat, cls in enumerate(('defect',))
        ]
        d['player']['block'] = 7
    if card == 'CLASH':
        non_attacks = [c for c in piles['hand'][1:] if c['id'] != 'STRIKE_IRONCLAD']
        piles['hand'] = [c for c in piles['hand'] if c not in non_attacks]
        piles['discard_pile'].extend(non_attacks)
    if card == 'GRAND_FINALE':
        piles['discard_pile'].extend(piles['draw_pile'])
        piles['draw_pile'].clear()
    if card in {'MIDNIGHT', 'BANSHEES_CRY'}:
        # 测试可打出支路：直接提供足以支付费用的能量，不改费用或合法性。
        d['player']['energy'] = 12
    if focus:
        for e in d['encounter']:
            e.update(hp=500, max_hp=500)
    return rs.state_from_dict(d)


class Case:
    def __init__(self, cs: Any, role: str, coverage: Coverage, encounter: str = ENCOUNTER, *, trace: bool = True) -> None:
        self.view = Preview({'rm': {'game_version': VERSION, 'ascension': 10}, 'act': 1, 'floor': 1,
                             'room_type': 'monster'})
        self.rm = rs.RunManager(seed=29, character=role, ascension_level=10, game_version=VERSION, player_choices=True)
        self.rm.debug_enter_combat(cs, 'monster')
        self.rm.set_record_combat_log(True)
        if trace and hasattr(self.rm, 'set_record_combat_triggers'):
            self.rm.set_record_combat_triggers(True)
        self.coverage, self.encounter = coverage, encounter
        self.pending: dict[int, str] = {}
        self.steps: list[Step] = []

    def opening(self) -> Board:
        board = self.board()
        events, _, _ = events_since(self.rm, 0, 0)
        show_combat_start(self.view.public, board, events)
        step = Step(board, board, ('start',), events, set(), 1, '第1回合', '第1回合')
        self.passive_events(Result('执行完', list(board.page.combat_start), [], ''), step)
        return board

    def board(self, rm: Any = None) -> Board:
        rm = self.rm if rm is None else rm
        cs = rm.combat_state()
        return self.view.board(cs, [self.bridge(a) for a in rm.available_actions()] if rm.phase() == 'combat' else [])

    @staticmethod
    def bridge(action: dict[str, Any]) -> dict[str, Any]:
        from scripts.combat_decision_trace import run_action

        if action['action'] == 'discard_potion':
            return action
        mapped = run_action(action)
        if 'ally_index' in action:
            mapped['ally_index'] = action['ally_index']
        return mapped

    @staticmethod
    def action(key: tuple[Any, ...]) -> dict[str, Any]:
        match key[0]:
            case 'play':
                return {'action': 'play_card', 'hand_idx': key[1], 'target_index': key[2],
                        **({'ally_index': key[3]} if len(key) == 4 else {})}
            case 'potion':
                return {'action': 'drink_potion', 'potion_slot': key[1], 'target_index': key[2]}
            case 'choose':
                return {'action': 'combat_resolve_choice', 'option': key[1][0] if key[1] else None}
            case _:
                return {'action': 'end_turn'}

    def invoke(self, before: Board, tool: str, item: Any, rm: Any = None) -> tuple[Result, Step]:
        rm = self.rm if rm is None else rm
        found: list[Step] = []

        def advance(key: tuple[Any, ...]) -> Step:
            start = len(rm.combat_log())
            triggers = len(rm.combat_triggers()) if hasattr(rm, 'combat_triggers') else 0
            feedback = rm.take_action(self.action(key))
            if feedback not in {'advanced', 'run_over'}:
                raise ValueError(f'合法动作执行异常：{feedback}')
            after = self.board(rm)
            events, _, _ = events_since(rm, start, triggers)
            end = key[0] == 'end_turn'
            terminal = rm.phase() != 'combat' or rm.is_over()
            new_turn = not terminal and not after.suspended and (end or before.suspended or before.view['turn'] != after.view['turn'])
            observe_events(self.view.public, before, after, events, self.pending, new_turn=new_turn)
            s = Step(before, after, key, events, breakpoints(before, after, events, key, end=end, terminal=terminal),
                     before.view['turn'], f"第{before.view['turn']}回合", f"第{after.view['turn']}回合", new_turn=new_turn)
            found.append(s)
            return s

        result = batch_result(self.view.public, before, tool, [item], advance)
        if result.reason.startswith('第') or not found:
            raise ValueError(result.reason)
        if rm is self.rm:
            self.steps.append(found[0])
        return result, found[0]

    def choices(self, result: Result, name: str) -> None:
        # 每个当屏选项从同一现场分支验证，不让选择顺序污染下一分支。
        tested = 0
        while self.rm.combat_state().pending_choice():
            if tested >= 12:
                raise ValueError('选择连续12次未结束')
            b = self.board()
            opts = [i for i, line in enumerate(b.page.options[1:], 1) if not line.endswith('〔已选〕')]
            if ('choose', ()) in b.legal:
                choices = [[], *([i] for i in opts)]
            else:
                choices = [[i] for i in opts]
            if not choices or '选择:' not in result.text():
                raise ValueError('引擎挂起选择但无可执行的公开选项')
            for opt in choices:
                cloned = self.rm.clone()
                self.invoke(b, '选择', {'选项': opt}, cloned)
            opt = choices[-1]
            follow, _ = self.invoke(b, '选择', {'选项': opt})
            kind = b.choice_kind
            if kind:
                self.coverage.choices.setdefault(kind, (name, result.text(), follow.text()))
                if len(opts) > 1 and '每次选1张' in b.page.options[0]:
                    self.coverage.choices.setdefault('多选', (name, result.text(), follow.text()))
                if [] in choices:
                    self.coverage.choices.setdefault('可跳过／确认', (name, result.text(), follow.text()))
            result = follow
            tested += 1

    def passive_events(self, result: Result, step: Step) -> None:
        text = '\n'.join([*result.summaries, *result.enemy_moves, *result.turn_start])
        names = self.view.public
        by_scope: dict[int, list[dict[str, Any]]] = {}
        for event in step.events:
            if event['kind'] != 'trigger' and 'trigger_id' in event:
                by_scope.setdefault(event['trigger_id'], []).append(event)
        for e in step.events:
            if e['kind'] == 'trigger' and (line := trigger_text(names, step, e, by_scope.get(e['trigger_id'], []))):
                source = e['source']
                group = '遗物' if source['kind'] == 'relic' else '能力'
                title = names.name('relics' if group == '遗物' else 'powers', source['id'])
                if line in text:
                    self.coverage.trigger(group, title, True, True, line)
            if e['kind'] == 'monster_move' and not names.move_title(e['monster']['id'], e['move_id']):
                self.coverage.missing_moves.add((names.name('monsters', e['monster']['id']), e['move_id']))
            if (e['kind'] in {'damage', 'block', 'power', 'card_generated', 'orb_evoked', 'orb_channeled'}
                    and not (e.get('source') or e.get('trigger_source'))):
                self.coverage.event_gaps[e['kind']] += 1
            if e['kind'] == 'power_flash':
                title = names.name('powers', e['power'])
                if not title.isascii():
                    line = next((s for s in text.splitlines() if f'触发了{title}' in s), '')
                    self.coverage.trigger('能力', title, bool(line), False,
                                          '亮起事件未关联结算字段，或仅改变伤害／费用修正、标记等。')
        for i, (old, new) in enumerate(zip(step.before.raw['player']['relics'], step.after.raw['player']['relics'], strict=False)):
            name = step.before.view['player']['relics'][i]['name']
            if old != new:
                self.coverage.trigger('遗物', name, name in text, False, '遗物计数变化；回包未把具体效果归给该遗物。')


def direct_numbers(case: Case, check: Check, before: Board, step: Step, card: str, n: int) -> None:
    view = before.view['hand'][n]
    declared = {v['target']: v['damage'] for v in view.get('per_target_damage', ())}
    matches = list(direct_events(step.events, card))
    direct_target = step.key[2] if len(step.key) > 2 else None
    slots = {e['uid']: i for i, e in enumerate(before.raw['encounter'])}
    first_hits: dict[int, int] = {}
    for e in matches:
        if e['kind'] == 'damage' and e['receiver']['uid'] in slots:
            first_hits.setdefault(slots[e['receiver']['uid']], e['unblocked'] + e['blocked'])
    for target, value in first_hits.items():
        if direct_target is not None and target != direct_target:
            continue
        if target not in declared:
            case.coverage.numeric['伤害未展示'] += 1
            check.fail('事件有每目标伤害，手牌无对应实值')
        elif declared[target] != value:
            case.coverage.numeric['伤害不一致'] += 1
            check.fail(f'敌{before.slots[target]}首击伤害：牌面{declared[target]}，事件{value}')
        else:
            case.coverage.numeric['伤害一致'] += 1
    blocks = [e['amount'] for e in matches if e['kind'] == 'block' and e['receiver']['kind'] == 'player']
    if blocks:
        published = view.get('block')
        if published != blocks[0]:
            case.coverage.numeric['格挡未展示或不一致'] += 1
            check.fail(f'首段格挡：牌面{published if published is not None else "未展示实值"}，事件{blocks[0]}')
        else:
            case.coverage.numeric['格挡一致'] += 1


def inspect_result(result: Result, step: Step, check: Check) -> None:
    text = result.text()
    if '未支持' in text or '效果未知' in text:
        check.fail('公开效果说明缺失')
    for kind, terms in {'card_drawn': ('抽到', '新回合开始'), 'card_generated': ('加入',),
                        'block': ('格挡',), 'damage': ('掉',), 'power': ('层',), 'power_flash': ('触发',)}.items():
        if any(e['kind'] == kind for e in step.events) and not any(word in text.split('停在:', 1)[0] for word in terms):
            if kind == 'card_drawn' and any(e.get('from_hand_draw') for e in step.events):
                continue
            check.fail(f'结果漏记{ {"card_drawn": "抽牌", "card_generated": "生成牌", "block": "格挡", "damage": "伤害", "power": "能力", "power_flash": "触发"}[kind]}')
    if not result.summaries or any(not line.strip() for line in result.summaries):
        check.fail('缺少结果行')
    if '玩家:' not in result.state or '手牌:' not in result.state:
        check.fail('缺少完整状态')


def audit_card(row: dict[str, Any], upgraded: bool, coverage: Coverage) -> Check:
    name = display_name(row) + ('+' if upgraded else '')
    check = Check(name)
    card, role = engine_card(row['id']), ROLES.get(row['character'], 'Ironclad')
    try:
        cs = prepared(card, role, upgraded, focus=True)
        case = Case(cs, role, coverage)
        before = case.board()
        index = next(i for i, c in enumerate(before.raw['deck']['hand']) if c['id'] == card)
        keys = sorted(target_keys(before, 'play', index), key=str)
        line = before.page.hand[index]
        if PLACEHOLDER.search(line) or DUP_PUNCT.search(line) or '效果未知' in line:
            check.fail(f'牌面文字不完整：{line}')
        if not keys:
            inherently_unplayable = 'Unplayable' in (row.get('keywords') or ()) or row.get('cost') == -1 and not row.get('x_cost')
            if inherently_unplayable and '（不可打出' in line and check.status == '通过':
                check.status = '不可打出，页面已核对'
            elif check.status == '通过':
                check.unavailable('已建局；引擎未提供合法打出动作')
            return check
    except (ValueError, StopIteration, KeyError, RuntimeError) as exc:
        check.unavailable('建局或公开牌面失败：' + str(exc))
        return check
    try:
        for key in keys:
            target = target_ref(before, key)
            item = [index + 1, target] if target is not None and len(keys) > 1 else index + 1
            branch = case.rm.clone()
            result, step = case.invoke(before, '出牌', item, branch)
            inspect_result(result, step, check)
            direct_numbers(case, check, before, step, card, index)
            case.passive_events(result, step)
            if step.after.choice_kind:
                original = case.rm
                case.rm = branch
                case.choices(result, name)
                case.rm = original
    except (ValueError, StopIteration, KeyError, RuntimeError, IndexError, AssertionError) as exc:
        check.fail('执行或渲染异常：' + str(exc))
    return check


def audit_potion(row: dict[str, Any], coverage: Coverage) -> Check:
    check = Check(display_name(row))
    try:
        role = ROLES.get(row['pool'], 'Ironclad')
        cs = fixture(role, potion=row['id'])
        if row['id'] == 'FAIRY_IN_A_BOTTLE':
            raw = rs.state_to_dict(cs)
            raw['player']['hp'] = 1
            case = Case(rs.state_from_dict(raw), role, coverage)
            before = case.board()
            result, step = case.invoke(before, '结束回合', {})
            assert not target_keys(before, 'potion', 0) and not step.after.view['player']['potions']
            assert step.after.view['player']['hp'] == 30
            assert '→ 触发 瓶中精灵：免于死亡，结算后生命30' in result.text()
            return check
        case = Case(cs, role, coverage)
        before = case.board()
        keys = sorted(target_keys(before, 'potion', 0), key=str)
        if not keys:
            check.unavailable('无合法战斗内使用动作')
            return check
    except (ValueError, RuntimeError, KeyError) as exc:
        check.unavailable('初始化失败：' + str(exc))
        return check
    try:
        for key in keys:
            args: dict[str, Any] = {'药水': 1}
            if len(keys) > 1:
                args['目标'] = target_ref(before, key)
            branch = case.rm.clone()
            result, step = case.invoke(before, '药水', args, branch)
            inspect_result(result, step, check)
            if step.after.choice_kind:
                original = case.rm
                case.rm = branch
                case.choices(result, check.label)
                case.rm = original
    except (ValueError, RuntimeError, KeyError, IndexError, AssertionError) as exc:
        check.fail('执行或渲染异常：' + str(exc))
    return check


def rounds(case: Case, title: str, count: int = 3) -> None:
    for _ in range(count):
        if case.rm.phase() != 'combat' or case.rm.is_over():
            break
        before = case.board()
        if before.choice_kind:
            raise ValueError('回合推进前仍有挂起选择')
        for e in before.view['enemies']:
            for intent in e['intents']:
                case.coverage.intents[intent['description'].split()[0]] += 1
        result, step = case.invoke(before, '结束回合', {})
        case.passive_events(result, step)
        if step.after.choice_kind:
            case.choices(result, title)
        if step.new_turn:
            observed = {e['uid']: step.after.slots[i] for i, e in enumerate(step.after.raw['encounter'])}
            for event in step.events:
                if event['kind'] != 'monster_move' or event['monster']['uid'] not in observed:
                    continue
                slot = observed[event['monster']['uid']]
                if slot in step.after.page.enemies and not step.after.page.last_moves.get(slot):
                    raise ValueError(f'敌{slot}上一回合行动遗漏')
        if any('{' in line for line in before.page.enemies.values()):
            raise ValueError('敌人行有未代入的名称')


def audit_enemy(kind: str, coverage: Coverage, *, encounter: str | None = None) -> Check:
    public = Preview({'rm': {'game_version': VERSION, 'ascension': 10}, 'act': 1, 'floor': 1, 'room_type': 'monster'}).public
    title = public.name('encounters' if encounter else 'monsters', kind)
    check = Check(title)
    if title.isascii():
        check.fail('未取得官方中文名')
    try:
        cs = fixture('Ironclad', encounter=encounter or ENCOUNTER, monsters=None if encounter else [kind])
        case = Case(cs, 'Ironclad', coverage)
    except (ValueError, RuntimeError, KeyError) as exc:
        check.unavailable('不能构造：' + str(exc))
        return check
    try:
        rounds(case, check.label)
        if not encounter:
            for move in rs.monster_moves(kind, 10):
                test = Case(fixture('Ironclad', monsters=[kind], moves=[move['id']]), 'Ironclad', coverage)
                rounds(test, check.label, count=1)
    except (ValueError, RuntimeError, KeyError, IndexError, AssertionError) as exc:
        check.fail('推进或显示：' + str(exc))
    return check


def passive_signature(step: Step) -> tuple[Any, ...]:
    p = step.after.view['player']
    return (p['hp'], p['block'], p['energy'], len(step.after.page.hand),
            tuple((e['hp'], e['block']) for e in step.after.view['enemies']),
            tuple((e['kind'], e.get('card'), e.get('power'), e.get('amount'), e.get('unblocked')) for e in step.events
                  if e['kind'] in {'damage', 'block', 'power', 'card_generated', 'card_drawn', 'orb_channeled'}))


def passive_probe(coverage: Coverage, title: str, kind: str, cs: Any, role: str, without: Any) -> None:
    """相同现场只移除被动，配对执行后观察公开效果。"""
    active, baseline = Case(cs, role, coverage), Case(without, role, coverage)
    for move in ('打击', '防御', '结束回合') * 2:
        boards = active.board(), baseline.board()
        calls = []
        for case, board in zip((active, baseline), boards, strict=True):
            if board.choice_kind or case.rm.is_over() or case.rm.phase() != 'combat':
                return
            if move == '结束回合':
                calls.append(('结束回合', {}))
                continue
            ids = [i for i, c in enumerate(board.view['hand']) if c['name'] == move]
            if not ids or not (legal := sorted(target_keys(board, 'play', ids[0]), key=str)):
                return
            n = ids[0] + 1
            calls.append(('出牌', [n, target_ref(board, legal[0])] if len(legal) > 1 else n))
        if calls[0] != calls[1]:
            return
        first, a = active.invoke(boards[0], *calls[0])
        _, b = baseline.invoke(boards[1], *calls[1])
        active.passive_events(first, a)
        if passive_signature(a) != passive_signature(b):
            text = '\n'.join([*first.summaries, *first.enemy_moves, *first.turn_start])
            marker = f'→ 触发 {title}：'
            proof = next((piece for line in text.splitlines() for piece in line.split('；') if marker in piece), '')
            complete = bool(proof)
            source = complete or f'触发了{title}' in text
            coverage.trigger(kind, title, source, complete, proof or f'{move}配对有差异；结算路径未关联此来源。')
            return


def audit_power(row: dict[str, Any], coverage: Coverage) -> None:
    role = ROLES.get(row['character'], 'Ironclad')
    fact = Case(prepared(row['id'], role, False, focus=True), role, coverage)
    before = fact.board()
    initial = {p['name'] for p in before.raw['player']['powers']}
    result, step = fact.invoke(before, '出牌', 1)
    if step.after.choice_kind:
        fact.choices(result, display_name(row))
    after = fact.rm.combat_state()
    state = rs.state_to_dict(after)
    gained = [p for p in state['player']['powers'] if p['name'] not in initial]
    if len(gained) == 1:
        state['player']['powers'].remove(gained[0])
        passive_probe(coverage, display_name(row), '能力牌', after, role, rs.state_from_dict(state))


def real_hologram(coverage: Coverage) -> str:
    path = release_path('COMBAT_HARNESS_AUDIT_DATA_COMBAT_PRIOR_ENTRIES_A_DEFECT_SEED_32_JSONL', 'data/combat_prior/entries/A/Defect/seed-32.jsonl')
    moves = ['HOLOGRAM']
    title = '固定夹具实跑'
    if path.is_file():
        row = next(r for line in path.open(encoding='utf-8') if (r := json.loads(line))['key'] == 'A_Defect_32_20')
        case = Case(rs.state_from_dict(row['state']), 'Defect', coverage)
        case.view.row.update(row)
        moves = ['FTL', 'COLD_SNAP', 'HOLOGRAM']
        title = f'真实进阶10入场 `A_Defect_32_20`（`{path}:21`）；先打两张牌进入弃牌堆，再打出全息影像。'
    else:
        case = Case(prepared('HOLOGRAM', 'Defect', False), 'Defect', coverage)
    parts = ['## 全息影像：弃牌堆选牌实跑', title, '```text\n' + case.board().page.text('第1回合', opening=True) + '\n```']
    step: Step | None = None
    for name in moves:
        before = case.board()
        i = next(i for i, c in enumerate(before.raw['deck']['hand']) if c['id'] == name)
        keys = sorted(target_keys(before, 'play', i), key=str)
        item = [i + 1, target_ref(before, keys[0])] if len(keys) > 1 else i + 1
        result, step = case.invoke(before, '出牌', item)
        parts.append(f'`出牌`：`{json.dumps({"序列": [item]}, ensure_ascii=False, separators=(",", ":"))}`\n\n```text\n{result.text()}\n```')
    if step is None or step.after.choice_kind != 'add_from_discard_to_hand':
        raise RuntimeError('全息影像未触发引擎待选择')
    chosen, after = case.invoke(step.after, '选择', {'选项': [1]})
    assert chosen.reason == '执行完' and len(after.after.page.hand) == len(step.after.page.hand) + 1
    parts.append(f'`选择`：`{{"选项":[1]}}`\n\n```text\n{chosen.text()}\n```')
    return '\n\n'.join(parts)


def injected_choice_audit(coverage: Coverage, kind: str) -> None:
    """两个类型没有战斗生产调用；用原生注入验证定位、编号与选择动作。"""
    cs = prepared('BASH', 'Ironclad', False)
    pile, key = ('hand', 'hand') if kind == 'card_select' else ('exhaust', 'exhaust_pile')
    rows = rs.state_to_dict(cs)['deck'][key]
    options = [{'id': row['id'], 'upgraded': bool(row.get('upgraded')), 'pile': pile, 'index': i}
               for i, row in enumerate(rows[:2])]
    cs.open_injected_choice(kind, options, 1, 1)
    case = Case(cs, 'Ironclad', coverage)
    before = case.board()
    assert before.choice_kind == kind and before.legal
    result = Result('需要选择', [], [], before.page.text('第1回合'))
    case.choices(result, '原生菜单夹具')
    assert kind in coverage.choices and case.rm.combat_state().pending_choice() is None


def extra_choice_audit() -> str:
    """只跑专用夹具，验证普通逐牌／逐药水夹具不会打开的菜单。"""
    coverage = Coverage()
    for kind in ('card_select', 'exhaust_pile'):
        injected_choice_audit(coverage, kind)
    cases = (
        ('add_from_discard_free', 'LIQUID_MEMORIES', 'potions'),
        ('apply_sly_in_hand', 'HAND_TRICK', 'cards'),
        ('foregone_conclusion_from_draw', 'FOREGONE_CONCLUSION', 'powers'),
        ('entropy_transform', 'ENTROPY', 'powers'),
        ('add_generated_retained_to_hand', 'CHOICES_PARADOX', 'relics'),
    )
    for kind, ident, source in cases:
        if source == 'relics':
            case = Case(fixture('Silent', relic=ident), 'Silent', coverage)
            board = case.board()
            result = Result('需要选择', [], [], board.page.text('第1回合'))
        else:
            raw = rs.state_to_dict(prepared(ident if source == 'cards' else 'BASH', 'Silent', False))
            if source == 'cards':
                # 戏法至少需要两张可赋予奇巧的技能牌。
                deck = raw['deck']
                skill = next(c for c in deck['draw_pile'] if c['id'] == 'DEFEND_IRONCLAD')
                deck['draw_pile'].remove(skill)
                deck['hand'].append(skill)
                tool, item = '出牌', 1
            elif source == 'potions':
                raw['player']['potions'] = [ident]
                tool, item = '药水', {'药水': 1}
            else:
                raw['player']['powers'].append({'name': ident, 'amount': 1})
                tool, item = '结束回合', {}
            case = Case(rs.state_from_dict(raw), 'Silent', coverage)
            result, step = case.invoke(case.board(), tool, item)
            board = step.after
        assert board.choice_kind == kind, (ident, board.choice_kind)
        case.choices(result, case.view.public.name(source, ident))
        assert kind in coverage.choices
    lines = ['## 选择专用夹具',
             '以下逐个验证当屏所有可用选项；前两种使用原生注入，其余由牌、药水、能力或遗物打开。']
    for kind in ('card_select', 'exhaust_pile', *(item[0] for item in cases)):
        title, before, after = coverage.choices[kind]
        prompt = before.split('选择:', 1)[-1].splitlines()[0].strip()
        outcome = after.splitlines()[1]
        lines.append(f'- `{kind}` · {title}：{prompt}；{outcome.removeprefix("1. ")}。')
    return '\n\n'.join(lines)


def summarize(name: str, rows: list[Check]) -> str:
    c = Counter(r.status for r in rows)
    pass_count = c['通过'] + c['不可打出，页面已核对']
    ratio = pass_count / len(rows) if rows else 0
    return (f'| {name} | {len(rows)} | {c["通过"]} | {c["不可打出，页面已核对"]} | '
            f'{c["失败"]} | {c["未能构造"]} | {ratio:.1%}（{pass_count}/{len(rows)}） |')


def listed(name: str, rows: list[Check]) -> str:
    parts = [f'## {name}明细']
    for status in ('通过', '不可打出，页面已核对', '失败', '未能构造'):
        found = [r for r in rows if r.status == status]
        if not found and status == '不可打出，页面已核对':
            continue
        parts.append(f'### {status}（{len(found)}）')
        if status in {'通过', '不可打出，页面已核对'}:
            parts.append('、'.join(r.label for r in found) or '无')
        else:
            parts.append('\n'.join(f'- {r.label}：{"；".join(r.notes)}' for r in found) or '无')
    return '\n\n'.join(parts)


def orb_order_audit() -> str:
    def run(card: str, *, end: bool = False) -> tuple[list[str], str, str]:
        state = rs.state_to_dict(prepared(card, 'Defect', False))
        state['player']['orb_slots'] = 4 if end else 2
        state['player']['orbs'] = [
            {'index': 0, 'type': 'Lightning', 'passive': 3, 'evoke': 8},
            {'index': 1, 'type': 'Frost', 'passive': 2, 'evoke': 5},
        ]
        case = Case(rs.state_from_dict(state), 'Defect', Coverage())
        before = case.board()
        row = before.page.fields['充能球']
        assert row.startswith(f" 2/{state['player']['orb_slots']}（先生成的先激发）: 1.闪电")
        assert ', 2.冰霜' in row and '空' not in row
        result, step = case.invoke(before, '出牌', 1)
        if end:
            result, step = case.invoke(step.after, '结束回合', {})
        return [e['orb'] for e in step.events if e['kind'] == 'orb_evoked'], step.after.page.fields['充能球'], result.text()

    overflow, shifted, text = run('ZAP')
    dual, remaining, _ = run('DUALCAST')
    last, _, _ = run('CONSUMING_SHADOW', end=True)
    assert overflow == ['LIGHTNING'] and shifted.startswith(' 2/2（先生成的先激发）: 1.冰霜')
    assert dual == ['LIGHTNING', 'LIGHTNING'] and remaining.startswith(' 1/2（先生成的先激发）: 1.冰霜')
    assert last == ['DARK'] and '激发闪电充能球' in text
    return ('## 充能球顺序回归\n\n'
            '3/3 通过：满槽电击挤出原1号闪电，冰霜成为1号；双重释放激发同一个1号两次后移除；'
            '吞噬暗影在回合结束激发最新生成的球。空槽不编号。\n\n'
            '- `third_party/spire-mentor/sts2-rs/crates/sts2-core/src/orbs.rs:435`：满槽先激发队首，然后把新球追加到队尾。\n'
            '- `third_party/spire-mentor/sts2-rs/crates/sts2-core/src/orbs.rs:523`：普通激发取队首；`:543` 的末端激发取最新生成球。\n'
            '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Commands/OrbCmd.cs:94`：游戏本体的下一球和末球操作分别取队首和队尾。\n'
            '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Cards/Dualcast.cs:26`：牌面所称最右侧对应本页1号；'
            '`third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Powers/ConsumingShadowPower.cs:24`：最左侧对应本页最后一个。')


def star_cost_audit() -> str:
    checked = []
    for row in read_db('cards'):
        card = row['id']
        if row['character'] != 'regent' or not (row.get('star_cost') or card == 'STARDUST'):
            continue
        for upgraded in (False, True):
            raw = rs.state_to_dict(prepared(card, 'Regent', upgraded, focus=True))

            def play(state: dict[str, Any]) -> tuple[Board, int]:
                case = Case(rs.state_from_dict(state), 'Regent', Coverage())
                before = case.board()
                keys = sorted(k[2] for k in before.legal if k[:2] == ('play', 0))
                item = 1 if keys == [None] else [1, before.slots[keys[0]]]
                _, step = case.invoke(before, '出牌', item)
                return before, step.after.raw['player'].get('stars', 0)

            before, balance = play(raw)
            match = re.search(r'·(\d+)辉星(?=[·）])', before.page.hand[0])
            # 胜券在王会返还辉星；同一局面再执行免辉星版本，用余额差隔离实际费用。
            baseline = raw['player']['stars']
            if card == 'ROYAL_GAMBLE':
                raw['deck']['hand'][0].setdefault('combat_vars', {})['star_cost_free_this_turn'] = 1
                _, baseline = play(raw)
            assert match and int(match[1]) == baseline - balance, (card, upgraded, before.page.hand[0], baseline, balance)
            checked.append(card)
    return (f'## 辉星费用回归\n\n{len(checked)}/{len(checked)} 通过：'
            f'{len(set(checked))} 张储君牌逐张测试基础和升级，覆盖星尘的 X 费、联机群星荟萃、胜券在王的支付和返还。')


def encyclopedia_audit() -> str:
    start = perf_counter_ns()
    entries()  # 冷启动单列；精确查询使用进程内静态表。
    load_ms = (perf_counter_ns() - start) / 1e6
    expected = Counter((r['name']['zhs'], tag) for file, tag in CATEGORIES.items() for r in read_db(file))
    misc = json.loads((DB / 'misc.json').read_text(encoding='utf-8'))
    expected.update((r['zhs']['name'], tag) for k, tag in TERMS.items() for r in misc.get(k, ()) if r.get('zhs'))
    timings = []
    seen = Counter()
    for name in sorted({name for name, _ in expected}):
        start = perf_counter_ns()
        text = encyclopedia(name)
        timings.append((perf_counter_ns() - start) / 1000)
        for line in text.splitlines():
            fields = line.split('|', 2)
            if len(fields) == 3 and fields[0] == name:
                seen[name, fields[1]] += 1
    passed = expected & seen
    missing = expected - passed
    by_kind = Counter({kind: sum(n for (_, tag), n in expected.items() if tag == kind)
                       for kind in (*CATEGORIES.values(), *TERMS.values())})
    p95 = quantiles(timings, n=100, method='inclusive')[94]
    lines = ['## 百科：全库精确名称检索', '',
             f'按 {len(timings)} 个不同官方中文名逐个查询；同名实体按类别、出现条数一并核对。', '',
             '| 类别 | 精确返回／数据库条目 |', '| --- | ---: |']
    lines.extend(f'| {kind} | {total - sum(n for (_, tag), n in missing.items() if tag == kind)}/{total} |'
                 for kind, total in by_kind.items())
    lines.extend([f'| 合计 | {passed.total()}/{expected.total()} |', '',
                  (f'载入静态表 {load_ms:.2f} ms；{len(timings)} 次查询耗时（最小／中位／P95／最大） '
                   f'{min(timings):.1f}／{median(timings):.1f}／{p95:.1f}／{max(timings):.1f} µs，'
                   f'合计 {sum(timings) / 1000:.2f} ms。只计本地查表与结果排版。')])
    if missing:
        lines.extend(['', '未精确返回（含同名条数不足）：' + '、'.join(f'{name}（{kind}，{n}条）'
                                                                   for (name, kind), n in sorted(missing.items()))])
    print(f'百科精确返回 {passed.total()}/{expected.total()} 条，查询中位 {median(timings):.1f} µs', flush=True)
    return '\n'.join(lines)


ENGINE_TEST_MONSTERS = {'MultiAttackMoveMonster', 'SingleAttackMoveMonster', 'OneHpMonster', 'TenHpMonster'}


# 只列不产生独立结算的修正；消耗、重置、额外生成或抽牌的仍按事件检查。
MODIFIERS = {
    ('能力', '勒紧'): ('FASTEN', 'DEFEND_IRONCLAD', 'block', 'hooks.rs:4901'),
    ('能力牌', '勒紧'): ('FASTEN', 'DEFEND_IRONCLAD', 'block', 'hooks.rs:4901'),
    ('能力牌', '灵动步法'): ('DEXTERITY', 'DEFEND_IRONCLAD', 'block', 'hooks.rs:4882'),
    ('能力牌', '燃烧'): ('STRENGTH', 'STRIKE_IRONCLAD', 'damage', 'hooks.rs:3711'),
    ('能力牌', '坚定不移'): ('UNMOVABLE', 'DEFEND_IRONCLAD', 'block', 'hooks.rs:4987'),
    ('能力牌', '致死性'): ('LETHALITY', 'STRIKE_IRONCLAD', 'damage', 'hooks.rs:4223'),
    ('能力牌', '肉盾'): ('TANK', 'BASH', 'intent', 'hooks.rs:4349'),
    ('遗物', '打击木偶'): ('STRIKE_DUMMY', 'STRIKE_IRONCLAD', 'damage', 'relic_effects/strike_dummy.rs:18'),
    ('遗物', '打击木偶？？？'): ('FAKE_STRIKE_DUMMY', 'STRIKE_IRONCLAD', 'damage', 'sts2-content/src/relics/event_reward.rs:1280'),
    ('遗物', '钨合金棍'): ('TUNGSTEN_ROD', 'BASH', 'hp_loss', 'relic_effects/tungsten_rod.rs:16'),
}


def modifier_probe(key: tuple[str, str], spec: tuple[str, str, str, str]) -> tuple[bool, str]:
    ident, card, kind, reference = spec
    pairs = []
    totals = []
    settlements = []
    for active in (False, True):
        raw = rs.state_to_dict(prepared(card, 'Ironclad', False, focus=True))
        if active and key[0] == '遗物':
            raw['player']['relics'] = [{'id': ident}]
        elif active:
            amount = {'STRENGTH': 2, 'DEXTERITY': 2, 'FASTEN': 2, 'LETHALITY': 50}.get(ident, 1)
            raw['player']['powers'].append({'name': ident, 'amount': amount})
        case = Case(rs.state_from_dict(raw), 'Ironclad', Coverage())
        board = case.board()
        if kind in {'intent', 'hp_loss'}:
            slot, line = next((slot, line) for slot, line in board.page.enemies.items() if '|意图: 攻击 ' in line)
            match = re.search(r'意图: 攻击 (\d+)', line)
            assert match is not None, line
            shown = int(match[1])
            result, step = case.invoke(board, '结束回合', {})
            totals.append(board.view['total_intent_damage'])
            settlements.append('\n'.join(result.enemy_moves))
            uid = next(e['uid'] for i, e in enumerate(board.raw['encounter']) if board.slots[i] == slot)
            actual = next(e['hp_before'] - e['hp_after'] for e in step.events if e['kind'] == 'damage'
                          and (e.get('dealer') or {}).get('uid') == uid and e['receiver']['kind'] == 'player')
        else:
            pattern = '造成' if kind == 'damage' else '获得'
            match = re.search(rf'{pattern}(\d+)点', board.page.hand[0])
            assert match is not None, board.page.hand[0]
            shown = int(match[1])
            _, step = case.invoke(board, '出牌', [1, 1] if kind == 'damage' else 1)
            effect = next(e for e in direct_events(step.events, card) if e['kind'] == kind)
            actual = effect['unblocked'] + effect['blocked'] if kind == 'damage' else effect['amount']
        pairs.append((shown, actual))
    if kind == 'hp_loss':
        (attack, before), (attack_with, after) = pairs
        marker = f'→ 触发 {key[1]}：少掉{before - after}血'
        ok = (attack == attack_with and totals[0] == totals[1] and before - after == 1
              and f'你掉{after}血' in settlements[1] and marker in settlements[1]
              and key[1] not in settlements[0])
        return ok, (f'修正型：效果体现在实际掉血结算。无／有对照：意图 {attack}→{attack_with}，'
                    f'敌方攻击合计 {totals[0]}→{totals[1]}，实掉血 {before}→{after}。'
                    f'{settlements[1].replace(chr(10), "；")}')
    ok = all(a == b for a, b in pairs) and pairs[0][0] != pairs[1][0]
    proof = f'`{reference}`；无／有来源：页面 {pairs[0][0]}→{pairs[1][0]}，结算 {pairs[0][1]}→{pairs[1][1]}。'
    return ok, proof


def opening_trigger_examples(coverage: Coverage) -> str:
    lines = ['### 三个角色的战斗开始与历石回合返回']
    if 'record_combat_triggers' not in (rs.build_scenario_state.__text_signature__ or ''):
        return '\n\n'.join([*lines, '当前隔离绑定未提供开场记录入口。'])
    for role, relic in (('Ironclad', 'BLOOD_VIAL'), ('Silent', 'BAG_OF_MARBLES'), ('Defect', 'INFUSED_CORE')):
        case = Case(fixture(role, relic=relic, trace_start=True), role, coverage)
        board = case.opening()
        lines.append(f'```text\n{board.page.text("第1回合", opening=True)}\n```')
    raw = rs.state_to_dict(prepared('BASH', 'Ironclad', False, focus=True))
    raw['round'] = raw['turn'] = 6
    raw['player']['relics'] = [{'id': 'STONE_CALENDAR'}, {'id': 'MERCURY_HOURGLASS'}]
    case = Case(rs.state_from_dict(raw), 'Ironclad', coverage)
    before = case.board()
    for _ in range(3):
        result, step = case.invoke(before, '结束回合', {})
        case.passive_events(result, step)
        lines.append(f'```text\n{result.text()}\n```')
        before = step.after
    return '\n\n'.join(lines)


def named_triggers(coverage: Coverage) -> str:
    lines = ['### 点名回归', '只列本次实跑返回的结果和敌方行动。']
    probes = (
        ('历石', 'STONE_CALENDAR', 0, 7, 'end'),
        ('精致折扇', 'ORNAMENTAL_FAN', 2, 1, 'play'),
        ('手里剑', 'SHURIKEN', 2, 1, 'play'),
        ('双截棍', 'NUNCHAKU', 9, 1, 'play'),
        ('钢笔尖', 'PEN_NIB', 9, 1, 'play'),
        ('燃烧之血', 'BURNING_BLOOD', 0, 1, 'kill'),
        ('小血瓶', 'BLOOD_VIAL', 0, 1, 'start'),
        ('荆棘', 'THORNS', 0, 1, 'end'),
        ('仪式', 'RITUAL', 0, 1, 'end'),
    )
    for title, ident, count, turn, mode in probes:
        if mode == 'start':
            cs = rs.build_scenario_state(29, 'Ironclad', ['STRIKE_IRONCLAD', 'DEFEND_IRONCLAD'] * 5,
                                         80, 100, ['GAMBLING_CHIP', ident], ENCOUNTER, ascension=10, game_version=VERSION)
            tool, item = '选择', {'选项': []}
        else:
            raw = rs.state_to_dict(prepared('BASH', 'Ironclad', False, focus=True))
            raw['round'] = raw['turn'] = turn
            if ident == 'THORNS':
                raw['player']['powers'].append({'name': ident, 'amount': 3})
            elif ident == 'RITUAL':
                raw['encounter'][1]['powers'].append({'name': ident, 'amount': 2})
            else:
                raw['player']['relics'] = [{'id': ident, 'counter': count}]
            if mode == 'kill':
                for enemy in raw['encounter'][1:]:
                    enemy.update(hp=0, is_dead=True)
                raw['encounter'][0]['hp'] = 1
            cs = rs.state_from_dict(raw)
            tool, item = ('结束回合', {}) if mode == 'end' else ('出牌', 1 if mode == 'kill' else [1, 1])
        case = Case(cs, 'Ironclad', coverage)
        try:
            result, step = case.invoke(case.board(), tool, item)
            case.passive_events(result, step)
            excerpt = result.text().split('\n停在:', 1)[0]
            lines.append(f'**{title}**\n\n```text\n{excerpt}\n```')
        except (RuntimeError, ValueError, KeyError) as exc:
            lines.append(f'**{title}**：夹具未通过：{exc}')
    lines.append('### 多次触发合并')
    for relics in (('SHURIKEN', 'ORNAMENTAL_FAN'), ('NUNCHAKU', 'SHURIKEN')):
        raw = rs.state_to_dict(prepared('STRIKE_IRONCLAD', 'Ironclad', False, focus=True))
        raw['player']['relics'] = [{'id': ident, 'counter': 9 if ident == 'NUNCHAKU' else 2} for ident in relics]
        raw['player']['energy'] = 6
        case = Case(rs.state_from_dict(raw), 'Ironclad', coverage)
        before = case.board()
        items = [[i, 1] for i, card in enumerate(before.view['hand'], 1) if card['type'] == '攻击']

        def advance(key: tuple[Any, ...], case: Case = case) -> Step:
            current = case.board()
            result, step = case.invoke(current, '出牌', [key[1] + 1, target_ref(current, key)])
            case.passive_events(result, step)
            return step

        result = batch_result(case.view.public, before, '出牌', items, advance)
        excerpt = result.text().split('\n停在:', 1)[0]
        lines.append(f'```text\n{excerpt}\n```')
    return '\n\n'.join(lines)


def affix_audit() -> str:
    public = Preview({'rm': {'game_version': VERSION, 'ascension': 10}}).public
    misc = json.loads((DB / 'misc.json').read_text(encoding='utf-8'))
    rows = [(field, amt, row['id']) for kind, field, amt in (
        ('enchantments', 'enchantment', 'enchantment_amount'), ('afflictions', 'affliction', 'affliction_stacks'),
    ) for row in misc[kind]]
    checked, invalid = 0, []
    for card in read_db('cards'):
        variants = (False, True) if card.get('upgrade') or card.get('upgraded_cost') is not None else (False,)
        for upgraded in variants:
            for kind_field, amount, ident in rows:
                item = {'id': card['id'], 'upgraded': upgraded, kind_field: ident, amount: 2}
                line = face(public.builder._card(item), {})
                affix = line.partition('〔')[2]
                if not affix or 'X' in affix or PLACEHOLDER.search(line) or DUP_PUNCT.search(line):
                    invalid.append(line)
                checked += 1
    if invalid:
        raise ValueError(f'{len(invalid)}处缺失附魔或未代入占位符：' + '；'.join(invalid[:8]))
    return f'## 附魔与侵蚀文字\n\n{checked} 条牌面拼接（每张基础／升级牌逐项叠加 {len(rows)} 种附魔和侵蚀，数值取2），未代入占位符和重复标点均为0。'


def report(cards: list[Check], potions: list[Check], monsters: list[Check], encounters: list[Check],
           coverage: Coverage, example: str, resources: list[str]) -> str:
    header = ['# 局内 harness 覆盖普查',
              'v0.111.0；本地引擎实跑，不调用模型。牌与药水按该版本数据库全量逐项建局，敌人和遭遇按引擎注册表；拥有升级牌面的升级版独立计项。敌人注册表的 4 个内部测试项不计（`MultiAttackMoveMonster`、`SingleAttackMoveMonster`、`OneHpMonster`、`TenHpMonster`）。未收录官方招式名的动作另列；这类动作显示实际行动摘要，不将其算作有名称的覆盖。通过只代表夹具触及的分支。',
              '| 项目 | 总数 | 实跑通过 | 不可打出，页面已核对 | 失败 | 未能构造 | 覆盖率 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
              + '\n'.join(summarize(k, v) for k, v in (('卡牌', cards), ('药水', potions), ('敌人', monsters), ('遭遇', encounters))),
              ('## 缺口与最小修法\n\n'
              '- **回合页缺信息：** 查看资源核对和卡牌实值失败项；为引擎已有、目前未公布的可见牌面值逐类补公开字段。\n'
              '- **工具不支持：** 看选择表中未复现或明确未支持的类型；先公开可选实体和原生动作，再增加工具绑定。\n'
              '- **结果看不出发生了什么：** 看触发表和冒烟结果；有结构化事件的补摘要，没有动作级来源的补来源字段。\n'
              '- **引擎未公开：** 无选项定位或无结构化伤害／格挡的情况不猜；在绑定增加只读结算事件或稳定公开快照，并以失败夹具回归。'),
              '## 五角色资源核对\n\n' + '\n'.join(resources) + '\n\n'
              '储君锻造体现在实际武器牌面，不另猜全局数值；静默猎手通用计数共用本回合／本场字段。'
              '奥斯提快照有生命、格挡、存活，没有独立能力列表。资源基线补验不能代替逐机制验证。',
              orb_order_audit(), star_cost_audit(), encyclopedia_audit(), affix_audit(),
              ('## 引擎选择种类\n\n'
               '`orb_slot`、`enemy_target`：**引擎有此类型但本版本无触发源**。'
               '搜索牌、遗物、药水、敌人与战斗钩子，未找到任何创建这两种选择的生产调用。'
               '以下路径均相对 `third_party/spire-mentor/sts2-rs/`：\n\n'
               '- `crates/sts2-core/src/lib.rs:2259`、`:2262`：只声明类型；`:11955–11977` 战斗结算分支不执行选择效果。\n'
               '- `crates/sts2-wire/src/emit/names.rs:115–116`：只序列化类型名；'
               '`crates/sts2-py/src/lib.rs:6596–6597`：测试注入两类型，不是战斗触发源。\n'
               '- 游戏本体核对：`MegaCrit.Sts2.Core.Models.Cards/Bash.cs:25` 与 '
               '`MegaCrit.Sts2.Core.Models.Potions/PoisonPotion.cs:25` 的敌方目标为动作参数，仍由出牌／药水工具提交。\n\n'
               '这两类不绑定工具，不计覆盖缺口。实际挂起的选择逐个用现场副本验证可选项。')]
    for kind in (*CHOICES, '多选', '可跳过／确认'):
        title = CHOICES.get(kind, kind)
        if item := coverage.choices.get(kind):
            header.append(f'### {title}（`{kind}`） · {item[0]}\n\n```text\n{item[1]}\n```\n\n```text\n{item[2]}\n```')
        else:
            why = (
                   '局外遗物暂存，战斗内未复现' if kind == 'paels_tooth_stash' else '本批实际动作未触发，待专用夹具')
            header.append(f'- {title}（`{kind}`）：{why}。')
    examples = named_triggers(coverage)
    opening_examples = opening_trigger_examples(coverage)
    baseline = {(k, n) for line in Path('tests/fixtures/combat_trigger_baseline.tsv').read_text().splitlines()
                for k, n in [line.split('\t', 1)]}
    assert len(baseline) == 155
    modifiers = {}
    for k, spec in MODIFIERS.items():
        assert k in baseline
        try:
            modifiers[k] = modifier_probe(k, spec)
        except (AssertionError, KeyError, RuntimeError, ValueError, StopIteration, TypeError) as exc:
            modifiers[k] = (False, f'`{spec[-1]}`；未取得可比对的页面及实际数值：{type(exc).__name__} {exc}')
    event_baseline = baseline - modifiers.keys()
    baseline_complete = sum(all(coverage.passives.get(k, (False, False, ''))[:2]) for k in event_baseline)
    modifiers_complete = sum(ok for ok, _ in modifiers.values())
    for raw_group, raw_title in baseline:
        coverage.passives.setdefault((raw_group, raw_title), (False, False, '固定夹具未捕获该来源的结算事件。'))
    source_count = len({name for _, name in coverage.passives})
    complete = sum(src and effect for src, effect, _ in coverage.passives.values())
    header.append('## 触发来源与效果\n\n'
                  f'固定 155 项：事件型 **{baseline_complete}/{len(event_baseline)}**，'
                  f'修正型 **{modifiers_complete}/{len(modifiers)}**。只读数值折叠列为修正，其余项（包括另有重置、消耗、生成效果）归事件。'
                  f'含新增观测共列 {source_count} 个不同名称、'
                  f'{len(coverage.passives)} 条按类型分开的记录，其中 {complete}/{len(coverage.passives)} 条同时展示来源和效果。'
                  '配对证据只算出现可见差异的动作；回包无法清楚归因时列「否」。'
                  '遗物计数变化用前后快照定位来源；回包是否能独立定位另判。\n\n'
                  '### 来源字段与剩余结算路径\n\n'
                  '- 在写事件时记录栈顶的来源类型、名称、持有者和实例号；从选择菜单恢复直接结算时还原栈。'
                  '回合抽牌按实际抽到的张数分配加抽份额；遗物的生命损失修正记录该回调的数值差。\n'
                  '- 能力的专用分支和后续任务仍存在缺口，见[具体路径与替代方案](../docs/模拟器问题追踪.md#战斗触发归因)。\n'
                  '- [遗物与能力配对探针](局内触发归因配对探针.md)列出有差异但缺来源、以及夹具未触发的对象。\n\n'
                  '两种来源字段均为空的事件（含重复验证的动作）：'
                  + '、'.join(f'`{k}` ×{v}' for k, v in coverage.event_gaps.most_common()) + '。\n\n'
                  '### 逐项证据\n\n'
                  '| 类型 | 来源 | 回包见来源 | 回包见效果 | 回包摘录 |\n| --- | --- | --- | --- | --- |\n'
                  + '\n'.join(f'| {k} | {n} | {"是" if src else "否"} | {"是" if effect else "否"} | '
                              f'{line.replace("|", "／").replace(chr(10), " ")} |'
                              for (k, n), (src, effect, line) in sorted(coverage.passives.items())))
    header.append('### 修正型对照\n\n| 类别 | 来源 | 核验 | 引擎入口与观察 |\n| --- | --- | --- | --- |\n' + '\n'.join(
        f'| {k} | {n} | {"通过" if ok else "未通过"} | {proof} |' for (k, n), (ok, proof) in modifiers.items()))
    header.extend([examples, opening_examples])
    header.append('## 已执行但没有对应官方招式名\n\n' + '\n'.join(
        f'- {name}：`{move}`（没有直接匹配的官方标题；局面仍显示实际行动摘要）'
        for name, move in sorted(coverage.missing_moves)))
    header.append('## 意图与数值事件\n\n- 意图：' + '、'.join(f'{k}×{v}' for k, v in coverage.intents.most_common())
                  + '\n- 数值：' + '、'.join(f'{k}×{v}' for k, v in coverage.numeric.most_common())
                  + '\n- 榨取在预览层按实测事件取值；其他数值缺口逐牌列出。伤害对照每目标首击（扣除格挡前），格挡对照首段；条件后续击另需逐状态夹具。')
    header.extend([example, *(listed(k, v) for k, v in (('卡牌', cards), ('药水', potions), ('敌人', monsters), ('遭遇', encounters)))])
    return complete_report('\n\n'.join(header) + '\n')


def complete_report(contents: str) -> str:
    """合入独立选择回归与有依据的版本例外，不改四项通过数。"""
    choice_notes = (
        ('add_generated_retained_to_hand', '已通过选择悖论专用夹具'),
        ('add_from_discard_free', '已通过液态记忆专用夹具'),
        ('entropy_transform', '已通过熵专用夹具'),
        ('foregone_conclusion_from_draw', '已通过既定事项专用夹具'),
        ('apply_sly_in_hand', '已通过手上技法专用夹具'),
        ('retain_at_turn_end', '保留菜单仅见于旧版计划妥当；本版效果是保留整手，不询问'),
    )
    for kind, note in choice_notes:
        contents = contents.replace(f'（`{kind}`）：本批实际动作未触发，待专用夹具。', f'（`{kind}`）：{note}。')
    notes = (
        '## 复跑与范围\n\n'
        '使用[工作区独立 wheel](../sim/patches/README.md#0013-战斗触发来源)：\n\n'
        '```bash\n'
        'export PYTHONPATH="$PWD/outputs/combat-turn-preview/source-followup/final/import:$PWD"\n'
        'uv run --no-sync python -m scripts.combat_harness_audit --strict\n'
        'uv run --no-sync python -m scripts.combat_harness_audit --regression choices\n'
        '```\n\n'
        '- 通过数包含已核对显示的不可打出牌，表中单列。\n'
        '- 敌人与遭遇的通过条件是所有实际触及的意图和可取得的上回合招式能渲染；没有对应官方名的招式逐项列在下方。\n'
        '- 触发计数只认可回包的一条触发说明明确把来源连到效果；名称和数值分开出现、相邻出现均不算关联。\n'
        '- 数字和动作由本地模拟器生成；不调用模型，不用于训练。'
    )
    start = contents.index('## 缺口与最小修法')
    end = contents.index('## 五角色资源核对', start)
    contents = contents[:start] + notes + '\n\n' + contents[end:]
    return contents.replace('## 触发来源与效果', extra_choice_audit() + '\n\n## 触发来源与效果', 1)


def blind_samples() -> str:
    """每角色从四条实跑结果固定随机抽三条，不写此前动作或开场。"""
    pool = {
        'Ironclad': ('BASH', 'CLASH', 'EVIL_EYE', 'MIDNIGHT'),
        'Silent': ('GRAND_FINALE', 'ACROBATICS', 'NEUTRALIZE', 'DAGGER_THROW'),
        'Defect': ('HOLOGRAM', 'DUALCAST', 'FTL', 'GLACIER'),
        'Regent': ('STRIKE_REGENT', 'VENERATE', 'CONSTELLATION', 'STARDUST'),
        'Necrobinder': ('BODYGUARD', 'BANSHEES_CRY', 'SQUEEZE', 'BONE_SHARDS'),
    }
    rng = Random(11)
    lines = ['# 五角色盲读返回']
    for role, cards in pool.items():
        for card in rng.sample(cards, 3):
            case = Case(prepared(card, role, False, focus=True), role, Coverage())
            board = case.board()
            keys = sorted(target_keys(board, 'play', 0), key=str)
            item = [1, target_ref(board, keys[0])] if len(keys) > 1 else 1
            result, _ = case.invoke(board, '出牌', item)
            lines.append(f'## {card}\n\n```text\n{result.text()}\n```')
    return '\n\n'.join(lines) + '\n'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--example-out', type=Path)
    p.add_argument('--blind-out', type=Path, help='单独生成五角色盲读样本')
    p.add_argument('--quick', action='store_true', help='只核对全息影像夹具')
    p.add_argument('--regression', choices=('orbs', 'stars', 'potions', 'choices', 'affixes', 'triggers', 'lifecycle'),
                   help='单跑指定机制的回归')
    p.add_argument('--strict', action='store_true', help='全量普查有失败或未构造时退出非零')
    args = p.parse_args()
    if args.blind_out:
        args.blind_out.write_text(blind_samples(), encoding='utf-8')
        return
    if args.regression == 'potions':
        results = [audit_potion(row, Coverage()) for row in read_db('potions')]
        print(listed('药水', results))
        assert all(c.status == '通过' for c in results)
        return
    if args.regression == 'lifecycle':
        print(opening_trigger_examples(Coverage()))
        return
    if args.regression == 'triggers':
        print(named_triggers(Coverage()))
        return
    if args.regression == 'choices':
        print(extra_choice_audit())
        return
    if args.regression:
        print({'orbs': orb_order_audit, 'stars': star_cost_audit, 'affixes': affix_audit}[args.regression]())
        return
    started = perf_counter_ns()
    coverage = Coverage()
    example = real_hologram(coverage)
    if args.example_out:
        args.example_out.write_text(example + '\n', encoding='utf-8')
    if args.quick:
        print(example)
        return
    for kind in ('card_select', 'exhaust_pile'):
        injected_choice_audit(coverage, kind)
    print('开始逐牌、逐药水', flush=True)
    cards = [audit_card(row, upgraded, coverage) for row in read_db('cards')
             for upgraded in ((False, True) if row.get('upgrade') or row.get('upgraded_cost') is not None else (False,))]
    potions = [audit_potion(row, coverage) for row in read_db('potions')]
    print('开始逐敌人与遭遇', flush=True)
    monsters = [audit_enemy(kind, coverage) for kind in rs.list_registry_names('monster') if kind not in ENGINE_TEST_MONSTERS]
    encounters = [audit_enemy(row['id'], coverage, encounter=row['id']) for row in rs.list_encounters()]
    resources = []
    for title, role in zip(('铁甲战士', '静默猎手', '故障机器人', '储君', '亡灵契约师'), ROLES.values(), strict=True):
        card = {'Defect': 'ZAP', 'Regent': 'STRIKE_REGENT', 'Necrobinder': 'BODYGUARD'}.get(role, 'STRIKE_IRONCLAD')
        try:
            case = Case(prepared(card, role, False, focus=True), role, coverage)
            b = case.board()
            cells = [f'{k}{v}' if k == '充能球' else f'{k}: {v}' for k, v in b.page.fields.items()
                     if k not in {'玩家', '药水', '敌方攻击合计'}]
            resources.append(f'- **{title}**：' + '；'.join(cells))
        except (ValueError, RuntimeError, KeyError) as exc:
            resources.append(f'- **{title}**：建局失败：{exc}')
    print('开始遗物和能力触发探针', flush=True)
    for row in read_db('cards'):
        if row['type'] == 'Power':
            try:
                audit_power(row, coverage)
            except (ValueError, RuntimeError, KeyError, IndexError, AssertionError):
                continue
    for row in read_db('relics'):
        try:
            trace_start = 'record_combat_triggers' in (rs.build_scenario_state.__text_signature__ or '')
            role = ROLES.get(row.get('pool', ''), 'Ironclad')
            case = Case(fixture(role, relic=row['id'], trace_start=trace_start), role, coverage)
            b = case.opening() if trace_start else case.board()
            keys = sorted((k for k in b.legal if k[0] == 'play'), key=str)
            if keys:
                k = keys[0]
                item = [k[1] + 1, target_ref(b, k)] if len(target_keys(b, 'play', k[1])) > 1 else k[1] + 1
                result, step = case.invoke(b, '出牌', item)
                case.passive_events(result, step)
                if step.after.choice_kind:
                    case.choices(result, display_name(row))
            rounds(case, display_name(row))
            state = fixture(role, relic=row['id'])
            d = rs.state_to_dict(state)
            d['player']['relics'] = [r for r in d['player']['relics'] if r['id'] != row['id']]
            passive_probe(coverage, display_name(row), '遗物', state, role, rs.state_from_dict(d))
        except (ValueError, RuntimeError, KeyError, IndexError, AssertionError):
            continue
    args.out.parent.mkdir(parents=True, exist_ok=True)
    contents = report(cards, potions, monsters, encounters, coverage, example, resources)
    elapsed = (perf_counter_ns() - started) / 1e9
    args.out.write_text(contents.replace('\n\n', f'\n\n全量耗时：{elapsed:.2f} 秒。\n\n', 1), encoding='utf-8')
    for name, rows in [('卡牌', cards), ('药水', potions), ('敌人', monsters), ('遭遇', encounters)]:
        print(summarize(name, rows))
    print(f'实际选择类型 {len(coverage.choices)}，实际触发来源 {len(coverage.passives)}')
    if args.strict and any(c.status in {'失败', '未能构造'} for c in cards + potions + monsters + encounters):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
