"""入场、模拟器动作绑定及账本。预览模块负责公开页面和停点。"""
from collections import Counter
from time import perf_counter_ns

import sts2_rs as engine

from scripts.combat_decision_trace import action_key, run_action
from scripts.combat_turn_preview import (
    Preview,
    Step,
    breakpoints,
    mark_challenge,
    observe_events,
    page_round,
    player_start_lines,
    show_combat_start,
)
from sim.combat_trigger_events import events_since


def bridge(action):
    if action['action'] == 'discard_potion':
        return ('discard_potion', action['potion_slot']), action
    normalized = run_action(action)
    if 'ally_index' in action:
        normalized['ally_index'] = action['ally_index']
    key = action_key(normalized)
    return (*key, action['ally_index']) if 'ally_index' in action else key, normalized


def enter(row, world_seed=None):
    if row.get('pending_choice_turn1'):
        raise ValueError('入场序列化无法恢复已打开的选择屏')
    info = row['rm']
    rm = engine.RunManager(seed=int(info['seed']) if world_seed is None else world_seed,
                           character=row['character'], ascension_level=info['ascension'],
                           game_version=info['game_version'], player_choices=True)
    state = engine.state_from_dict(row['state'])
    if world_seed is not None:
        state = state.belief_view(world_seed)
    room = row['room_type']
    rm.debug_enter_combat(state, 'monster' if room == 'event' else room)
    if room == 'event':
        rm.debug_set_room_type(room)
    rm.set_record_combat_log(True)
    rm.set_record_combat_triggers(True)
    return rm


class LivePreview(Preview):
    def squeeze_preview(self, cs, raw, index, legal):
        # 旧预览的动作解码不接主动弃瓶；此探针只需要该牌的出牌候选。
        return super().squeeze_preview(cs, raw, index, [a for a in legal if a['action'] == 'play'])


class Combat:
    def __init__(self, rm, row, *, env=None, legacy_turns=False):
        self.rm, self.row = rm, row
        self.legacy_turns = legacy_turns
        self.preview = LivePreview(row, env=env)
        self.ns = Counter()
        self.segment, self.extra = 1, False
        self.offset, self.trigger_offset = 0, 0
        self.moves = {}
        self.ledger = []
        self.challenge = None
        self.refresh()
        self.started_round = self.board.view['turn']
        opening = self.events()
        show_combat_start(self.preview.public, self.board, opening)
        self.entry_hp = self.board.raw['player']['hp']

    def refresh(self):
        start = perf_counter_ns()
        self.terminal = self.rm.phase() != 'combat' or self.rm.is_over()
        state = self.rm.combat_state()
        actions = [] if self.terminal else self.rm.available_actions()
        self.ns['simulator'] += perf_counter_ns() - start
        start = perf_counter_ns()
        mapped = [bridge(a) for a in actions]
        self.actions = {key: a for (key, _), a in zip(mapped, actions, strict=True)}
        self.board = self.preview.board(state, [norm for _, norm in mapped])
        self.ns['render'] += perf_counter_ns() - start

    def events(self):
        start = perf_counter_ns()
        if self.rm.combat_log_dropped():
            raise RuntimeError('战斗事件已丢失')
        rows, self.offset, self.trigger_offset = events_since(self.rm, self.offset, self.trigger_offset)
        self.ns['simulator'] += perf_counter_ns() - start
        return rows

    def label(self):
        return page_round(self.board, self.started_round, self.extra)

    def advance(self, key, direct=None):
        before, label, segment = self.board, self.label(), self.segment
        start = perf_counter_ns()
        if direct is None:
            if self.rm.take_action(self.actions[key]) not in {'advanced', 'run_over'}:
                raise RuntimeError('模拟器拒绝了当步合法动作')
        else:
            record = direct(self.rm)
            if record is None:
                raise RuntimeError('老师未返回动作')
            key, _ = bridge(record['action'])
        self.ns['simulator'] += perf_counter_ns() - start
        self.refresh()
        events = self.events()
        after = self.board
        start = perf_counter_ns()
        ended = key[0] == 'end_turn'
        round_changed = before.view['turn'] != after.view['turn']
        if self.legacy_turns:
            advanced = round_changed or ((ended or before.suspended) and not after.suspended)
            changed = advanced and not self.terminal and not after.suspended and not after.choice_kind
        else:
            # 引擎切入玩家回合时增加轮号或额外回合计数，随后才结算起手与选择。
            # 恢复暂停（出牌、玩家回合结束或敌方行动）不单独构成新回合。
            extra_turns = 'extra_turns_taken_this_combat'
            advanced = round_changed or after.raw['player'].get(extra_turns, 0) > before.raw['player'].get(extra_turns, 0)
            # 起手可以直接结束战斗；仍计已开始的回合，终局不请求模型。
            changed = advanced
        if changed:
            self.segment += 1
            self.extra = self.started_round == after.view['turn']
            self.started_round = after.view['turn']
        tags = breakpoints(before, after, events, key, end=ended or advanced, terminal=self.terminal)
        self.account(before, after, events, key, label)
        render = perf_counter_ns()
        observe_events(self.preview.public, before, after, events, self.moves, new_turn=changed)
        step = Step(before, after, key, events, tags, segment, label, self.label(),
                    stop_ns=render - start, new_turn=changed)
        if changed and not self.terminal and not self.legacy_turns:
            after.page.player_start = tuple(player_start_lines(self.preview.public, step))
        self.ns['render'] += perf_counter_ns() - render
        if self.terminal:
            self.challenge = mark_challenge(step)
        return step

    def account(self, before, after, events, key, label):
        old, new = before.raw['player'], after.raw['player']
        loss = Counter()
        for e in events:
            if e['kind'] != 'damage' or e['receiver']['kind'] != 'player':
                continue
            dealer = e.get('dealer') or {}
            source = (e.get('trigger_source') or {}).get('owner') or {}
            cause = dealer.get('kind') or (source.get('kind') if isinstance(source, dict) else None)
            bucket = {'monster': 'enemy_loss', 'player': 'self_loss'}.get(cause or '', 'unattributed_loss')
            loss[bucket] += max(0, e['hp_before'] - max(0, e['hp_after']))
        executions = [{'cause': e['power'], 'source': e['trigger_source']['owner']['id'], 'hp_before': e['hp_before']}
                      for e in events if e['kind'] == 'execution']
        net = new['hp'] - old['hp']
        delta = net + loss.total() + sum(e['hp_before'] for e in executions)
        potions = []
        if key[0] in {'potion', 'discard_potion'}:
            potion = next(p['name'] for p in before.view['player']['potions'] if p['slot'] == key[1])
            potions.append({'name': potion, 'mode': 'used' if key[0] == 'potion' else 'discarded'})
        if old['potions'].count('FAIRY_IN_A_BOTTLE') > new['potions'].count('FAIRY_IN_A_BOTTLE') and loss.total() >= old['hp']:
            potions.append({'name': self.preview.public.name('potions', 'FAIRY_IN_A_BOTTLE'), 'mode': 'automatic'})
        self.ledger.append(dict(round=label, action=key[0], **loss, hp_change=net, max_hp_change=new['max_hp']-old['max_hp'],
                                positive_unlogged_delta=max(0, delta), negative_unlogged_delta=max(0, -delta),
                                heal_overflow=None, potions=potions, non_damage_deaths=executions))

    def outcome(self):
        total = Counter()
        for step in self.ledger:
            for key in ('enemy_loss', 'self_loss', 'unattributed_loss', 'positive_unlogged_delta', 'negative_unlogged_delta'):
                total[key] += step.get(key, 0)
        phase = self.board.raw['phase']
        hp = self.board.raw['player']['hp']
        outcome = {'Victory': 'win', 'Defeat': 'loss'}.get(phase)
        if (self.challenge or {}).get('timed_out'):
            outcome = 'timeout'
        return dict(terminal=self.terminal, outcome=outcome,
                    hp_start=self.entry_hp, hp_end=hp, hp_change=hp-self.entry_hp, **total,
                    heal_overflow=None, rounds=self.segment, actions=len(self.ledger),
                    non_damage_deaths=[d for step in self.ledger for d in step['non_damage_deaths']],
                    potions=[p for step in self.ledger for p in step['potions']]) | (self.challenge or {})
