"""奖励从当前检查点推演到整屏结束，再复用生产版净结果参数编译器。"""
from __future__ import annotations
from release_config import path as release_path
import collections
import json
import os
import sys
import time
from functools import cache
from pathlib import Path
from typing import Any
ROOT = Path(os.environ['DAGGER_RUNTIME_ROOT'])
sys.path.insert(0, str(ROOT / 'ours/dagger'))
import replay_checkpoint as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from automatic import automatic_native
from replay_checkpoint import canonical
from sim.strategic_card_refs import named_arguments
from sim.strategic_presentation import minimal_arguments
from sim.strategic_tools import CHOICE, REVEAL, dispatch
from strategic_generic_plan import generic_call
from strategic_net_plan import net_reward_arguments
from strategic_source_match import matching_selection
from teacher import Teacher, current_observation, inference

@cache
def host_auto_relics():
    dll = Path(os.environ.get('DAGGER_HOST_DLL', ROOT / f'out/dagger/host-build/{os.environ.get('LIVE_PROFILE', 'native')}/release/Sts2Headless.dll'))
    configuration = json.loads(dll.with_suffix('.runtimeconfig.json').read_text())
    path = Path(configuration['runtimeOptions']['configProperties']['Sts2NoDownsideRelics'])
    if not path.is_absolute():
        path = ROOT / path
    return {line.strip() for line in path.read_text().splitlines() if line.strip() and (not line.strip().startswith('#'))}

def reward_compile_rows(entry, rows, initial):
    gained = collections.Counter(initial['run']['relics']) - collections.Counter(entry['state']['run']['relics'])
    automatic_rows = []
    automatic_slots = []
    for relic in initial['run']['relics']:
        if not gained[relic]:
            continue
        item = next((item for item in entry['public_details'].get('reward_items', []) if item['kind'] == 'RelicReward' and (not item['selected']) and (item['relic']['id'] == relic) and (item['slot'] not in automatic_slots)), None)
        if item is not None:
            automatic_slots.append(item['slot'])
            gained[relic] -= 1
            automatic_rows.append({'step': -len(initial['run']['relics']) + len(automatic_rows), 'decision': 'REWARDS', 'public_details': {'reward_items': [{**item, 'selected': True}]}})
    return (automatic_rows + rows, automatic_rows, automatic_slots)

class FixedTeacher(Teacher):
    revision = 5

    def label(self, checkpoint, page, *, full_route=False):
        if page.phase in {'rewards', 'card_reward'}:
            return self.reward_label(checkpoint)
        choices = []

        def record(host, command):
            choices.append(host.json('state')['choices'][command['action']])
        self.pool[0].step_hook = record
        try:
            result = super().label(checkpoint, page, full_route=full_route)
            result['source_choices'] = choices[:len(result.get('source_actions', []))]
            return result
        finally:
            self.pool[0].step_hook = None

    def reward_label(self, checkpoint, native_step=0):
        start = time.monotonic()
        source = self.pool[0].restore_into(checkpoint)
        entry_game = self.game(source, native_step)
        entry = entry_game.row
        native_auto_actions = []
        source.json('strategic_tools_disable')
        source.obs({'op': 'strategic_observation'})
        native_state = source.json('state')
        pending = source.json('strategic_public')
        automatic_slots = {item['slot'] for item in pending.get('reward_items', []) if native_state['decision'] == 'Rewards' and item['kind'] == 'RelicReward' and (not item['selected']) and (item.get('group', -1) == -1) and (item['relic']['id'] in host_auto_relics())}
        if automatic_slots:
            source.json('strategic_tools_enable')
            entry_game.refresh()
        for _ in range(30):
            current = entry_game.surface()
            if current.phase != 'rewards':
                break
            slot = next((item['slot'] for item in entry_game.row['public_details'].get('reward_items', []) if item['slot'] in automatic_slots and item['kind'] == 'RelicReward' and (not item['selected'])), None)
            if slot is None:
                break
            action = next((a for a in current.actions if a['action'] == 'claim_reward' and a['slot'] == slot), None)
            if action is None:
                break
            native_auto_actions.append({'reward_slot': slot, 'probability': None, 'automatic': True})
            entry_game.submit(action)
        source.json('strategic_tools_disable')
        source.obs({'op': 'strategic_observation'})
        rows, actions, probabilities, snapshots = ([], [], [], [])
        initial = source.json('state')
        for step in range(200):
            obs, mapping = current_observation(source)
            state = source.json('state')
            row = source.public_row(self.job['key'], self.job['character'], self.job['ascension'], self.job['seed'], step, tool_mode=True)
            if obs.done or obs.stuck:
                break
            if (step or native_auto_actions) and (state['decision'] == 'Map' or obs.in_combat or state.get('run', {}).get('coord') != initial.get('run', {}).get('coord') or (state['decision'] not in {'Rewards', 'CardReward'} and (not row['public_details'].get('reward_items')))):
                break
            choice, distribution = inference(self.net, obs)
            action = mapping[choice]
            forced = automatic_native(row, self.adapter)
            if forced is not None:
                action = forced
                choice = mapping.index(action)
            snapshots.append((canonical(source.json('strategic_checkpoint')), source.json('dagger_rng')))
            row['action'] = action
            rows.append(row)
            actions.append({'a': action, 'combat': False, 'd': int(obs.decision), 'choice': state['choices'][action]})
            probabilities.append({'step': step, 'action': action, 'native_action': choice, 'probability': distribution[choice], 'decision': obs.decision.name, 'combat': False, 'automatic': forced is not None})
            source.obs({'op': 'step', 'action': action})
        else:
            raise RuntimeError('奖励整屏推演超过200个原生动作')
        terminal = source.json('state')
        expected = canonical(source.json('strategic_checkpoint'))
        expected_rng = source.json('dagger_rng')
        if terminal.get('run') is None:
            raise ValueError('奖励终态缺少玩家字段')
        compile_rows, automatic_rows, automatic_slots = reward_compile_rows(entry, rows, initial)
        target = self.pool[1].restore_into(checkpoint)
        game = self.game(target, native_step)
        name = '奖励'
        boundary = 'whole_screen'
        alternatives = [(i, row) for i, row in enumerate(rows) if row['decision'] == 'CARD_REWARD' and row['state']['choices'][row['action']][0] == 'card_alt' and (row['state']['choices'][row['action']][1] in {'ALT:SACRIFICE', 'ALT:REROLL'})]
        expected_prefix = len(actions)
        drinks = [(i, row) for i, row in enumerate(rows) if row['state']['choices'][row['action']][0] == 'potion']
        args: dict[str, Any]
        if drinks and (not alternatives or drinks[0][0] < alternatives[0][0]):
            index, potion = drinks[0]
            if index == 0 and (not automatic_slots):
                candidate_name, candidate_args, *_ = generic_call(game, potion, rows, self.adapter)
                assert candidate_name == '药水' and candidate_args is not None
                name, args = (candidate_name, candidate_args)
                expected_prefix = 1
                expected, expected_rng = snapshots[1] if len(snapshots) > 1 else (expected, expected_rng)
                boundary = 'potion_action'
            else:
                args = net_reward_arguments(entry, automatic_rows + rows[:index], potion['state']['run'])
                args['离开'] = False
                expected, expected_rng = snapshots[index]
                expected_prefix = index
                boundary = 'before_potion_action'
        elif alternatives:
            index, alternative = alternatives[0]
            slot = alternative['public_details']['reward_active_slot']
            if game.surface().phase == 'card_reward' and entry['public_details'].get('reward_active_slot') == slot:
                name, args = ('选择', {'选项': [matching_selection(game, alternative)]})
                expected, expected_rng = snapshots[index + 1] if index + 1 < len(snapshots) else (expected, expected_rng)
                boundary = 'card_alternative'
                expected_prefix = index + 1
            else:
                selected = {item['slot'] for item in alternative['public_details']['reward_items'] if item['selected']}
                prefix = [item for item in entry['public_details']['reward_items'] if not item['selected'] and item['slot'] in selected]
                args = net_reward_arguments(entry, automatic_rows + rows[:index], alternative['state']['run']) if prefix else {'领取': [slot + 1]}
                args['离开'] = False
                expected, expected_rng = snapshots[index]
                boundary = 'reveal_card_alternative'
                expected_prefix = index
        else:
            try:
                args = net_reward_arguments(entry, compile_rows, terminal['run'])
            except ValueError as exc:
                if not str(exc).startswith('终态含入口奖品不能解释的药水') or not rows or rows[-1]['state']['choices'][rows[-1]['action']][0] != 'leave':
                    raise
                index = len(rows) - 1
                args = net_reward_arguments(entry, automatic_rows + rows[:index], rows[index]['state']['run'])
                args['离开'] = False
                expected, expected_rng = snapshots[index]
                expected_prefix = index
                boundary = 'before_random_reward_exit'
        args = minimal_arguments(name, named_arguments(game.surface(), name, args))
        receipt = dispatch(game, name, args)
        actual = canonical(target.json('strategic_checkpoint'))
        actual_rng = target.json('dagger_rng')
        equal = actual == expected and actual_rng == expected_rng
        matched_prefix = expected_prefix if equal else None
        if not equal and (boundary != 'whole_screen' or receipt.reason in {CHOICE, REVEAL}):
            matched_prefix = next((i for i, (save, rng) in enumerate(snapshots) if actual == save and actual_rng == rng), None)
            equal = matched_prefix is not None
        return {'label': {'name': name, 'arguments': args}, 'usable': receipt.reason != 'invalid' and equal, 'error': None if equal and receipt.reason != 'invalid' else '奖励净调用与原生整屏终态不同:' + receipt.reason, 'source_actions': actions, 'probabilities': probabilities, 'boundary': True, 'compiler_revision': 5, 'potion_boundary_revision': 1, 'reward_loop_revision': 2, 'native_auto_actions': native_auto_actions, 'native_auto_claim_slots': automatic_slots, 'matched_source_prefix': matched_prefix, 'reward_boundary': boundary, 'full_reward_screen': boundary == 'whole_screen', 'full_state_equal': equal, 'seconds': time.monotonic() - start, 'teacher_tool_result': receipt.text()}
