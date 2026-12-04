"""真实模型走局，复用已验收的独立宿主老师与房间工具。"""
from __future__ import annotations
from release_config import path as release_path
import gzip
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any
ROOT = Path(os.environ['DAGGER_RUNTIME_ROOT'])
sys.path.insert(0, str(ROOT / 'ours/dagger'))
from runtime.native.dagger.collect import write
from eval.strategic_tool_harness import StrategicToolHarness
from replay_checkpoint import ReplayHost, canonical
from strategic_tool_trace import ToolTrace
from teacher import Teacher, current_observation, inference
SYSTEM = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。'

def main():
    import urllib.request
    endpoint = sys.argv[3]
    while True:
        try:
            request = urllib.request.Request(endpoint + '/models', headers={'Authorization': 'Bearer ' + Path(os.environ['DAGGER_KEY_FILE']).read_text().strip()})
            with urllib.request.urlopen(request, timeout=5):
                break
        except OSError:
            time.sleep(10)
    job = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]) / job['key']
    out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(job, out / 'annotation')
    labels = []
    maps = set()
    first_difference = None
    actual_host: Any = None

    class ActualHost(ReplayHost):

        def __init__(self, key, **kwargs):
            nonlocal actual_host
            capture = out / 'hosts' / key / 'battles.jsonl'
            capture.parent.mkdir(parents=True, exist_ok=True)
            public_capture = out / 'battles.jsonl'
            public_capture.unlink(missing_ok=True)
            public_capture.symlink_to(capture)
            super().__init__(key, folder=out / 'hosts', capture=capture)
            actual_host = self

    class Harness(StrategicToolHarness):

        def request(self):
            nonlocal first_difference
            previous = getattr(self, 'pending', None)
            if previous is not None:
                previous.update(model_call=None, net_equal=False, string_equal=False, model_error='模型响应未形成工具调用')
                if first_difference is None:
                    first_difference = previous['point']
                    previous['steps_since_first_divergence'] = 0
                self.pending = None
            self.conversation.system_prompt = SYSTEM
            request = super().request()
            if request is None:
                return None
            host = actual_host
            page = self.game.surface()
            with gzip.open(out / 'decisions.jsonl.gz', 'at') as stream:
                stream.write(json.dumps(self.game.row, ensure_ascii=False) + '\n')
            checkpoint = host.checkpoint()
            point = len(labels)
            path = out / 'checkpoints' / f'{point:04d}.json.gz'
            path.parent.mkdir(exist_ok=True)
            with gzip.open(path, 'wt') as stream:
                json.dump(checkpoint, stream, ensure_ascii=False)
            start = time.monotonic()
            try:
                full_route = page.phase == 'map_choice' and host.last_obs.act not in maps
                if self.game.row['decision'] == 'TREASURE':
                    from live_actions import as_call
                    from sim.strategic_tools import dispatch
                    source = teacher.pool[0].restore_into(checkpoint)
                    source.json('strategic_tools_disable')
                    source.obs({'op': 'strategic_observation'})
                    expected = canonical(source.json('strategic_checkpoint'))
                    expected_rng = source.json('dagger_rng')
                    label = None
                    for option in range(len(page.actions)):
                        branch = teacher.pool[1].restore_into(checkpoint)
                        candidate = teacher.game(branch, self.game.native_step)
                        name, args = as_call(candidate, option)
                        result = dispatch(candidate, name, args)
                        if result.reason != 'invalid' and canonical(branch.json('strategic_checkpoint')) == expected and (branch.json('dagger_rng') == expected_rng):
                            label = {'name': name, 'arguments': args}
                            break
                    tag = {'label': label, 'usable': label is not None, 'error': None if label else '宝箱原生自动结算无等效工具', 'source_actions': [], 'probabilities': [], 'native_automatic': True}
                else:
                    tag = teacher.label(checkpoint, page, full_route=full_route)
                if full_route and (tag.get('label') or {}).get('name') == '前往':
                    maps.add(host.last_obs.act)
            except Exception as exc:
                tag = {'label': None, 'usable': False, 'error': type(exc).__name__ + ':' + str(exc), 'traceback': traceback.format_exc()}
            tag.update(point=point, native_step=self.game.native_step, phase=page.phase, prior_divergence=first_difference is not None, steps_since_first_divergence=None if first_difference is None else point - first_difference, original_state_unchanged=canonical(host.json('strategic_checkpoint')) == canonical(checkpoint['save']) and host.json('dagger_rng') == checkpoint['global_rng'])
            if not tag['original_state_unchanged']:
                raise RuntimeError('标注改变原始对局')
            if tag['label']:
                try:
                    branch = teacher.pool[1].restore_into(checkpoint)
                    game = teacher.game(branch, self.game.native_step)
                    from copy import deepcopy
                    for field in ('plan', 'walked', 'plan_act', 'used_roots', 'removed_roots', 'battle_summaries'):
                        setattr(game, field, deepcopy(getattr(self.game, field)))
                    if game.surface().snapshot != page.snapshot:
                        raise ValueError('样本初始公开页面与模型当前页面不同')
                    recorder = ToolTrace({**job, 'key': job['key'] + f'-point-{point:04d}'})
                    probabilities = []

                    def probability(owner, command):
                        obs, indices = current_observation(owner)
                        choice, distribution = inference(teacher.net, obs)
                        action = command['action']
                        probabilities.append({'action': action, 'probability': distribution[indices.index(action)] if action in indices else 0.0, 'greedy_action': indices[choice], 'decision': obs.decision.name})
                    branch.step_hook = probability
                    response = recorder.call(game, tag['label']['name'], tag['label']['arguments'])
                    branch.step_hook = None
                    if response.reason == 'invalid':
                        raise ValueError(response.text())
                    tag['compiled_probabilities'] = probabilities
                    self.teacher_net = canonical(branch.json('strategic_checkpoint'))
                    self.teacher_rng = branch.json('dagger_rng')
                    tag['net_comparable'] = True
                    doc = recorder.document({'win': None, 'floor': host.last_obs.floor}, complete=True)
                    for room in doc['rooms']:
                        room.update(usable=tag['usable'], training_usable=tag['usable'], unusable_reasons=[] if tag['usable'] else [tag['error']])
                        for turn in room['turns']:
                            if turn['role'] == 'assistant':
                                turn.update(training_usable=tag['usable'], selected_probabilities=[p['probability'] for p in probabilities], dagger_point=point)
                    doc['meta'].update(dagger=True, seed=job['seed'], source_native_step=self.game.native_step, teacher='AlphaDefect greedy', checkpoint_digest=checkpoint['digest'])
                    sample = out / 'samples' / f'{point:04d}' / 'viewer.json'
                    write(sample, doc)
                    tag['sample'] = str(sample)
                except Exception as exc:
                    tag.update(usable=False, error='样本执行:' + type(exc).__name__ + ':' + str(exc))
                finally:
                    teacher.pool[1].step_hook = None
            tag['original_state_unchanged'] = tag['original_state_unchanged'] and canonical(host.json('strategic_checkpoint')) == canonical(checkpoint['save']) and (host.json('dagger_rng') == checkpoint['global_rng'])
            if not tag['original_state_unchanged']:
                raise RuntimeError('样本分支执行改变原始对局')
            tag['total_seconds'] = time.monotonic() - start
            labels.append(tag)
            self.pending = tag
            write(out / 'labels.json', labels)
            return request

        def call(self, name, args, **kwargs):
            nonlocal first_difference
            result = super().call(name, args, **kwargs)
            tag = getattr(self, 'pending', None)
            if tag is not None:
                model = {'name': name, 'arguments': args}
                tag['model_call'] = model
                tag['behavior_executor'] = 'model' if kwargs.get('call_id') else 'fallback'
                tag['string_equal'] = json.dumps(model, sort_keys=True, ensure_ascii=False, separators=(',', ':')) == json.dumps(tag['label'], sort_keys=True, ensure_ascii=False, separators=(',', ':'))
                if tag.get('net_comparable'):
                    tag['net_equal'] = canonical(actual_host.json('strategic_checkpoint')) == self.teacher_net and actual_host.json('dagger_rng') == self.teacher_rng
                    if name == '前往' and (tag['label'] or {}).get('name') == '前往':
                        tag['net_equal'] = tag['net_equal'] and args.get('路线') == tag['label']['arguments'].get('路线')
                else:
                    tag['net_equal'] = None
                tag['model_result'] = result.text()
                if tag['net_equal'] is False and first_difference is None:
                    first_difference = tag['point']
                    tag['steps_since_first_divergence'] = 0
                self.pending = None
                write(out / 'labels.json', labels)
            return result
    spec = importlib.util.spec_from_file_location('validated_live_game', str(release_path('NATIVE_LIVE_GAME', 'runtime/native/live_game.py') / ''))
    assert spec is not None and spec.loader is not None
    live: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    live.env.load_network = lambda role: teacher.net
    live.JsonHost = ActualHost
    live.StrategicToolHarness = Harness
    sys.argv = ['live_game', '--job', json.dumps(job), '--policy', 'llm', '--out', str(out), '--endpoint', sys.argv[3], '--key-file', os.environ['DAGGER_KEY_FILE'], '--model', 'mixed27b']
    try:
        live.main()
    finally:
        teacher.close()
        for tag in labels:
            tag.pop('teacher_net', None)
            tag.pop('teacher_rng', None)
        write(out / 'labels.json', labels)
if __name__ == '__main__':
    import fcntl
    job = json.loads(Path(sys.argv[1]).read_text())
    folder = Path(sys.argv[2]) / job['key']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (folder / 'result.json').exists():
            main()
