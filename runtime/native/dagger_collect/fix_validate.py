"""留出原生对局重放到示范停点，在同一检查点比较旧标注、新标注与发布示范。"""
from __future__ import annotations
from release_config import path as release_path
import collections
import gzip
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime.native.dagger_collect import rewards_fix as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
import strategic_reward_pair as pair
import strategic_tool_trace as trace
from live_actions import as_call
from replay_checkpoint import ReplayHost, canonical
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
from sim.strategic_tools import dispatch
from teacher import Teacher
DATA = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_teacher_v1'))
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'fix-rewards'))
OriginalTrace = trace.ToolTrace

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def other_label(teacher, checkpoint, page, game):
    if game.row['decision'] != 'TREASURE':
        return teacher.label(checkpoint, page, full_route=page.phase == 'map_choice')
    source = teacher.pool[0].restore_into(checkpoint)
    source.json('strategic_tools_disable')
    source.obs({'op': 'strategic_observation'})
    expected = canonical(source.json('strategic_checkpoint'))
    rng = source.json('dagger_rng')
    for i in range(len(page.actions)):
        target = teacher.pool[1].restore_into(checkpoint)
        candidate = teacher.game(target)
        name, args = as_call(candidate, i)
        receipt = dispatch(candidate, name, args)
        if receipt.reason != 'invalid' and canonical(target.json('strategic_checkpoint')) == expected and (target.json('dagger_rng') == rng):
            return {'label': {'name': name, 'arguments': args}, 'usable': True}
    raise ValueError('宝箱无原生自动拿取的等效工具')

def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    folder = BASE / 'validation' / job['key']
    if (folder / 'complete.json').exists() and json.loads((folder / 'complete.json').read_text()).get('compiler_revision', 1) >= 3:
        return
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder / 'source/raw' / job['key']
    raw.mkdir(parents=True, exist_ok=True)
    for name in ['replay.jsonl.gz', 'decisions.jsonl.gz', 'battles.jsonl', 'result.json']:
        target = raw / name
        if not target.exists():
            shutil.copyfile(DATA / 'native' / job['key'] / name, target)
    reference = json.loads((DATA / 'runs' / job['character'] / f'A{job['ascension']:02d}' / job['seed'] / 'dialogue.json').read_text())
    expected = collections.defaultdict(collections.deque)
    for room in reference['rooms']:
        if not room.get('training_usable'):
            continue
        for turn in room['turns']:
            if turn['role'] == 'assistant' and turn.get('training_usable', True):
                call = json.loads(turn['text'])
                key = (room['act'], room['floor'], call['name'], tuple(turn.get('native_steps', [])))
                expected[key].append(call)
    with gzip.open(raw / 'decisions.jsonl.gz', 'rt') as stream:
        source_rows = {r['step']: r for r in map(json.loads, stream)}
    teacher = FixedTeacher(job, folder / 'teacher')
    records = []
    counts = collections.Counter()
    shared = None
    hosts = {}

    class Host(ReplayHost):

        def __init__(self, key, **kwargs):
            nonlocal shared
            super().__init__(key, folder=folder / 'hosts', global_rng=shared)
            shared = self.initial_global_rng
            if key.endswith('pair-original'):
                hosts['baseline'] = self

    class Recorder(OriginalTrace):

        def call(self, game, name, args, source_steps=()):
            steps = list(source_steps)
            page = game.surface()
            phase = page.phase
            key = (game.row['map']['act'] + 1, game.row['state']['run']['floor'] - 1, name, tuple(steps))
            match = expected[key].popleft() if expected.get(key) else None
            cap = 10 if phase in {'rewards', 'card_reward'} else 3
            if match and counts[phase] < cap:
                counts[phase] += 1
                checkpoint = game.host.checkpoint()
                saved = folder / 'checkpoints' / f'{len(records):04d}.json.gz'
                saved.parent.mkdir(exist_ok=True)
                with gzip.open(saved, 'wt') as stream:
                    json.dump(checkpoint, stream, ensure_ascii=False)
                item = {'key': job['key'], 'character': job['character'], 'ascension': job['ascension'], 'phase': phase, 'source_steps': steps, 'reference': match, 'point': len(records)}
                position = (steps[-1] + 1 if phase in {'rewards', 'card_reward', 'shop'} else steps[0]) if steps else None
                item['reference_native_position'] = position
                if position in source_rows:
                    baseline = hosts['baseline'].json('state')
                    original = source_rows[position]['state']
                    item['reference_native_state_equal'] = baseline.get('run') == original.get('run')
                else:
                    item['reference_native_state_equal'] = None
                try:
                    if phase in {'rewards', 'card_reward'}:
                        trace.ToolTrace = OriginalTrace
                        try:
                            old = Teacher.label(teacher, checkpoint, page)
                        finally:
                            trace.ToolTrace = Recorder
                        new = teacher.reward_label(checkpoint, game.native_step)
                        item['old_label'] = old['label']
                        item['old_equal'] = old['label'] == match
                    else:
                        trace.ToolTrace = OriginalTrace
                        try:
                            new = other_label(teacher, checkpoint, page, game)
                        finally:
                            trace.ToolTrace = Recorder
                    item.update(label=new['label'], equal=new['label'] == match, usable=new['usable'], error=new.get('error'), source_actions=new.get('source_actions'), source_choices=new.get('source_choices'), probabilities=new.get('probabilities'), compiler_revision=new.get('compiler_revision', getattr(FixedTeacher, 'revision', 1)), reward_boundary=new.get('reward_boundary'), full_state_equal=new.get('full_state_equal'))
                except Exception as exc:
                    item.update(equal=False, error=type(exc).__name__ + ':' + str(exc), traceback=traceback.format_exc())
                item['checkpoint_unchanged'] = canonical(game.host.json('strategic_checkpoint')) == canonical(checkpoint['save']) and game.host.json('dagger_rng') == checkpoint['global_rng']
                assert item['checkpoint_unchanged']
                records.append(item)
                write(folder / 'comparisons.json', records)
            return super().call(game, name, args, steps)
    pair.JsonHost = Host
    trace.ToolTrace = Recorder
    start = time.time()
    try:
        outcome = pair.run_job({**job, 'replay': str(raw / 'replay.jsonl.gz'), 'room_tolerant': True}, folder / 'source', folder / 'compiled', ('REWARDS', 'SHOP'), True)
        write(folder / 'complete.json', {'job': job, 'comparisons': len(records), 'seconds': time.time() - start, 'result': outcome, 'compiler_revision': getattr(FixedTeacher, 'revision', 1)})
    finally:
        teacher.close()
if __name__ == '__main__':
    main()
