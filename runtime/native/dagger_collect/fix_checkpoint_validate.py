"""对固定对照样本直接恢复已存RPC检查点，避免重新建局造成系统随机流变化。"""
from __future__ import annotations
from release_config import path as release_path
import gzip
import json
import sys
import time
import traceback
from pathlib import Path
from runtime.native.dagger_collect import rewards_fix as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from runtime.native.dagger_collect.fix_validate import other_label, write
from replay_checkpoint import digest
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
from sim.strategic_card_refs import named_arguments
from sim.strategic_presentation import minimal_arguments
from teacher import Teacher
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'fix-rewards'))

def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    folder = BASE / 'validation' / job['key']
    complete = folder / 'checkpoint-comparison-complete.json'
    if complete.exists() and json.loads(complete.read_text()).get('compiler_revision', 0) >= 5:
        return
    selected = [r for r in json.loads((BASE / 'validation-selection-ids.json').read_text()) if r['key'] == job['key']]
    original = {r['point']: r for r in json.loads((folder / 'comparisons.json').read_text())}
    previous = {r['point']: r for r in json.loads((folder / 'checkpoint-comparisons.json').read_text())} if (folder / 'checkpoint-comparisons.json').exists() else {}
    if all((item['phase'] not in {'rewards', 'card_reward'} and item['point'] in previous for item in selected)):
        results = [{**previous[item['point']], 'compiler_revision': 5, 'reused_nonreward': True} for item in selected]
        write(folder / 'checkpoint-comparisons.json', results)
        write(complete, {'key': job['key'], 'compiler_revision': 5, 'points': len(results), 'nonreward_reused': True})
        return
    teacher = FixedTeacher(job, folder / 'checkpoint-teacher')
    results = []
    begin = time.time()
    try:
        for identity in selected:
            point = identity['point']
            old = original[point]
            if identity['phase'] not in {'rewards', 'card_reward'} and point in previous:
                results.append({**previous[point], 'compiler_revision': 5, 'reused_nonreward': True})
                write(folder / 'checkpoint-comparisons.json', results)
                continue
            assert old['reference'] == identity['reference'] and old['source_steps'] == identity['source_steps']
            with gzip.open(folder / 'checkpoints' / f'{point:04d}.json.gz', 'rt') as stream:
                checkpoint = json.load(stream)
            before = digest(checkpoint)
            game = teacher.game(teacher.pool[1].restore_into(checkpoint))
            page = game.surface()
            item = dict(old)
            try:
                if identity['phase'] in {'rewards', 'card_reward'}:
                    previous = Teacher.label(teacher, checkpoint, page)
                    result = teacher.reward_label(checkpoint)
                    item['old_label'] = previous['label']
                    item['old_equal'] = previous['label'] == identity['reference']
                else:
                    result = other_label(teacher, checkpoint, page, game)
                label = result['label']
                if label:
                    label = {'name': label['name'], 'arguments': minimal_arguments(label['name'], named_arguments(page, label['name'], label['arguments']))}
                item.update(label=label, equal=label == identity['reference'], usable=result['usable'], error=result.get('error'), compiler_revision=5, reward_boundary=result.get('reward_boundary'), full_state_equal=result.get('full_state_equal'), native_auto_actions=result.get('native_auto_actions'), source_actions=result.get('source_actions'), source_choices=result.get('source_choices'), probabilities=result.get('probabilities'))
            except Exception as exc:
                item.update(label=None, equal=False, error=type(exc).__name__ + ':' + str(exc), compiler_revision=5, fix_traceback=traceback.format_exc())
            item['checkpoint_unchanged'] = digest(checkpoint) == before
            assert item['checkpoint_unchanged']
            results.append(item)
            write(folder / 'checkpoint-comparisons.json', results)
        write(complete, {'key': job['key'], 'compiler_revision': 5, 'points': len(results), 'seconds': time.time() - begin})
    finally:
        teacher.close()
if __name__ == '__main__':
    main()
