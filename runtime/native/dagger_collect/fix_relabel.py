"""仅重放已保存状态；整屏奖励重标，全部停点重新执行老师和模型调用作净结果比较。"""
from __future__ import annotations
from release_config import path as release_path
import gzip
import json
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime.native.dagger_collect import rewards_fix as bootstrap
RUNTIME_ROOT = bootstrap.ROOT
from runtime.native.dagger_collect.fix_context import restore_context
from runtime.native.dagger_collect.fix_relabel_control import write
from replay_checkpoint import canonical
from runtime.native.dagger_collect.rewards_fix import FixedTeacher
from sim.strategic_tools import dispatch
from strategic_reference_audit import audit
from strategic_revision7_audit import MARKERS
from strategic_tool_trace import ToolTrace
from teacher import current_observation, inference
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
FIX = BASE / 'fix-rewards'

def document_checks(doc):
    _counts, errors = audit(doc, 'corrected')
    texts = [t['text'] for room in doc['rooms'] for t in room['turns']]
    markers = [m for m in (*MARKERS, 'rng_counters', 'run_save', 'next_room_id', 'tok_priv') if any((m in text for text in texts))]
    return ({'references': not errors, 'internal_markers': not markers}, errors, markers)

def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    source = BASE / 'runs' / job['key']
    out = FIX / 'relabeled' / job['key']
    out.mkdir(parents=True, exist_ok=True)
    prior = json.loads((out / 'complete.json').read_text()) if (out / 'complete.json').exists() else {}
    old_points = json.loads((out / 'labels.json').read_text()) if (out / 'labels.json').exists() else []
    repair = '--repair-potions' in sys.argv
    targets = {t['point'] for t in old_points if t.get('reward_relabelled') and t.get('potion_boundary_revision') != 1 and (any((a.get('choice', [None])[0] == 'potion' for a in t.get('source_actions', []))) or str(t.get('error', '')).startswith('ValueError:终态含入口奖品不能解释的药水'))}
    if repair and (not targets):
        return
    if not repair and prior.get('compiler_revision', 0) >= 5 and (prior.get('context_revision', 0) >= 3):
        return
    if old_points and (old_points[0].get('relabel_revision', 0) < 5 or old_points[0].get('context_revision', 0) < 3):
        category = f'relabeled-compiler{old_points[0].get('relabel_revision', 2)}-context{old_points[0].get('context_revision', 1)}'
        archived = FIX / category / job['key']
        archived.parent.mkdir(parents=True, exist_ok=True)
        assert not archived.exists()
        shutil.move(str(out), str(archived))
        out.mkdir(parents=True)
    old_labels = json.loads((source / 'labels.json').read_text())
    with gzip.open(source / 'decisions.jsonl.gz', 'rt') as stream:
        raw_rows = list(map(json.loads, stream))
    assert len(raw_rows) == len(old_labels)
    contexts = []
    last_act = None
    for old, row in zip(old_labels, raw_rows, strict=True):
        contexts.append(last_act)
        count = re.search('已执行: (\\d+)', old.get('model_result', ''))
        if (old.get('model_call') or {}).get('name') == '前往' and count and (int(count[1]) > 0):
            last_act = row['map']['act']
    teacher = FixedTeacher(job, out / 'work')
    labels = []
    existing = out / 'labels.json'
    if existing.exists():
        labels = json.loads(existing.read_text())
    begin = time.time()
    try:
        for old in old_labels if repair else old_labels[len(labels):]:
            if repair and old['point'] not in targets:
                continue
            started = time.monotonic()
            point = old['point']
            with gzip.open(source / 'checkpoints' / f'{point:04d}.json.gz', 'rt') as stream:
                checkpoint = json.load(stream)
            tag = {**old, 'old_label': old.get('label'), 'old_net_equal': old.get('net_equal'), 'old_string_equal': old.get('string_equal'), 'relabel_revision': 5, 'context_revision': 3, 'net_comparable': False}
            teacher.pool[0].step_hook = teacher.pool[1].step_hook = None
            try:
                if old['phase'] in {'rewards', 'card_reward'}:
                    tag['reward_relabelled'] = True
                    tag['label'] = None
                    tag.update(teacher.reward_label(checkpoint, old['native_step']))
                label = tag.get('label')
                if label is None:
                    tag.update(net_equal=None, string_equal=None, usable=False)
                    if repair:
                        labels[point] = tag
                    else:
                        labels.append(tag)
                    write(out / 'labels.json', labels)
                    continue
                previous = source / 'samples' / f'{point:04d}' / 'viewer.json'
                if not previous.exists():
                    raise ValueError('缺少原始逐点公开锚点')
                original = json.loads(previous.read_text())
                old_user = next((t for room in original['rooms'] for t in room['turns'] if t['role'] == 'user'))
                target = teacher.pool[1].restore_into(checkpoint)
                game = teacher.game(target, old['native_step'])
                restore_context(game, old_user['text'], contexts[point])
                tag['initial_visible_page_equal'] = True
                recorder = ToolTrace({**job, 'key': job['key'] + f'-point-{point:04d}'})
                probabilities = []

                def probability(owner, command, records=probabilities):
                    obs, indices = current_observation(owner)
                    greedy, distribution = inference(teacher.net, obs)
                    action = command['action']
                    records.append({'action': action, 'probability': distribution[indices.index(action)] if action in indices else 0.0, 'greedy_action': indices[greedy], 'decision': obs.decision.name})
                target.step_hook = probability
                try:
                    response = recorder.call(game, label['name'], label['arguments'])
                finally:
                    target.step_hook = None
                if response.reason == 'invalid':
                    raise ValueError(response.text())
                doc = recorder.document({'win': None, 'floor': target.last_obs.floor}, complete=True)
                new_user = next((t for room in doc['rooms'] for t in room['turns'] if t['role'] == 'user'))
                new_user.update(old_user)
                doc['meta'].update(original['meta'])
                doc['meta'].update(rewards_compiler_revision=5, context_revision=3, source_native_step=old['native_step'], seed=job['seed'])
                assistant = next((t for room in doc['rooms'] for t in room['turns'] if t['role'] == 'assistant'))
                tag['label'] = json.loads(assistant['text'])
                label = tag['label']
                tag['compiled_probabilities'] = probabilities
                teacher_save = canonical(target.json('strategic_checkpoint'))
                teacher_rng = target.json('dagger_rng')
                teacher_plan = (game.plan, game.walked, game.plan_act)
                owner = teacher.pool[0].restore_into(checkpoint)
                model_game = teacher.game(owner, old['native_step'])
                restore_context(model_game, old_user['text'], contexts[point])
                model = old.get('model_call')
                if model:
                    result = dispatch(model_game, model['name'], model['arguments'])
                    tag['model_replayed_result'] = result.text()
                    tag['model_result_text_equal'] = result.text() == old.get('model_result')
                    pattern = '已执行: (\\d+)'
                    actual = re.search(pattern, old.get('model_result', ''))
                    replayed = re.search(pattern, result.text())
                    tag['model_execution_count_equal'] = not actual or not replayed or actual[1] == replayed[1]
                    if not tag['model_execution_count_equal']:
                        raise ValueError('原模型调用回放执行次数不一致')
                tag['behavior_string_equal'] = json.dumps(model, ensure_ascii=False, sort_keys=True, separators=(',', ':')) == json.dumps(label, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                tag['behavior_net_equal'] = canonical(owner.json('strategic_checkpoint')) == teacher_save and owner.json('dagger_rng') == teacher_rng and ((model_game.plan, model_game.walked, model_game.plan_act) == teacher_plan)
                tag['net_comparable'] = True
                if old.get('behavior_executor') == 'fallback':
                    tag['fallback_call'] = model
                    tag['model_call'] = None
                    tag['net_equal'] = tag['string_equal'] = None
                else:
                    tag['string_equal'] = tag['behavior_string_equal']
                    tag['net_equal'] = tag['behavior_net_equal']
                checks, errors, markers = document_checks(doc)
                tag['checks'] = checks
                tag['reference_errors'] = errors
                tag['internal_markers'] = markers
                tag['usable'] = bool(tag.get('usable')) and all(checks.values())
                for room in doc['rooms']:
                    room.update(usable=tag['usable'], training_usable=tag['usable'], unusable_reasons=[] if tag['usable'] else [tag.get('error') or '数据检查未通过'])
                    for turn in room['turns']:
                        if turn['role'] == 'assistant':
                            turn.update(training_usable=tag['usable'], selected_probabilities=[p['probability'] for p in probabilities], dagger_point=point)
                write(out / 'samples' / f'{point:04d}' / 'viewer.json', doc)
            except Exception as exc:
                tag.update(usable=False, error=type(exc).__name__ + ':' + str(exc), net_equal=None, string_equal=None, fix_traceback=traceback.format_exc())
            tag['relabel_seconds'] = time.monotonic() - started
            if repair:
                labels[point] = tag
            else:
                labels.append(tag)
            write(out / 'labels.json', labels)
            if len(labels) % 10 == 0:
                print(json.dumps({'key': job['key'], 'points': len(labels), 'seconds': time.time() - begin}), flush=True)
        known = ('净奖励执行与原生老师完整存档或随机状态不同', '净工具编译未通过完整存档对拍', '老师未到本幕结尾', '牌面名不在当前可选牌组中', '缺少原始逐点公开锚点')
        unknown = Counter((t['error'].split(':', 1)[0] for t, old in zip(labels, old_labels, strict=True) if t.get('fix_traceback') and t.get('error') != old.get('error') and (not any((k in t.get('error', '') for k in known)))))
        write(out / 'complete.json', {'key': job['key'], 'compiler_revision': 5, 'context_revision': 3, 'points': len(labels), 'rewards': sum((t.get('reward_relabelled', False) for t in labels)), 'usable': sum((t['usable'] for t in labels)), 'potion_repair_finished': repair or prior.get('potion_repair_finished', False), 'unknown_errors': dict(unknown), 'model_result_text_mismatches': sum((t.get('model_result_text_equal') is False for t in labels)), 'seconds': time.time() - begin})
    finally:
        teacher.close()
if __name__ == '__main__':
    main()
