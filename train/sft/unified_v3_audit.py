"""第三版逐对隔离、原样样本及训练数据冻结；不启动训练。"""
from release_config import path as release_path
import hashlib
import json
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from train.sft import unified_data as base
from train.sft.combat_27b_data import KNOW, MODEL, PROBE, canonical_question, digest
from train.sft.unified_protocol import held_out, reading_split_key
from train.sft.unified_v3_protocol import DATA, OUT, V2, dump, load

def seed_values(row):
    result = set()
    for container in (row, row.get('metadata', {}), row.get('entry', {})):
        for key in ('seed', 'run_seed', 'world_seed'):
            if container.get(key) is not None:
                result.add(str(container[key]))
        for value in container.get('worlds', []):
            result.add(str(value))
    if not result and isinstance(row.get('id'), str):
        match = re.match('^(\\d+)-', row['id'])
        if match:
            result.add(match[1])
    return result

def domains(rows):
    result = {'seed': set(), 'id': set(), 'question': set(), 'context_question': set(), 'question_template': set(), 'map_id': set()}
    for row in rows:
        result['seed'].update(seed_values(row))
        key = row.get('id', row.get('qid'))
        if key is not None:
            result['id'].add(str(key))
        if row.get('map_id') is not None:
            result['map_id'].add(str(row['map_id']))
        if row.get('question'):
            if 'map_id' in row and 'messages' in row:
                cutoff = min(row.get('supervise', [len(row['messages'])]))
                prompt = {'messages': row['messages'][:cutoff], 'tools': row.get('tools', [])}
                text = canonical_question(json.dumps(prompt, ensure_ascii=False, sort_keys=True))
                result['context_question'].add(hashlib.sha256(text.encode()).hexdigest())
                result['question_template'].add(canonical_question(row['question']))
            else:
                result['question'].add(canonical_question(row['question']))
        elif row.get('prompt') and isinstance(row['prompt'], list):
            users = [m.get('content', '') for m in row['prompt'] if m.get('role') == 'user']
            if users:
                result['question'].add(canonical_question(users[-1]))
    return result

def evaluation_sets():
    targets = list(base.lines(V2 / 'eval-targets.jsonl'))
    teacher = []
    for row in targets:
        if row['task'] == 'teacher':
            match = re.search('/runs/[^/]+/[^/]+/([^/]+)/', row['id'])
            if match:
                teacher.append({'id': row['id'], 'seed': match[1]})
            else:
                raise ValueError('留出示范ID缺少原始种子')
    exams = [r for file in ('page_exam.jsonl', 'map_exam.jsonl') for r in base.lines(base.READING / file)]
    excluded = load(base.TEACHER / 'exclusions.json')['excluded_seeds']
    combat_manifest = load(Path('data/combat_tools/v1/sources.json'))
    blocked = {str(i) for i in range(20)} | {'913', '914'}
    blocked.update((str(seed) for _, seed in combat_manifest['exclusion']['excluded']))
    for name in ('encounters/rl-split/validation-v1.json', 'encounters/event-pool/validation-v1.json'):
        for row in load(PROBE / name)['entries']:
            blocked.add(str(row['run_seed']))
            blocked.update((str(v) for v in row['worlds']))
    result = {'整局600': domains(load(V2 / 'live-jobs.json')), '留出示范21488': domains(teacher), '读页读图考试': domains(exams), '局内300': domains(load(V2 / 'combat-300.json')), '保留种子和局内exclusions': domains([{'seed': s} for s in blocked]), '局外exclusions': domains([{'seed': s} for s in excluded])}
    for name, path in [('真标准题', Path(str(release_path('DATA_ROOT', 'data') / 'eval/gold_v1/draft.jsonl'))), ('稳健性', KNOW.parent / 'robust_v1/exam.jsonl'), ('通用回归', Path(str(release_path('DATA_ROOT', 'data') / 'eval/general_regression_v1/questions.jsonl')))]:
        result[name] = domains(base.lines(path))
    result['规则知识考试'] = domains([{'id': r['id'], 'question': next((m['content'] for m in reversed(r['messages']) if m['role'] == 'user'))} for r in targets if r['task'] == 'knowledge'])
    return result

def mask_segments(vec):
    mask = np.asarray(vec['completion_mask'], dtype=np.uint8)
    parts = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        if start is not None and (not value or i == len(mask) - 1):
            end = i if not value else i + 1
            parts.append((start, end))
            start = None
    return parts

def sample_rows(raw, vectors):
    base.init()
    tk = base._tokenizer
    assert tk is not None
    rng = random.Random(20261202)
    manifest = []
    for source, rows in raw.items():
        groups = defaultdict(dict)
        for i, row in enumerate(rows):
            group = str(row.get('subtype') or row.get('category') or row.get('kind') or '全部')
            groups[group].setdefault(row['id'], i)
        for group, by_id in sorted(groups.items()):
            candidates = list(by_id.values())
            chosen = rng.sample(candidates, min(3, len(candidates)))
            for ordinal, i in enumerate(chosen, 1):
                row = rows[i]
                vec = vectors[source][i]
                ids = np.asarray(vec['input_ids']).tolist()
                spans = mask_segments(vec)
                text = tk.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if not isinstance(text, str):
                    raise TypeError('样本必须解码为单条字符串')
                page = text.rsplit('<|im_start|>user\n', 1)[-1].split('<|im_end|>', 1)[0]
                messages = row.get('messages', row.get('prompt', []) + row.get('completion', []))
                calls = [m.get('tool_calls', m.get('content')) for m in messages if m.get('role') == 'assistant']
                snippet = {'source': source, 'category': group, 'id': row['id'], 'selected_training_index': i, 'input_tokens': len(ids), 'supervised_tokens': int(np.sum(vec['completion_mask'][1:])), 'supervised_calls_or_answers': calls, 'messages': messages, 'tools': row.get('tools', []), 'mask_segments': [{'start': a, 'stop_exclusive': b, 'token_ids': ids[a:b], 'text': tk.decode(ids[a:b], skip_special_tokens=False, clean_up_tokenization_spaces=False)} for a, b in spans]}
                slug = hashlib.sha256((source + '\n' + group).encode()).hexdigest()[:12]
                folder = OUT / 'samples' / source.replace('/', '_') / slug
                folder.mkdir(parents=True, exist_ok=True)
                prefix = folder / f'{ordinal:02d}'
                dump(prefix.with_suffix('.json'), snippet)
                prefix.with_suffix('.last-page.txt').write_text(page)
                prefix.with_suffix('.encoded.txt').write_text(text)
                manifest.append({'source': source, 'category': group, 'id': row['id'], 'sample': str(prefix.with_suffix('.json').relative_to(OUT)), 'available_unique': len(candidates), 'selected_count': len(chosen)})
    dump(OUT / 'samples/index.json', manifest)
    return manifest

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if (DATA / 'DATA-FROZEN').exists():
        raise FileExistsError('数据已冻结，不原地改')
    with (DATA / 'raw.pkl').open('rb') as f:
        raw = pickle.load(f)
    with (DATA / 'features.pkl').open('rb') as f:
        vectors, _pad = pickle.load(f)
    sets = evaluation_sets()
    matrix = []
    bad = []
    template_reuse = []
    sources = {n: domains(rows) for n, rows in raw.items()}
    sources['纠偏原始2000种子'] = domains(load(DATA / 'inputs/dagger-jobs.json'))
    for source, keys in sources.items():
        for name, evaluation in sets.items():
            templates = keys['question_template'] & evaluation['question_template']
            if templates:
                template_reuse.append({'source': source, 'evaluation': name, 'training_templates': len(keys['question_template']), 'evaluation_templates': len(evaluation['question_template']), 'shared_templates': len(templates), 'rule': '按完整输入／ID／种子／地图ID判题，裸问句模板复用仅作诊断'})
            for kind in ('seed', 'id', 'question', 'context_question', 'map_id'):
                overlap = keys[kind] & evaluation[kind]
                row = {'source': source, 'evaluation': name, 'key_type': kind, 'train_keys': len(keys[kind]), 'evaluation_keys': len(evaluation[kind]), 'intersection': len(overlap), 'applicable': bool(keys[kind] and evaluation[kind]), 'examples': sorted(overlap)[:10]}
                matrix.append(row)
                if overlap:
                    bad.append(row)
    sha_counts = {}
    for source, rows in raw.items():
        if source in ('纠偏', '老师示范', '读图', '局外读页'):
            count = 0
            for row in rows:
                key = reading_split_key(row) if source in ('读图', '局外读页') else row['seed']
                count += held_out(key)
                if row.get('split') != 'train':
                    raise ValueError('训练行混入考试切分')
            sha_counts[source] = count
    if bad or any(sha_counts.values()):
        dump(OUT / 'isolation-failure.json', {'intersections': bad, 'sha_holdout': sha_counts})
        raise ValueError('隔离交集非零，停止，不自动删纠偏片段')
    dump(OUT / 'isolation.json', {'status': 'verified', 'matrix': matrix, 'sha_holdout_counts': sha_counts, 'question_template_reuse_diagnostic': template_reuse, 'dagger_original_games': 2000, 'seed_identity': '按游戏实际输入的原始字符串比较，不去掉R800_前缀；ID、规范题干及地图ID另行核对', 'non_applicable': '双方任一没有该类键时applicable=false，不伪称完成该类匹配'})
    samples = sample_rows(raw, vectors)
    dump(DATA / 'inputs/encoding-environment.json', {'tokenizer_sha256': {name: digest(MODEL / name) for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja')}, 'base_config_sha256': digest(MODEL / 'config.json'), 'feature_code_sha256': digest(Path('train/sft/combat_tools_train.py')), 'collator_code_sha256': digest(Path('train/sft/knowledge_fast.py'))})
    planned = load(DATA / 'planned.json')
    if digest(DATA / 'features.pkl') != planned['features_sha256']:
        raise ValueError('组批后特征变化')
    initial = load(DATA / 'initial.json')
    if initial['adapter_sha256'] != '6b7a0fc3b6363561022379fd92191a7d79129253cb91f7eb93705504cc514108':
        raise ValueError('第三版起点不是第二版末步')
    files = {str(p.relative_to(DATA)): digest(p) for p in sorted(DATA.rglob('*')) if p.is_file() and (not p.name.endswith('.partial'))}
    dump(DATA / 'manifest.json', {'version': 3, 'phase': 'A', 'files_sha256': files, 'planned': planned, 'sample_rows': len(samples), 'initial': initial, 'training_authorized': False})
    marker = hashlib.sha256((DATA / 'manifest.json').read_bytes()).hexdigest()
    (DATA / 'DATA-FROZEN').write_text(marker + '\n')
    dump(OUT / 'frozen.json', {'data': str(DATA), 'manifest_sha256': marker, 'features_sha256': planned['features_sha256'], 'plan_sha256': planned['plan_sha256'], 'updates': planned['updates'], 'formal_training_started': False})
    print(json.dumps({'stage': 'frozen', 'manifest_sha256': marker, 'samples': len(samples), 'overlap_rows': len(matrix)}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
