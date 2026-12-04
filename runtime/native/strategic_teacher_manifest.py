"""五角色训练命名空间种子、完整公开种子排除清单与200局小批。"""

from release_config import path as release_path
import hashlib
import json
from pathlib import Path

W = Path(__file__).resolve().parents[1]
DATA = release_path('STRATEGIC_TEACHER_MANIFEST_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')
LOCAL = release_path('STRATEGIC_TEACHER_MANIFEST_LOCAL_LOCAL_STRATEGIC_TEACHER_V1', 'local/local-strategic-teacher-v1')
ROLES = ('DEFECT', 'REGENT', 'SILENT', 'IRONCLAD', 'NECROBINDER')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    assert not DATA.exists(), '新数据版本已存在，禁止原地重新生成清单'
    exclusions = {str(number) for number in range(20)} | {'913', '914'}
    sources = []
    for tree in (W / 'upstream', W.parent / 'alphadefect-xver/upstream'):
        for path in sorted((tree / 'seeds').glob('*.json')):
            blob = json.loads(path.read_text())
            values = {str(value) for key in ('seeds', 'eval') for value in blob.get(key, [])}
            exclusions.update(values)
            sources.append({'path': str(path), 'count': len(values), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'rule': '整张公开种子表排除'})
    mixed = W.parent / 'hybrid-policy/out/entries.json'
    values = {row['seed'] for row in json.loads(mixed.read_text())}
    exclusions.update(values)
    sources.append({'path': str(mixed), 'count': len(values), 'rule': '三个原生角色各100局'})
    for role in ('IRONCLAD', 'NECROBINDER'):
        for path in sorted((W.parent / 'alphadefect-xver/out/eval' / role).glob('runs_s*.jsonl')):
            values = {json.loads(line)['seed'] for line in path.read_text().splitlines()}
            exclusions.update(values)
            sources.append({'path': str(path), 'count': len(values), 'rule': '铁甲/亡灵公开本机评测'})
    jobs = []
    for rank, role in enumerate(ROLES, start=800):
        for ascension in range(11):
            for index in range(150):
                seed = f'R{rank}_{100000 + ascension * 150 + index}'
                assert seed not in exclusions
                jobs.append({'key': f'train-{role}-A{ascension:02}-{seed}', 'character': role, 'ascension': ascension, 'seed': seed, 'profile': 'xver' if role in {'IRONCLAD', 'NECROBINDER'} else 'native', 'loop_cut': role in {'IRONCLAD', 'NECROBINDER'}, 'stall_turns': 20 if role in {'IRONCLAD', 'NECROBINDER'} else 0})
    pilot = []
    for role in ROLES:
        for ascension, count in ((0, 14), (5, 13), (10, 13)):
            pilot.extend([job for job in jobs if job['character'] == role and job['ascension'] == ascension][:count])
    assert len(jobs) == len({job['seed'] for job in jobs}) == 8250
    assert len(pilot) == 200
    metadata = {'schema': 'strategic_teacher_v1', 'status': 'pilot_running', 'production_approved': True, 'seed_namespace': '训练使用R<actor>_<integer>；每角色独立actor800–804，整数100000起；所有公开种子池、评测结果及保留种子逐项排除', 'seed_reference': str(W / 'upstream/seeds/README.md') + ':17', 'roles': ROLES, 'ascensions': list(range(11)), 'per_cell': 150, 'expected_games': 8250, 'pilot_games': 200, 'pilot_included_in_full': True, 'room_token_limit': 4096, 'token_counting': 'Qwen3.8-27B，全部user/assistant/tool/auto原文换行连接，不含未定system；现有模板长度另报', 'page_format': 'revision7，仅牌组变化箭头、两种非法返回结构统一', 'reading_generator_cooperation': 'datagen/strategic_reading仅由另一执行者新增，本管线不修改该目录'}
    for base in (LOCAL, DATA):
        save(base / 'manifest.json', metadata)
        save(base / 'jobs.json', jobs)
        save(base / 'pilot-jobs.json', pilot)
        save(base / 'exclusions.json', {'sources': sources, 'excluded_seeds': sorted(exclusions), 'excluded_count': len(exclusions)})
    print(json.dumps({'jobs': len(jobs), 'pilot': len(pilot), 'excluded_seeds': len(exclusions)}))


if __name__ == '__main__':
    main()
