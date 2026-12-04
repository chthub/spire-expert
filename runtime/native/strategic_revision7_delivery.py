"""组装五个公开JSON与最新界面样例；保留实际执行原文。"""

from release_config import path as release_path
import json
import shutil
import subprocess
import sys
from pathlib import Path

from strategic_json_host import W
from strategic_reference_audit import audit
from strategic_tool_delivery import CATEGORIES, REQUESTED

ROOT = release_path('STRATEGIC_REVISION7_DELIVERY_LOCAL_LOCAL_STRATEGIC_REVISION7_FULL150', 'local/local-strategic-revision7-full150')
REVIEW = release_path('STRATEGIC_REVISION7_DELIVERY_LOCAL_LOCAL_STRATEGIC_REVISION7_NEW40_V4', 'local/local-strategic-revision7-new40-v4')
EXTRA = release_path('STRATEGIC_REVISION7_DELIVERY_LOCAL_LOCAL_STRATEGIC_REVISION7_EXTRA', 'local/local-strategic-revision7-extra')
STAGE = release_path('STRATEGIC_REVISION7_DELIVERY_LOCAL_LOCAL_STRATEGIC_REVISION7_DELIVERY', 'local/local-strategic-revision7-delivery')
OUT = W / 'out/strategic-pages/revision7'
CHECKS = release_path('STRATEGIC_REVISION7_DELIVERY_LOCAL_LOCAL_STRATEGIC_REVISION7_CHECKS', 'local/local-strategic-revision7-checks')


def main():
    subprocess.run([sys.executable, str(W / 'ours/strategic_tool_delivery.py'), str(ROOT), str(STAGE), '--extra', str(EXTRA)], check=True)
    samples = json.loads((STAGE / 'samples.json').read_text())
    for category in CATEGORIES:
        assert len(samples['categories'][category]) == 3, category
    assert len(samples['events']) == 10
    reviews = [json.loads(path.read_text()) for path in sorted(REVIEW.glob('review-*/viewer.json'))]
    assert len(reviews) == 40 and all(viewer['meta']['complete'] for viewer in reviews)
    sacrifice = []
    for viewer in reviews:
        for room in viewer['rooms']:
            if room['usable'] and any(turn['role'] == 'user' and '献祭本次卡牌奖励' in turn['text'] for turn in room['turns']):
                sacrifice.append({'meta': viewer['meta'], 'rooms': [room]})
    assert len(sacrifice) >= 3
    samples['categories']['SACRIFICE_REWARD'] = sacrifice[:3]
    (STAGE / 'samples.json').write_text(json.dumps(samples, ensure_ascii=False, indent=2) + '\n')
    for character in ('Ironclad', 'Necrobinder'):
        candidates = [viewer for viewer in reviews if viewer['meta']['character'] == character and viewer['meta']['outcome'] == 'win']
        assert candidates
        selected = min(candidates, key=lambda viewer: viewer['meta']['key'])
        (STAGE / (selected['meta']['key'] + '.json')).write_text(json.dumps(selected, ensure_ascii=False, indent=2) + '\n')
    files = [STAGE / (key + '.json') for key in REQUESTED] + [STAGE / 'samples.json'] + sorted(STAGE.glob('review-*.json'))
    assert len(files) == 5
    for key in REQUESTED:
        old = json.loads((W / 'out/strategic-pages/revision6/viewer' / (key + '.json')).read_text())
        new = json.loads((STAGE / (key + '.json')).read_text())
        assert old['meta'] == new['meta']
    public_counts = {}
    public_errors = []
    for path in files:
        value = json.loads(path.read_text())
        viewers = [value] if 'rooms' in value else [entry for entries in value['categories'].values() for entry in entries] + value['events']
        for viewer in viewers:
            counts, errors = audit(viewer, str(path))
            for name, count in counts.items():
                public_counts[name] = public_counts.get(name, 0) + count
            public_errors.extend(errors)
    assert not public_errors, public_errors
    target = OUT / 'viewer'
    target.mkdir(parents=True, exist_ok=True)
    allowed = {path.name for path in files}
    assert not ({path.name for path in target.iterdir()} - allowed)
    for path in files:
        shutil.copyfile(path, target / path.name)
    validation = OUT / 'validation'
    validation.mkdir(exist_ok=True)
    report = json.loads((STAGE / 'audit.json').read_text())
    report['review_games'] = 40
    report['sample_counts']['SACRIFICE_REWARD'] = 3
    report['public_files'] = [path.name for path in files]
    report['public_references'] = public_counts
    report['public_reference_errors'] = public_errors
    report['complete'] = not report['partial_games'] and not report['missing_complete_runs'] and not public_errors
    assert report['complete']
    (OUT / 'delivery-audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    shutil.copyfile(STAGE / 'failed-scenes.json', validation / 'failed-scenes150.json')
    lines = ['# 最新局外界面样例', '', '包含18类真实工具对话，每类3例、10个不同事件，以及两个新增角色各一局完整胜局。战后删牌另列公开页面夹具，不计入实打和老师示范。', '', '| 界面类别 | 样例数 | 来源、房间与层数 |', '|---|---|---|']
    for category, entries in samples['categories'].items():
        first = entries[0]
        room = first['rooms'][0]
        lines.append(f'| {category} | {len(entries)} | {first["meta"]["key"]}，{room["room"]}，第{room["floor"]}层 |')
    lines.extend(['', '全部实际user/assistant/tool/auto原文见 `viewer/samples.json` 的同名类别。', '', '## 新增：佩尔之翼的卡牌奖励献祭', ''])
    example = samples['categories']['SACRIFICE_REWARD'][0]['rooms'][0]
    for index, turn in enumerate(example['turns']):
        if turn['role'] == 'user' and '献祭本次卡牌奖励' in turn['text']:
            lines.extend(['```text', *[row['text'] for row in example['turns'][index:index+3]], '```'])
            break
    lines.extend(['', (CHECKS / 'battle-remove-fixture.md').read_text()])
    (OUT / '最新界面样例.md').write_text('\n'.join(lines) + '\n')
    for name in ('invalid-examples.json', 'invalid-examples.md', 'battle-remove-fixture.json', 'battle-remove-fixture.md'):
        shutil.copyfile(CHECKS / name, OUT / name)
    print(json.dumps({'files': report['public_files'], 'public_references': public_counts, 'errors': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
