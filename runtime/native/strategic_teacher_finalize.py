"""在8250局完成且检查通过后导出六个浏览JSON及最终汇总。"""
import json
import sys
from collections import defaultdict

sys.path.append('local/python')

from strategic_json_host import W
from strategic_reference_audit import audit
from strategic_teacher_check import DATA, write
from strategic_tool_delivery import CATEGORIES, room_categories

OUT = W / 'out/strategic-pages/revision8'
NAMES = {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手', 'IRONCLAD': '铁甲战士', 'NECROBINDER': '亡灵契约师'}


def main():
    report = json.loads((DATA / 'reports/full/summary.json').read_text())
    assert report['checks_passed'] and report['complete_games'] == 8250
    assert len(report['cells']) == 55 and all(cell['games'] == 150 for cell in report['cells'].values())
    jobs = json.loads((DATA / 'jobs.json').read_text())
    assert len(jobs) == 8250
    sample_rows = defaultdict(list)
    events = {}
    chosen = {}
    role_totals = defaultdict(lambda: {'games': 0, 'wins': 0, 'rooms': 0, 'usable_rooms': 0, 'overlong_rooms': 0})
    for job in jobs:
        path = DATA / 'runs' / job['character'] / f"A{job['ascension']:02}" / job['seed'] / 'dialogue.json'
        viewer = json.loads(path.read_text())
        assert viewer['meta']['complete']
        role = job['character']
        counts = role_totals[role]
        counts['games'] += 1
        counts['wins'] += viewer['meta']['outcome'] == 'win'
        if job['ascension'] == 10 and role not in chosen:
            chosen[role] = viewer
        for room in viewer['rooms']:
            counts['rooms'] += 1
            counts['usable_rooms'] += room['training_usable']
            counts['overlong_rooms'] += room['tokens'] > 4096
            if not room['usable']:
                continue
            types, titles = room_categories(room)
            if any('献祭本次卡牌奖励' in turn['text'] for turn in room['turns'] if turn['role'] == 'user'):
                types.add('SACRIFICE_REWARD')
            entry = {'meta': viewer['meta'], 'rooms': [room]}
            for kind in types:
                if len(sample_rows[kind]) < 3:
                    sample_rows[kind].append(entry)
            for title in titles:
                if len(events) < 10:
                    events.setdefault(title, {'name': title, **entry})
    assert all(role_totals[role]['games'] == 1650 for role in NAMES)
    viewer_dir = OUT / 'viewer'
    viewer_dir.mkdir(parents=True, exist_ok=True)
    for role, viewer in chosen.items():
        write(viewer_dir / (role + '.json'), viewer)
    samples = {'categories': {kind: sample_rows[kind] for kind in (*CATEGORIES, 'SACRIFICE_REWARD')}, 'events': list(events.values())}
    write(viewer_dir / 'samples.json', samples)
    assert len(list(viewer_dir.iterdir())) == 6
    references = 0
    for value in [*chosen.values(), *[entry for rows in samples['categories'].values() for entry in rows], *samples['events']]:
        count, errors = audit(value, 'revision8-delivery')
        assert not errors, errors
        references += count['references']
    write(OUT / 'delivery-audit.json', {'files': sorted(path.name for path in viewer_dir.iterdir()), 'references': references, 'reference_errors': [], 'roles': role_totals, 'sample_counts': {key: len(value) for key, value in samples['categories'].items()}})
    lines = ['# 局外老师数据 strategic_teacher_v1（revision8）', '', '包含五角色、进阶0–10、每格150局，共8,250局；200局小批包含在全量配额内，胜负均保留。', '', '| 角色 | 胜局/局数 | 可用/全部房间 | 正文超过4096房间/全部房间 |', '|---|---|---|---|']
    for role, name in NAMES.items():
        row = role_totals[role]
        lines.append(f'| {name} | {row["wins"]}/{row["games"]} | {row["usable_rooms"]}/{row["rooms"]} | {row["overlong_rooms"]}/{row["rooms"]} |')
    lines.extend(['', '## 两处一致性', '', '牌组替换统一用箭头，含升级、附魔和变化；纯新增/移除保留原词。未知工具名和参数格式错误均为变化.错误结构。其他页面及工具文本沿用已批准revision7。', '', '## 全量检查与字段', '', f'引用：{report["references"]["resolved"]}/{report["references"]["references"]}。逐条检查、各角色进阶胜负和终层、房间可用原因、界面数量、token分布和类别低概率统计见数据目录reports/full。', '', '对话仅user/assistant/tool/auto，不定训练system。原生轨迹、随机状态和完整检查点仅在diagnostics；每个实际工具原生动作重新计算老师所选概率和价值，合并调用保留逐步概率及连乘。', '', '房间未通过严格核验、包含水晶球选格或正文超过4096 token则不可用，原因逐房保存；超长商店不改格式。', '', f'数据入口：{DATA}/README.md。公开浏览：out/strategic-pages/revision8/viewer/，五角色完整对局与samples.json。'])
    (W / 'STRATEGIC_PAGES.md').write_text('\n'.join(lines) + '\n')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    manifest.update(status='complete', training_ready=True, completed_games=8250, role_totals=role_totals)
    write(DATA / 'manifest.json', manifest)
    readme=DATA/'README.md'
    text=readme.read_text()
    boundary=text.index('## 目录')
    summary='\n'.join(lines[:lines.index('## 两处一致性')])
    text='# strategic_teacher_v1\n\n包含五角色、进阶0–10各150局，共8,250局；同200小批已计入配额，胜负均保留。全量三检查通过，training_ready=true。\n\n'+summary+'\n'+text[boundary:]
    readme.write_text(text)
    print('8250局及最终公开浏览导出完成')


if __name__ == '__main__':
    main()
