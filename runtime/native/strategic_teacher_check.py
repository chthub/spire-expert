"""小批/全量检查、房间可用标记与训练侧数据发布；不改变页面文本。"""

from release_config import path as release_path
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.append('local/python')

from strategic_revision7_audit import check_runs, check_source
from strategic_token_report import measure, summarize, tokenizer
from strategic_tool_delivery import room_categories

ROOT = release_path('STRATEGIC_TEACHER_CHECK_LOCAL_LOCAL_STRATEGIC_TEACHER_V1', 'local/local-strategic-teacher-v1')
DATA = release_path('STRATEGIC_TEACHER_CHECK_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')
REFERENCE_A10 = {'DEFECT': 41/50, 'REGENT': 37/50, 'SILENT': 33/50, 'IRONCLAD': 166/300, 'NECROBINDER': 186/300}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def lower_tail(wins, n, probability):
    return sum(math.comb(n, k) * probability**k * (1-probability)**(n-k) for k in range(wins+1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('--stage', choices=['development', 'pilot', 'full'], required=True)
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text())
    stage = ROOT / 'checks' / args.stage
    source = stage / 'source'
    execution = stage / 'execution'
    (source / 'raw').mkdir(parents=True, exist_ok=True)
    execution.mkdir(parents=True, exist_ok=True)
    failures = []
    ready = []
    for job in jobs:
        private = DATA / 'diagnostics' / job['key']
        result_path = private / 'production-result.json'
        if not result_path.exists():
            failures.append({'key': job['key'], 'error': '单局完成文件不存在'})
            continue
        result = json.loads(result_path.read_text())
        if not result.get('native_complete') or not result.get('dialogue_complete'):
            failures.append({'key': job['key'], 'error': result})
            continue
        for link in (source / 'raw' / job['key'], execution / job['key']):
            if not link.exists():
                link.symlink_to(private, target_is_directory=True)
        ready.append(job)
    write(source / 'source150-panel.json', ready)
    report = {'stage': args.stage, 'expected_games': len(jobs), 'complete_games': len(ready), 'failures': failures, 'anomalies': []}
    if args.stage == 'full':
        from strategic_teacher_parallel_check import check_source_parallel
        names = check_source_parallel(source, ready)
    else:
        names = check_source(source)
    import strategic_revision7_native_attributes as native_attributes
    native_attributes.BASES = [source]
    native_attributes.OUT = stage / 'native-attributes.json'
    try:
        native_attributes.main()
    except AssertionError:
        report['anomalies'].append('原生可见数值属性有名称冲突，见native-attributes.json')
    references = check_runs(execution)
    write(stage / 'names.json', names)
    write(stage / 'references.json', references)
    if names['errors']:
        report['anomalies'].append('牌面名称/渲染存在逐条错误，见names.json')
    if references['errors']:
        report['anomalies'].append('引用或内部标记存在逐条错误，见references.json')
    if failures:
        report['anomalies'].append('对局或工具重放未全部完成')
    tok = tokenizer()
    tokens = measure(execution, tok, pattern='*/viewer.json')
    write(stage / 'tokens.json', tokens)
    token_rows = {(row['key'], row['room_index']): row for row in tokens['details']}
    cells = defaultdict(lambda: {'games': 0, 'wins': 0, 'floors': [], 'rooms': 0, 'usable_rooms': 0, 'overlong_rooms': 0, 'terminal': Counter(), 'unusable_reasons': Counter(), 'interfaces': Counter(), 'interface_categories': Counter(), 'teacher_low_probability': defaultdict(Counter)})
    roles = defaultdict(Counter)
    all_long = 0
    attribution = {}
    from strategic_teacher_attribution import audit as attribute_differences
    for job in ready:
        private = DATA / 'diagnostics' / job['key']
        attribution[job['key']] = attribute_differences(private)
        if attribution[job['key']]['unclassified']:
            report['anomalies'].append(f"{job['key']}存在既往未覆盖的终态差异字段或编译失败原因，见attribution.json")
        production = json.loads((private / 'production-result.json').read_text())
        viewer = json.loads((private / 'viewer.json').read_text())
        demonstrations = json.loads((private / 'demonstrations.json').read_text())
        teacher = json.loads((private / 'teacher-actions.json').read_text())
        by_turn = {(row['room_index'], row['turn_index']): row for row in demonstrations}
        cell = cells[f"{job['character']}/A{job['ascension']}"]
        cell['games'] += 1
        cell['wins'] += production['win']
        cell['floors'].append(production['final_floor'])
        role = roles[job['character']]
        for key in ('equal', 'different', 'errors'):
            count = production['terminal'].get(key, 0)
            cell['terminal'][key] += count
            role[key] += count
        for ri, room in enumerate(viewer['rooms']):
            reasons = []
            if not room['usable']:
                reasons.append('终态核验或路线未通过')
            if any(turn.get('page_type') == 'MINIGAME' and '水晶球' in turn['text'] for turn in room['turns']):
                reasons.append('包含水晶球选格')
            length = token_rows[job['key'], ri]
            if length['tokens'] > 4096:
                reasons.append('正文超过4096 token')
                cell['overlong_rooms'] += 1
                all_long += 1
            room.update(training_usable=not reasons, unusable_reasons=reasons, tokens=length['tokens'], reference_template_tokens=length['template_tokens'])
            cell['rooms'] += 1
            cell['usable_rooms'] += not reasons
            cell['unusable_reasons'].update(reasons)
            cell['interface_categories'].update(room_categories(room)[0])
            category = 'UNKNOWN'
            for ti, turn in enumerate(room['turns']):
                if turn['role'] == 'user':
                    category = turn.get('page_type', category)
                    cell['interfaces'][category] += 1
                elif turn['role'] == 'assistant':
                    example = by_turn[ri, ti]
                    example.update(category=category, training_usable=not reasons)
                    if turn['text'] and json.loads(turn['text'])['name'] not in {'查看', '百科'} and not example['teacher_action_ids']:
                        report['anomalies'].append(f"{job['key']}第{ri}房第{ti}轮缺所选动作概率")
                    probabilities = [teacher[index]['probability'] for index in example['teacher_action_ids']]
                    assert probabilities == example['selected_probabilities']
                    cell['teacher_low_probability'][category]['examples'] += 1
                    cell['teacher_low_probability'][category]['below_0.5'] += example['probability_product'] < .5
        target = DATA / 'runs' / job['character'] / f"A{job['ascension']:02}" / job['seed']
        write(target / 'dialogue.json', viewer)
        write(target / 'demonstrations.json', demonstrations)
        write(target / 'result.json', production)
        public_battles = []
        for line in (private / 'battles.jsonl').read_text().splitlines():
            record = json.loads(line)
            public_battles.append({key: value for key, value in record.items() if key in {'kind', 'index', 'character', 'act', 'floor', 'room', 'encounter', 'hp', 'max_hp', 'rounds', 'won', 'timed_out'}})
        write(target / 'battles.json', public_battles)
    total_rooms = tokens['rooms']
    if total_rooms and all_long / total_rooms > .01:
        report['anomalies'].append(f'超长房间{all_long}/{total_rooms}，超过1%')
    for role, terminal in roles.items():
        own_total = sum(terminal.values())
        others = Counter()
        for other, counts in roles.items():
            if other != role:
                others.update(counts)
        rate = terminal['equal'] / own_total if own_total else 0
        other_rate = others['equal'] / sum(others.values()) if others else rate
        if rate < .9 or other_rate - rate > .03:
            report['anomalies'].append(f'{role}终态相等{terminal["equal"]}/{own_total}，其余角色合计{others["equal"]}/{sum(others.values())}')
    for name, cell in cells.items():
        role, _ = name.split('/')
        if args.stage == 'pilot' and lower_tail(cell['wins'], cell['games'], REFERENCE_A10[role]) < .01:
            report['anomalies'].append(f'{name}胜局{cell["wins"]}/{cell["games"]}，明显低于此前A10基线')
    write(stage / 'attribution.json', attribution)
    for cell in cells.values():
        cell['floor_distribution']=summarize(cell['floors'])
    report.update(cells=cells, role_terminal=roles, source_pages=names['counts'], references=references['references'], overlong_rooms=all_long, rooms=total_rooms, checks_passed=not report['anomalies'])
    write(stage / 'summary.json', report)
    write(DATA / 'reports' / args.stage / 'summary.json', report)
    for filename in ('names.json', 'native-attributes.json', 'references.json', 'tokens.json', 'attribution.json'):
        write(DATA / 'reports' / args.stage / filename, json.loads((stage / filename).read_text()))
    print(json.dumps({'stage': args.stage, 'games': len(ready), 'rooms': total_rooms, 'overlong': all_long, 'anomalies': report['anomalies']}, ensure_ascii=False), flush=True)
    assert report['checks_passed'], report['anomalies']


if __name__ == '__main__':
    main()
