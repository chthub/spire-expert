"""对已完成结果取固定快照，生成中期胜率和分歧统计。"""
from release_config import path as release_path
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))

def ratio(n, d):
    return f'{n}/{d}（{100 * n / d:.2f}%）' if d else '0/0（无样本）'

def main():
    paths = sorted((BASE / 'runs').glob('*/result.json'))
    results = [json.loads(p.read_text()) for p in paths]
    prior = defaultdict(lambda: [0, 0, 0])
    phases = defaultdict(lambda: [0, 0, 0])
    bins = defaultdict(lambda: [0, 0, 0])
    excluded = 0
    for path in paths:
        for tag in json.loads(path.with_name('labels.json').read_text()):
            if tag.get('net_equal') is None or tag.get('behavior_executor', 'model') != 'model':
                excluded += 1
                continue
            distance = tag['steps_since_first_divergence']
            bucket = '未分歧' if not tag['prior_divergence'] else '1–5' if distance <= 5 else '6–20' if distance <= 20 else '21–50' if distance <= 50 else '>50'
            for row in [bins[bucket], phases[tag['phase']], prior['分歧后' if tag['prior_divergence'] else '分歧前']]:
                row[0] += int(tag['net_equal'])
                row[1] += int(tag['string_equal'])
                row[2] += 1
    wins = sum((r['win'] for r in results))
    lines = [f'已完成{len(results)}/2000局；模型整局胜率{ratio(wins, len(results))}。', '# 第二版模型纠偏采集中期统计', '', f'快照时间：{datetime.now().isoformat(timespec='seconds')}。', '本表包含快照时已完成对局，未完成对局不入统计。角色完成数：' + '、'.join((f'{ {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手', 'IRONCLAD': '铁甲战士', 'NECROBINDER': '亡灵契约师'}[k]} {v}局' for k, v in Counter((r['character'] for r in results)).items())) + '。', '一致率按模型工具调用统计：净结果比较完整存档、全局随机状态及路线计划；调用比较工具名和参数JSON。首次不同的当前点仍归未分歧，下一点为分歧后第1步。', f'没有可执行老师标签或由兜底执行的{excluded}个点不计一致率分母。', '', '## 按进阶胜率', '', '|进阶|获胜/完成局数|', '|---:|---|']
    for asc in range(11):
        group = [r for r in results if r['ascension'] == asc]
        lines.append(f'|{asc}|{ratio(sum((r['win'] for r in group)), len(group))}|')
    for title, table, keys in [('首次分歧之前与之后', prior, ['分歧前', '分歧后']), ('分歧后步数', bins, ['未分歧', '1–5', '6–20', '21–50', '>50']), ('界面类别', phases, sorted(phases))]:
        lines.extend(['', '## ' + title, '', '|类别|净结果一致|调用一致|', '|---|---|---|'])
        for key in keys:
            n, s, d = table[key]
            lines.append(f'|{key}|{ratio(n, d)}|{ratio(s, d)}|')
    Path(str(release_path('DAGGER_REPORTS', 'outputs/dagger-reports') / 'DAGGER_V2MODEL_interim.md')).write_text('\n'.join(lines) + '\n')
    from runtime.native.dagger_collect.batch import write
    write(BASE / 'interim.json', {'games': len(results), 'wins': wins, 'keys': [r['key'] for r in results], 'prior': dict(prior), 'bins': dict(bins), 'phases': dict(phases), 'excluded': excluded})
if __name__ == '__main__':
    main()
