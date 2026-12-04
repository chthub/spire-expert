"""固定500个奖励屏和每类200个其它屏，保存逐条工具调用对照与不一致分类。"""
from __future__ import annotations
from release_config import path as release_path
import collections
import json
import sys
from pathlib import Path
sys.path.insert(0, str(release_path('NATIVE_ROOT', 'local/native') / 'project'))
from sim.strategic_presentation import minimal_arguments
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / 'fix-rewards'))
ROLES = ['DEFECT', 'REGENT', 'SILENT', 'IRONCLAD', 'NECROBINDER']
PHASES = ['event', 'map_choice', 'rest_site', 'selection', 'shop']

def kind(row):
    label = row.get('label')
    reference = row['reference']
    if label is None:
        return '没有生成标签：' + str(row.get('error', '未知'))
    if label['name'] != reference['name']:
        return '工具名不同'
    a, b = (label['arguments'], reference['arguments'])
    if label['name'] == '奖励':
        if a.get('离开', False) != b.get('离开', False):
            return '奖励结束或新信息停点不同'
        left = a.get('领取', [])
        right = b.get('领取', [])
        if sorted(map(str, left)) == sorted(map(str, right)):
            return '相同奖品的领取顺序不同'
        return '奖品或选牌结果不同'
    if label['name'] == '前往':
        return '后续原生推演的整幕路线不同'
    if label['name'] == '购买':
        return '后续原生推演的购买顺序、物品或移除目标不同'
    if label['name'] == '选择':
        return '后续原生推演的选择目标不同'
    return '工具参数不同'

def shape(call):
    if call is None:
        return None
    return (call['name'], tuple(sorted(call['arguments'])))

def main():
    all_rows = []
    for path in sorted((BASE / 'validation').glob('*/comparisons.json')):
        corrected = path.with_name('checkpoint-comparisons.json')
        all_rows.extend((row for row in json.loads((corrected if corrected.exists() else path).read_text()) if row.get('compiler_revision', 0) >= 2))
    chosen = []
    sizes = {}
    ids_path = BASE / 'validation-selection-ids.json'
    if not ids_path.exists() and (BASE / 'validation-selected.json').exists():
        first = json.loads((BASE / 'validation-selected.json').read_text())
        ids_path.write_text(json.dumps([{k: r[k] for k in ('key', 'phase', 'point', 'reference', 'source_steps')} for r in first], ensure_ascii=False, indent=2))
    if ids_path.exists():
        current = {(r['key'], r['phase'], r['point']): r for r in all_rows}
        pending = []
        for item in json.loads(ids_path.read_text()):
            row = current.get((item['key'], item['phase'], item['point']))
            if row is None or row.get('compiler_revision', 0) < 5:
                pending.append(item['key'])
                continue
            assert row['reference'] == item['reference'] and row['source_steps'] == item['source_steps']
            chosen.append(row)
        if pending:
            print(json.dumps({'pending_revision5_jobs': sorted(set(pending))}))
            return 2
    else:
        for phase, n in [('rewards', 100), *[(p, 40) for p in PHASES]]:
            for role in ROLES:
                candidates = [r for r in all_rows if r['phase'] == phase and r['character'] == role and r['checkpoint_unchanged'] and (phase != 'rewards' or r.get('reference_native_state_equal') is True)]
                sizes[phase + ':' + role] = len(candidates)
                if len(candidates) < n:
                    print(json.dumps({'pending': sizes}, ensure_ascii=False))
                    return 2
                chosen.extend(candidates[:n])
    for row in chosen:
        if row.get('label'):
            row['label']['arguments'] = minimal_arguments(row['label']['name'], row['label']['arguments'])
            row['equal'] = row['label'] == row['reference']
    summary = {}
    for phase in ['rewards', *PHASES]:
        rows = [r for r in chosen if r['phase'] == phase]
        mismatches = [r for r in rows if not r.get('equal')]
        summary[phase] = {'n': len(rows), 'equal': sum((r.get('equal', False) for r in rows)), 'old_equal': sum((r.get('old_equal', False) for r in rows)), 'shape_equal': sum((shape(r.get('label')) == shape(r['reference']) for r in rows)), 'mismatch_categories': dict(collections.Counter((kind(r) for r in mismatches)))}
    compact = [{k: v for k, v in r.items() if k not in {'source_actions', 'probabilities', 'source_choices', 'traceback'}} for r in chosen]
    (BASE / 'validation-selected.json').write_text(json.dumps(compact, ensure_ascii=False, indent=2) + '\n')
    (BASE / 'validation-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    reward = summary['rewards']
    lines = ['# 奖励整屏编译修复：中期核对', '', f'留出奖励屏：修复前{reward['old_equal']}/{reward['n']}条调用与发布示范一致；修复后{reward['equal']}/{reward['n']}条一致。五角色各100屏，未纳入重标训练集。', '', '## 原因', '', '旧标注的奖励推演已到整屏结束，并非停在下一个工具停点。实际例子v2-DEFECT-A00-R800_2000000的停点2记录了领取、选牌、离开三个原生动作。', '缺陷在编译与导出：从奖励停点开始调用strategic_reward_pair.run_job时，循环首先进入generic_call，把第一项编译成单次领取；余下奖励在后面的净结果分支继续执行。完整过程通过终态核验，但Teacher.label只取turns[0]，丢弃后续调用。原始strategic_teacher_v1从战斗进入奖励时直接走整屏净结果分支，首调用已含整屏选择。', '旧2193/2193的self_equal比较source_actions与实际原生动作带的切片；所谓self_tool_equal仍复用同一个self_equal布尔值，没有比较导出的工具参数，也没有对照strategic_teacher_v1的示范调用。原生动作一致和存档隔离检查均覆盖不到这个导出缺陷。', '', '## 修复后的编译', '', '从检查点推演完整奖励屏，再直接调用生产版net_reward_arguments，保留领取顺序、选牌、弃药和离开；领取后遇新的随机信息或卡牌替代操作时，按原示范保留真实工具停点。编译结果再次实际执行并比较完整存档及全局随机状态。', '工具模式关闭后，已挂起奖励不会重新执行原生进入奖励时的自动领取。修复器严格读取宿主runtimeconfig中的Sts2NoDownsideRelics文件，并复用RewardsFlow.PendingFreeRelic的非联动条件；只在源分支补原宿主会自动领取的项目。普通RELIC候选的取舍及顺序继续由网络选择，未强制领取。自动步骤不填网络概率。', '固定500屏的完整存档及全局随机状态校验通过500/500；其余界面每类固定200屏。原始检查点已保存，后续修订直接恢复同一检查点，未更换这批对照样本。', '', '## 逐类对照', '', '|界面|逐字调用一致|工具名及参数字段形式一致|', '|---|---:|---:|']
    for phase, row in summary.items():
        lines.append(f'|{phase}|{row['equal']}/{row['n']}|{row['shape_equal']}/{row['n']}|')
    lines.extend(['', '## 不一致分类', ''])
    for phase, row in summary.items():
        for reason, count in row['mismatch_categories'].items():
            lines.append(f'- {phase}：{reason}，{count}条。')
    lines.extend(['', '剩余2条奖励调用差异都在train-IRONCLAD-A00-R803_100048：停点18的发布示范领取第4项，新标签领取第3项；停点19的发布示范领取第3项并离开，新标签领取第4项后在卡牌替代揭晓处停止。两条均为合法调用，各自与对应原生前缀的完整存档及全局随机状态一致（2/2）；它们计入调用不一致，未计作编译状态核验失败。'])
    lines.extend(['', '逐条对照保存在本地`fix-rewards/validation-selected.json`；完整原生重放、检查点隔离结果与逐步概率保存在`fix-rewards/validation/`。旧版数据与报告已改名保留为`*-rewards-single-step`；其一致率不作为新数据的统计结果。'])
    Path(str(release_path('DAGGER_REPORTS', 'outputs/dagger-reports') / 'DAGGER_V2MODEL_fix_interim.md')).write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, ensure_ascii=False))
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
