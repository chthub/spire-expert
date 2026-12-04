"""阶段A验收：六项齐全、共享SHA读回、无正式训练、给出阶段B命令后停下。"""
from release_config import path as release_path
import json
import math
import shutil
import statistics
from pathlib import Path
from train.sft.combat_27b_data import digest
from train.sft.unified_v2_report import five_text, table
from train.sft.unified_v3_protocol import DATA, OUT, ROOT, dump, load

def complete_funnel(rows):
    """统一各阶段类别，未留下片段的类别显式写0。"""
    sources = {}
    by_key = {}
    for row in rows:
        source = sources.setdefault(row['source'], {'stages': {}, 'categories': set()})
        source['stages'][row['stage']] = True
        source['categories'].add(row['category'])
        by_key[row['source'], row['stage'], row['category']] = row
    return [by_key.get((name, stage, category), {'source': name, 'stage': stage, 'category': category, 'rows': 0, 'tokens': 0}) for name, value in sources.items() for stage in value['stages'] for category in sorted(value['categories'])]

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    plan = load(DATA / 'planned.json')
    manifest = load(DATA / 'manifest.json')
    smoke = load(OUT / 'smoke/done.json')
    isolation = load(OUT / 'isolation.json')
    frozen = (DATA / 'DATA-FROZEN').read_text().strip()
    if digest(DATA / 'manifest.json') != frozen:
        raise ValueError('冻结manifest变化')
    if smoke['updates'] != 20 or smoke['saved_weights'] != 0 or smoke['manifest_sha256'] != frozen:
        raise ValueError('冒烟未按本次冻结数据完成')
    if any((n <= 0 for n in smoke['source_supervised_tokens'].values())):
        raise ValueError('冒烟来源监督为空')
    curves = [json.loads(line) for line in (OUT / 'smoke/curve.jsonl').read_text().splitlines()]
    assert len(curves) == 20 and all((math.isfinite(row[k]) for row in curves for k in ('loss', 'grad', 'lr', 'seconds')))
    if list((OUT / 'smoke').rglob('*.safetensors')) or list((OUT / 'smoke').rglob('state.pt')):
        raise ValueError('冒烟不允许保存模型或优化器')
    if (ROOT / 'formal').exists() or (OUT / 'stage-b-approval.json').exists():
        raise ValueError('阶段A不允许正式开训')
    verified = {}
    for name, expected in manifest['files_sha256'].items():
        actual = digest(DATA / name)
        if actual != expected:
            raise ValueError(f'共享读回SHA不符：{name}')
        verified[name] = actual
    dump(OUT / 'data-readback.json', {'status': 'verified', 'files': len(verified), 'manifest_sha256': frozen, 'files_sha256': verified})
    references = [('第二版', Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2/formal/curve.jsonl'))), ('第一版', release_path('V1_CURVE', 'local/train/unified-v1-balanced/formal/curve.jsonl'))]
    timing_records = []
    reference_stats = []
    for version, path in references:
        history = [json.loads(line) for line in path.read_text().splitlines()]
        if not history or any((len(row.get('cards', [])) != 8 for row in history)):
            raise ValueError('历史计时缺少逐步8卡证据')
        eight = [row['seconds'] for row in history]
        reference_stats.append({'version': version, 'path': str(path), 'source_sha256': digest(path), 'updates': len(eight), 'seconds_five': five_text(eight), 'mean_seconds_per_update': statistics.mean(eight), 'estimated_update_hours': statistics.mean(eight) * plan['updates'] / 3600})
        timing_records.extend(({'version': version, 'step': row['step'], 'seconds': row['seconds'], 'cards': row['cards']} for row in history))
    dump(OUT / 'eight-gpu-timing-reference.json', timing_records)
    primary = reference_stats[0]
    low = min((r['estimated_update_hours'] for r in reference_stats))
    high = max((r['estimated_update_hours'] for r in reference_stats))
    estimate = {'updates': plan['updates'], 'eight_gpu_reference': primary['path'], 'reference_updates': primary['updates'], 'reference_seconds_five': primary['seconds_five'], 'mean_seconds_per_update': primary['mean_seconds_per_update'], 'eight_gpu_update_hours': primary['estimated_update_hours'], 'empirical_update_hours_range': [low, high], 'references': reference_stats, 'note': '两次历史8卡纯更新均值按本次步数外推；新shape冷编译、模型加载与每千步共享镜像用时另计'}
    estimate['smoke_micro_seconds_five'] = five_text([v for row in curves for v in row['micro_seconds']])
    estimate['smoke_timing_note'] = '单卡顺序八微批且包含多个新shape的冷编译；只用于冒烟健康检查，不按除8冒充8卡实测或稳态耗时。'
    dump(OUT / 'estimated-training.json', estimate)
    command = f'UV_PROJECT_ENVIRONMENT=/.venv uv run --no-sync python -m train.sft.unified_v3 --stage train --reviewed-data-sha {frozen}'
    (OUT / 'stage-b-command.txt').write_text('# 仅负责人在独立审查通过后另行授权执行；本次没有运行。\n' + command + '\n')
    sources = plan['sources']
    funnel = complete_funnel(load(OUT / 'funnel.json'))
    dump(OUT / 'funnel-complete.json', funnel)
    samples = load(OUT / 'samples/index.json')
    sample_groups = {}
    for row in samples:
        sample_groups.setdefault((row['source'], row['category']), row)
    short = [{'source': source, 'category': category, 'unique_samples': row['available_unique']} for (source, category), row in sample_groups.items() if row['available_unique'] < 3]
    dump(OUT / 'samples/summary.json', {'groups': len(sample_groups), 'sample_rows': len(samples), 'less_than_three': short})
    lines = ['# 第三版·阶段 A：数据准备与冻结', '', '包括新纠偏102,363片段各一次、第二版老师等token回放、第二版安全池回放及单卡20步冒烟；没有启动正式训练，没有保存冒烟权重。漏斗从既定安全池开始，历史隔离前数据不重新纳入训练；样本按实际入训类别抽取，唯一样本不足3的类按实际数量给出并单列。', '', f'冻结数据：`{DATA}`；manifest SHA256 `{frozen}`。', f'features.pkl文件SHA `{plan['features_sha256']}`；plan.pkl文件SHA `{verified['plan.pkl']}`；组批逻辑SHA `{plan['plan_sha256']}`（规范JSON结构，单独区别于pickle文件字节）。', f'输入token {plan['input_tokens']:,}，{plan['rows']:,}条最终序列，预计{plan['updates']:,}次更新，warmup {plan['warmup']:,}步。', f'8卡经验纯更新预计{low:.2f}–{high:.2f}小时，第二版参照{estimate['eight_gpu_update_hours']:.2f}小时；两组逐步8卡证据与SHA另存eight-gpu-timing-reference.json／estimated-training.json；新shape冷编译／模型加载／千步镜像另计。单卡冒烟包含新shape冷编译，仅用于数值与掩码健康检查，不作8卡稳态计时。历史8卡每步秒数最小／P25／中位／P75／最大为{estimate['reference_seconds_five']}。', '', '## 配比与组批', '']
    lines += table(['来源', '最终片段／唯一ID', '输入token', '监督token', '超过4096片段', '最长序列'], [[n, f'{s['rows']}/{s['unique_ids']}', s['tokens'], s['supervised_tokens'], s['over_4096_rows'], s['max_length']] for n, s in sources.items()])
    replay = sum((s['tokens'] for n, s in sources.items() if n not in ('纠偏', '老师示范')))
    lines += ['', f'纠偏与老师输入token：{sources['纠偏']['tokens']}/{sources['老师示范']['tokens']}，精确1:1；其余回放{replay}/{plan['input_tokens']}输入token，实际精确25%。', f'第二版合格池首次地图全部纳入：{plan['teacher_first_maps']}/{plan['teacher_first_maps_available']}。角色均衡、A7–A10双倍、界面权重与弱读图题型×2沿用第二版冻结规则。', '', plan['long_sequence_policy'] + '；完整纠偏片段各保留一次，其余长片段按回放采样份数保留，超过4096时沿原第二版算法单条独占微批。完整计划覆盖每个最终行索引一次，尾部拆微批补齐而非丢行或加重复。', '', f'起点为第二版过滤版step-012017，LoRA SHA `{manifest['initial']['adapter_sha256']}`；优化器与调度从头开始。第 2.5 版的权重没有载入。', '', '## 漏斗：按来源和界面类别', '', '老师概率过滤前安全候选的统计从第 2.5 版同源缓存读取，仅用于漏斗；训练老师池全部来自第二版。复合界面保留整房类别，`+`类别不拆成多条。最终片段数包含按预算补足的重复采样，唯一ID数另列；0表示对应阶段无该类片段，与既定概率规则或预算采样结果一致。', '']
    lines += table(['来源', '阶段', '界面类别', '片段数', '输入token'], [[r[k] for k in ('source', 'stage', 'category', 'rows', 'tokens')] for r in funnel])
    excluded = load(DATA / 'dagger-summary.json')['excluded']
    lines += ['', '纠偏排除原因与数量：' + (json.dumps(excluded, ensure_ascii=False) if excluded else '无；0/102363片段被丢弃。') + '；无概率筛选、无加权、无截断。', '', '## 隔离核对', '', '逐来源与每个评测集合，分别核原始种子、ID、规范题干、完整输入题目和地图ID；没有对应键的检查标为不适用。纠偏原始2000个种子单独列出。读图／读页共享问句模板时，采用完整输入判题；裸模板复用数量在isolation.json的question_template_reuse_diagnostic中单列，规则知识／真标准题／通用题仍按规范题干核对。', '']
    lines += table(['训练来源', '评测集合', '键类型', '训练唯一键', '评测唯一键', '交集'], [[r['source'], r['evaluation'], r['key_type'], r['train_keys'], r['evaluation_keys'], r['intersection'] if r['applicable'] else '不适用（无该类键）'] for r in isolation['matrix']])
    lines += ['', '读页／读图裸问句模板复用（分母为训练中唯一模板数）：' + json.dumps(isolation['question_template_reuse_diagnostic'], ensure_ascii=False) + '。', '', f'审查样本{len(samples)}条，覆盖{len(sample_groups)}类；唯一片段不足3的类别为：{json.dumps(short, ensure_ascii=False)}。', '', '第二版SHA留出核对：' + json.dumps(isolation['sha_holdout_counts'], ensure_ascii=False) + '。', '', '## 原样抽样与掩码', '', '每个来源每类界面随机3个唯一片段，少于3则全取并记录唯一候选数。见`samples/index.json`；各样本包括真实编码最后user页、完整特殊token序列、原messages／tools、监督调用、掩码段原始token ID及起止。', '', '## 单卡20步冒烟', '', f'使用GPU{smoke['gpu']}，单卡顺序累积每步8个微批，全局监督token归一化后clip／更新一次；覆盖冻结计划的20步，所选计划索引逐步保留。模型与优化器保存数0，正式训练启动数0。', '']
    lines += table(['指标', '最小／P25／中位／P75／最大'], [[k, five_text([r[k] for r in curves])] for k in ('loss', 'grad', 'seconds', 'gpu_peak_gib')])
    lines += table(['来源', '冒烟监督token'], list(smoke['source_supervised_tokens'].items()))
    lines += ['', '## 阶段 B 启动命令', '', '**先独立审查冻结数据，再由负责人另行批准；本次停在阶段 A。** 八卡必须事先统一调配为空闲，入口不停止其他任务。', '', '```bash', command, '```', '', '原TR4决策差异、第 2.5 版列和失败测试的复核见`tr4-recheck.json`；数据准备入口和全部设计见`train/sft/UNIFIED_V3.md`。', '']
    (OUT / 'report.md').write_text('\n'.join(lines))
    documentation = Path('train/sft/UNIFIED_V3.md')
    text = documentation.read_text().split('\n## 本次冻结结果\n')[0]
    documentation.write_text(text + '\n## 本次冻结结果\n\n' + f'manifest SHA256：`{frozen}`；输入token {plan['input_tokens']:,}；预计{plan['updates']:,}步；8卡经验纯更新约{low:.2f}–{high:.2f}小时。完整漏斗、隔离矩阵、样本及冒烟见[`outputs/training-27b/unified-v3/report.md`](../../outputs/training-27b/unified-v3/report.md)。\n')
    code = OUT / 'source'
    code.mkdir(exist_ok=True)
    for p in Path('train/sft').glob('unified_v3*.py'):
        shutil.copyfile(p, code / p.name)
    shutil.copyfile(documentation, code / documentation.name)
    receipt = {'status': 'stage_A_complete', 'formal_training_started': False, 'smoke_updates': 20, 'smoke_saved_weights': 0, 'manifest_sha256': frozen, 'features_sha256': plan['features_sha256'], 'plan_sha256': plan['plan_sha256'], 'plan_sha256_kind': 'canonical JSON layout', 'plan_file_sha256': verified['plan.pkl'], 'updates': plan['updates'], 'input_tokens': plan['input_tokens'], 'dagger_rows': 102363, 'discarded_dagger_rows': 0, 'data_readback_files': len(verified), 'eight_gpu_estimated_update_hours': estimate['eight_gpu_update_hours'], 'eight_gpu_empirical_hours_range': [low, high], 'stage_b_command': command, 'requires_independent_review': True}
    dump(OUT / 'STAGE-A-READY.json', receipt)
    dump(ROOT / 'STAGE-A-READY.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
