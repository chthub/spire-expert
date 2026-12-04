"""只在全套完成后，用原件生成第 2.5 版三方与600局配对报告。"""
from release_config import path as release_path
import math
from pathlib import Path
from train.sft.unified_data import lines
from train.sft.unified_report import ROLES, combat_loss, combat_win, exact, rate, wilson
from train.sft.unified_v2_protocol import LOCAL, PUBLISH, REPORT, SOURCE, dump, load
LABELS = {'initial': '起点', 'v1': '第一版', 'v2': '第 2.5 版'}
TASKS = {'teacher': '局外示范严格一致', 'page': '读页', 'map': '读图', 'knowledge': '规则知识', 'general': '通用回归'}

def five(values):
    values = sorted(values)
    if not values or not all((math.isfinite(v) for v in values)):
        raise ValueError('五数统计需要非空、有限列表')

    def q(p):
        at = (len(values) - 1) * p
        i = int(at)
        return values[i] + (at - i) * (values[min(i + 1, len(values) - 1)] - values[i])
    return [q(p) for p in (0, 0.25, 0.5, 0.75, 1)]

def five_text(values):
    return ' / '.join((f'{v:.2f}' for v in five(values)))

def pairing(first, second):
    if first.keys() != second.keys():
        raise ValueError('配对清单不一致')
    a = sum((bool(first[k]) and bool(second[k]) for k in first))
    b = sum((bool(first[k]) and (not second[k]) for k in first))
    c = sum((not first[k] and bool(second[k]) for k in first))
    d = len(first) - a - b - c
    return {'both_win': a, 'v1_only': b, 'v2_only': c, 'both_lose': d, 'n': len(first), 'p': exact(b, c), 'net': c - b}

def table(headers, rows):
    clean = lambda x: str(x).replace('|', '／').replace('\n', ' ')
    return ['| ' + ' | '.join(map(clean, headers)) + ' |', '| ' + ' | '.join(('---' for _ in headers)) + ' |', *['| ' + ' | '.join(map(clean, row)) + ' |' for row in rows], '']

def filtered_comparison(jobs, live, tasks, combats):
    old = Path(str(release_path('TRAIN_WORK', 'local/train') / 'unified-v2'))
    if load(old / 'live-jobs.json') != jobs:
        raise ValueError('过滤版与第 2.5 版600局清单不同')
    prior = {j['key']: load(old / 'eval/final/live' / j['key'] / 'result.json') for j in jobs}
    rows = []
    subsets = [('全部', jobs)] + [(f'A{a}', [j for j in jobs if j['ascension'] == a]) for a in (0, 5, 10)]
    subsets += [(f'{ROLES[r]}/A{a}', [j for j in jobs if j['character'] == r and j['ascension'] == a]) for r in ROLES for a in (0, 5, 10)]
    for label, group in subsets:

        def count(source, subset=group):
            return rate(sum((bool(source[j['key']]['win']) for j in subset)), len(subset))
        rows.append([label, count(live['teacher']), count(live['v1']), count(prior), count(live['v2'])])
    out = ['# 27B统一训练 第 2.5 版', '', '包括同600开局的整局对照、同清单离线评测与局内300场；起点仅有原300局成绩，不加入600局对照。所有比例均附本项分母。', '', '## 与过滤版同口径的对照', '']
    out += table(['分组', '老师', '第一版', '过滤版step-012017', '第 2.5 版'], rows)
    paired = []
    for label, group in subsets:
        compared = pairing({j['key']: bool(prior[j['key']]['win']) for j in group}, {j['key']: bool(live['v2'][j['key']]['win']) for j in group})
        paired.append([label, compared['v1_only'], compared['v2_only'], f'{compared['net']:+d}/{compared['n']}', f'{compared['p']:.6g}'])
    out += table(['分组', '仅过滤版赢', '仅第 2.5 版赢', '净胜局变化/开局数', 'McNemar p'], paired)
    previous = list(lines(old / 'eval/final/offline.jsonl'))
    if {r['id'] for r in previous} != {r['id'] for groups in tasks['v2'].values() for r in groups}:
        raise ValueError('两版离线ID不一致')
    metrics = []
    for task, name in TASKS.items():
        group = [r for r in previous if r['task'] == task]
        metrics.append([name, rate(sum((r['correct'] for r in tasks['v1'][task])), len(tasks['v1'][task])), rate(sum((r['correct'] for r in group)), len(group)), rate(sum((r['correct'] for r in tasks['v2'][task])), len(tasks['v2'][task]))])
    old_combat = load(old / 'eval/final/combat/summary.json')
    metrics.append(['局内300场', rate(sum((combat_win(r) for r in combats['v1'])), len(combats['v1'])), rate(sum((combat_win(r) for r in old_combat)), len(old_combat)), rate(sum((combat_win(r) for r in combats['v2'])), len(combats['v2']))])
    out += table(['评测', '第一版', '过滤版step-012017', '第 2.5 版'], metrics)
    return out

def confidence_table(offline, metadata):
    by_version = {v: {r['id']: r for r in rows if r['task'] == 'teacher'} for v, rows in offline.items()}
    ids = {r['id'] for r in metadata}
    if len(ids) != len(metadata) or any((set(rows) != ids for rows in by_version.values())):
        raise ValueError('置信度表与示范评测ID不一致')
    subsets = [('全部', metadata)]
    subsets += [(f'A{a}', [r for r in metadata if r['ascension'] == a]) for a in (0, 5, 10)]
    subsets += [(f'{ROLES[role]}/A{a}', [r for r in metadata if r['role'] == role and r['ascension'] == a]) for role in ROLES for a in (0, 5, 10)]
    rows = []
    for name, group in subsets:
        for bucket in ('<0.5', '0.5–0.8', '0.8–0.95', '>0.95', '无原生采样概率'):
            selected = [r for r in group if r['probability_bucket'] == bucket]
            n = len(selected)
            rows.append([name, bucket, n, *[rate(sum((by_version[v][r['id']]['correct'] for r in selected)), n) if n else '无该类样本（0个）' for v in LABELS]])
    return table(['分组', '老师所选动作联合概率', '调用数', *LABELS.values()], rows)

def main():
    if not (LOCAL / 'ALL-DONE').exists():
        raise ValueError('全套训练评测未完成，不生成交付报告')
    from train.sft.unified_v2_eval import validate
    validation = validate()
    isolation = load(LOCAL / 'isolation.json')
    if isolation.get('probability_filter') != 'none':
        raise ValueError('旧过滤版报告只读，不能套用取消过滤的报告模板')
    planned = load(LOCAL / 'planned.json')
    if load(LOCAL / 'formal/done.json')['updates'] != planned['updates']:
        raise ValueError('训练步数未完成')
    offline = {v: list(lines(path)) for v, path in [('initial', SOURCE / 'eval/initial/offline.jsonl'), ('v1', SOURCE / 'eval/final/offline.jsonl'), ('v2', LOCAL / 'eval/final/offline.jsonl')]}
    if any(([r['id'] for r in offline[v]] != [r['id'] for r in offline['initial']] for v in offline)):
        raise ValueError('三方离线清单顺序或ID不同')
    tasks = {v: {t: [r for r in rows if r['task'] == t] for t in TASKS} for v, rows in offline.items()}
    jobs = load(LOCAL / 'live-jobs.json')
    original = load(LOCAL / 'live-jobs-original.json')
    added = load(LOCAL / 'live-jobs-added.json')
    roots = {'initial': SOURCE / 'eval/initial/live', 'v1': LOCAL / 'eval/v1/live', 'v2': LOCAL / 'eval/final/live', 'teacher': LOCAL / 'live/out/baseline'}
    live = {v: {j['key']: load(root / j['key'] / 'result.json') for j in (original if v == 'initial' else jobs)} for v, root in roots.items()}
    combats = {v: load(path / 'summary.json') for v, path in [('initial', SOURCE / 'eval/initial/combat'), ('v1', SOURCE / 'eval/final/combat'), ('v2', LOCAL / 'eval/final/combat')]}

    def score(v, t):
        return rate(sum((r['correct'] for r in tasks[v][t])), len(tasks[v][t]))

    def wins(v, subset):
        return rate(sum((bool(live[v][j['key']]['win']) for j in subset)), len(subset))

    def asc(a, subset=jobs):
        return [j for j in subset if j['ascension'] == a]

    def combat_score(v):
        return rate(sum((combat_win(r) for r in combats[v])), len(combats[v]))
    first = []
    for a in (0, 5, 10):
        first.append(f'A{a} 起点{wins('initial', asc(a, original))}／第一版{wins('v1', asc(a, original))}／第 2.5 版{wins('v2', asc(a, original))}')
    out = filtered_comparison(jobs, live, tasks, combats) + ['整局胜率（原300局，AlphaDefect代打战斗）：' + '；'.join(first) + '。', '局外示范严格一致率：' + '；'.join((f'{LABELS[v]}{score(v, 'teacher')}' for v in LABELS)) + '。', '读页／读图：' + '；'.join((f'{LABELS[v]}{score(v, 'page')}／{score(v, 'map')}' for v in LABELS)) + '。', '局内300场：' + '；'.join((f'{LABELS[v]}{combat_score(v)}' for v in LABELS)) + '。', '知识／通用：' + '；'.join((f'{LABELS[v]}{score(v, 'knowledge')}／{score(v, 'general')}' for v in LABELS)) + '。', '', '## 起点与第一版对照', '', f'扩展600局：第一版{wins('v1', jobs)}，第 2.5 版{wins('v2', jobs)}，老师{wins('teacher', jobs)}。起点未补测新增300局。', '', '## 数据与纳入规则', '', '候选池包含全部非留出且可用的房间，不按老师所选动作的单步或连乘概率预筛。全部每幕首次选路房间纳入训练，其余房间仍按原token预算抽样；角色均衡、A7–A10双倍和既定界面权重不变。容量不足的格可重复采样非首次地图房间，知识和局内仍使用第一版安全池。', '', f'实际合计 {sum((r['tokens'] for r in isolation['sources'].values())):,} token，特征 SHA256 `{isolation['features_sha256']}`。比例分母为实际总 token 数；序列数包含重复，唯一ID按来源内ID去重。后四类回放目标共80M，第一版实际41,251,450 token；与第一版相比，本比较包含训练量、采样分布与回放量变化的合并效果；与过滤版相比，本轮仅取消概率剔除，冻结预算与采样权重未变。', '']
    proof_path = LOCAL / 'gradient-probe/gradient-equivalence.json'
    if proof_path.exists():
        proof = load(proof_path)
        out += ['### 四卡真实梯度等效核验', '', f'GPU0–3各顺序处理两个原微批，总共8个；全部可训练参数与累积梯度为FP32，按全局监督token归一化后只裁剪、更新一次。核验使用冻结计划第一批的相同八微批，监督token分母为{proof['supervised_tokens']}；参考为单卡顺序八微批，同卡重复用于测量数值噪声。', '', f'裁剪前完整梯度relative L2（分母均为参考梯度L2范数）：同卡重算{proof['single_gpu_repeat']['relative_l2']:.10f}，四卡对参考{proof['four_gpu_vs_reference']['relative_l2']:.10f}；门槛{proof['relative_l2_threshold']:.10f}，通过={proof['accepted']}。四卡与参考cosine={proof['four_gpu_vs_reference']['cosine']:.10f}，两次参考与四卡全局loss分别为{proof['losses_reference']}、{proof['loss_four_gpu']}。核验本身不做裁剪和优化器更新；完整梯度SHA及数据签名随原件归档，三份完整FP32梯度保留在 `outputs/training-27b/unified-v2-unfiltered/four-gpu-gradient-storage/`，其原始storage SHA与核验记录逐一一致。', '']
    total = sum((r['tokens'] for r in isolation['sources'].values()))
    out += table(['来源', '序列数', '唯一ID', '输入token', '占全部输入token', '监督token'], [[name, r['rows'], r['unique_ids'], r['tokens'], rate(r['tokens'], total), r['supervised']] for name, r in isolation['sources'].items()])
    filter_counts = load(LOCAL / 'filter.json')
    categories = sorted({k.split('/')[0] for k in filter_counts})
    out += ['### 不做概率过滤的纳入核对', '', '分母为该类界面所在的允许训练房间；同房可属于多个界面，类别行不可求和。ALL为唯一房间总数。', '']
    out += table(['界面', '可用房间', '旧连乘规则会剔除（仅对照）', '本版实际剔除', '本版保留'], [[c, filter_counts[c + '/eligible'], rate(filter_counts[c + '/old_rejected'], filter_counts[c + '/eligible']), rate(filter_counts[c + '/rejected'], filter_counts[c + '/eligible']), rate(filter_counts[c + '/eligible'] - filter_counts[c + '/rejected'], filter_counts[c + '/eligible'])] for c in categories])
    out += ['### 界面与读图采样权重', '', '界面净一致率分母为该界面的留出调用数；高置信不一致分母为老师联合概率>0.95的该界面调用数。净一致率低于90%且有高置信净不一致时，权重为1+min(1,2×高置信净不一致率)；严格不一致中至少一半经引擎证实等效时不加权。复合房间取最大权重，不相乘。', '']
    weights = load(LOCAL / 'category-weights.json')
    out += table(['界面', '净一致', '高置信净不一致', '等效占严格不一致', '最终权重'], [[c, rate(r['evidence']['net_correct'], r['evidence']['n']), rate(r['evidence']['high_n'] - r['evidence']['high_net_correct'], r['evidence']['high_n']) if r['evidence']['high_n'] else '无此类调用', rate(r['evidence']['net_correct'] - r['evidence']['strict_correct'], r['evidence']['n'] - r['evidence']['strict_correct']) if r['evidence']['n'] > r['evidence']['strict_correct'] else '严格一致全部正确', f'{r['weight']:.6f}'] for c, r in sorted(weights.items())])
    reading = load(LOCAL / 'reading-weights.json')
    out += table(['读图题型', '第一版正确', '相对采样权重'], [[k, rate(r['correct'], r['n']), r['weight']] for k, r in sorted(reading.items())])
    out += ['### 角色×进阶的实际局外数据', '', f'首次选路房间纳入 {isolation['first_maps_selected']}/{isolation['first_maps_available']}，取消第一版4,000房上限。角色等token；A0–A6权重1，A7–A10权重2。', '']
    out += table(['角色', '进阶', '实际token', '目标token', '序列数', '唯一房间', '重复序列', '首次选路'], [[ROLES[key.split('/')[0]], key.split('/')[1], r['tokens'], int(r['budget']), r['rows'], r['unique_rows'], r['rows'] - r['unique_rows'], r['first_maps']] for key, r in sorted(isolation['cells'].items())])
    out += ['### 隔离核对', '', '局内和知识从第一版已审计并散列锁定的安全池直接取样；新局外、读图和读页再次逐条检查整局留出、保留清单和考试ID／局／地图。', '']
    out += table(['检查项', '重叠条数'], sorted(isolation['overlap'].items()))
    raw_curve = list(lines(LOCAL / 'formal/curve.jsonl'))
    curve = sorted({r['step']: r for r in raw_curve}.values(), key=lambda r: r['step'])
    if [r['step'] for r in curve] != list(range(1, planned['updates'] + 1)):
        raise ValueError('正式曲线不全')
    if not all((math.isfinite(r[k]) for r in curve for k in ('loss', 'grad', 'lr', 'seconds'))):
        raise ValueError('正式曲线存在非有限值')
    signature = load(LOCAL / 'formal/signature.json')
    pauses = list(lines(LOCAL / 'mirror-pause.jsonl')) if (LOCAL / 'mirror-pause.jsonl').exists() else []
    timing_label = '逐步累计记录' if pauses else '纯更新'
    out += ['## 训练执行', '', f'从同一step-001199起点训练，未从第一版末步续训。完成 {planned['updates']}/{planned['updates']} 次更新，warmup {signature['warmup']}/{planned['updates']} 步，末步LR {curve[-1]['lr']:.8g}；梯度最大值 {max((r['grad'] for r in curve)):.8g}。', '', f'实际记录的{timing_label}耗时 {sum((r['seconds'] for r in raw_curve)) / 3600:.2f} 小时；曲线记录 {len(raw_curve)} 条、唯一更新 {len(curve)} 步，前者包含中断后重做的更新（若有）。每步八微批、LoRA、system、工具、峰值LR、下限与裁剪保持原配置；只把检查点间隔改为1,000步，末步照常保存。本地XFS先存档，再异步镜像并SHA256读回。', '']
    if pauses:
        out += [f'为遵守本地最多一份完整存档，等共享镜像期间主动暂停自身训练组 {len(pauses)} 次，共 {sum((p['seconds'] for p in pauses)):.1f} 秒，均恢复后继续原更新计划。等待可能落在步内或步间，上述逐步累计记录不称纯计算时长，也不直接减去暂停总秒数；原始证据见mirror-pause.jsonl。', '']
    out += table(['训练量', '最小／P25／中位／P75／最大'], [[label, five_text([r[field] for r in curve])] for label, field in [('逐步loss', 'loss'), ('裁剪前梯度范数', 'grad'), ('逐步秒数', 'seconds')]])
    out += ['## 固定清单评测', '', '局外示范沿用逐调用严格一致评分，参数字典顺序不计差异，列表顺序仍计差异。页面、地图、局内、知识、通用的清单、提示与评分均复用原协议。', '']
    out += table(['任务', *LABELS.values()], [[TASKS[t], *[score(v, t) for v in LABELS]] for t in TASKS])
    for task in ('teacher', 'page', 'map', 'knowledge', 'general'):
        subtypes = sorted({r['subtype'] for r in tasks['v1'][task]}, key=str)
        out += [f'### {TASKS[task]}分项', '']
        out += table(['题型／界面', *LABELS.values()], [[subtype, *[rate(sum((r['correct'] for r in tasks[v][task] if r['subtype'] == subtype)), sum((r['subtype'] == subtype for r in tasks[v][task]))) for v in LABELS]] for subtype in subtypes])
    out += ['### 局内300场', '', '战斗由各模型实际操作；胜负和扣血沿用原协议，定时战斗使用原killed_in_time判定。扣血为入场HP减结算HP，负值表示净回血。', '']
    out += table(['模型', '胜场', '扣血：最小／P25／中位／P75／最大'], [[LABELS[v], combat_score(v), five_text([combat_loss(r) for r in combats[v]])] for v in LABELS])
    combat_cells = sorted({(r['job']['entry']['character'].upper(), r['job']['entry']['ascension']) for r in combats['v1']})
    combat_rows = []
    for role, a in combat_cells:
        groups = {v: [r for r in combats[v] if r['job']['entry']['character'].upper() == role and r['job']['entry']['ascension'] == a] for v in LABELS}
        combat_rows.append([ROLES[role], f'A{a}', *[rate(sum((combat_win(r) for r in groups[v])), len(groups[v])) for v in LABELS]])
    out += table(['角色', '进阶', *LABELS.values()], combat_rows)
    out += ['## 第 2.5 版对第一版整局配对结果', '', '原20个种子保留，新增20个配对种子取自已整表排除训练的W1清单；每个角色×A0/A5/A10格40局，每档进阶200局。模型管局外、同一AlphaDefect管战斗。新增300局同时补测第一版末步与老师。', '']
    pair_rows = []
    pair_records = {}
    subsets = [('全部600', jobs), *[(f'A{a}', asc(a)) for a in (0, 5, 10)], *[(f'{ROLES[role]} A{a}', [j for j in jobs if j['character'] == role and j['ascension'] == a]) for role in sorted(ROLES) for a in (0, 5, 10)]]
    for name, subset in subsets:
        pair = pairing({j['key']: live['v1'][j['key']]['win'] for j in subset}, {j['key']: live['v2'][j['key']]['win'] for j in subset})
        pair_records[name] = pair
        pair_rows.append([name, wins('v1', subset), wins('v2', subset), wins('teacher', subset), pair['both_win'], pair['v1_only'], pair['v2_only'], pair['both_lose'], f'{pair['net']:+d}/{pair['n']}', f'{pair['p']:.6g}'])
    out += table(['分组', '第一版', '第 2.5 版', '老师', '双方赢', '仅第一版赢', '仅第 2.5 版赢', '双方输', '净增胜场／配对局数', 'McNemar精确双侧p'], pair_rows)
    full = pair_records['全部600']
    direction = '增加' if full['net'] >= 0 else '减少'
    out += [f'第 2.5 版较第一版{direction} {abs(full['net'])}/{full['n']} 局胜场；McNemar p={full['p']:.6g}，{('达到' if full['p'] < 0.01 else '未达到')}预登记p<0.01门槛。', '', '### 原300局与新增300局分开核对', '']
    out += table(['清单', '起点', '第一版', '第 2.5 版', '老师'], [['原300', wins('initial', original), wins('v1', original), wins('v2', original), wins('teacher', original)], ['新增300', '未补测', wins('v1', added), wins('v2', added), wins('teacher', added)]])
    out += ['### 实际执行、动作上限与开销', '', '两版使用相同15,000原生动作上限与房间请求预算；触发动作上限计非终局失败，仍计入胜率分母。兜底为日志记录的实际自动执行动作，不把非法请求等同于整次调用未执行。思考token是输出token子项，不重复加总。', '']
    runtime_rows = []
    for v, label in LABELS.items():
        records = list(live[v].values())
        n = len(records)
        usage = {key: sum((r.get('usage', {}).get(key, 0) for r in records)) for key in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens')}
        runtime_rows.append([label, n, rate(sum((r.get('stop_reason') == 'action_limit' for r in records)), n), sum((len(r.get('fallbacks', [])) for r in records)), rate(sum((bool(r.get('fallbacks')) for r in records)), n), usage['prompt_tokens'], usage['completion_tokens'], usage['reasoning_tokens'], five_text([r['seconds'] for r in records])])
    out += table(['模型', '局数', '动作上限失败', '兜底动作数', '发生兜底的局', '输入token', '输出token', '其中思考token', '整局秒数：最小／P25／中位／P75／最大'], runtime_rows)
    out += ['### 胜率区间', '', 'Wilson区间仅描述各组胜率，不代替配对检验。', '']
    out += table(['分组', '模型', '胜场', '95% Wilson区间（该组局数为分母）'], [[name, LABELS[v], wins(v, subset), wilson(sum((live[v][j['key']]['win'] for j in subset)), len(subset))] for name, subset in subsets[:4] for v in ('v1', 'v2')])
    from train.sft.unified_v2_protocol import DIFF
    out += ['## 按老师置信度分桶的一致率', '', '沿用原固定21488条示范及联合概率分桶，只统计、不用于训练过滤。无原生采样概率单列；0行桶表示固定清单没有该类调用。', '']
    out += confidence_table(offline, list(lines(DIFF / 'holdout.jsonl')))
    out += ['## 归档与资源', '', f'产物：`{PUBLISH}`。数据、完整曲线、固定清单、逐题回复、局内轨迹与600局日志随归档清单核对；密钥不归档。训练和服务只管理自己的进程，不提交、不推送。', '']
    resources = load(LOCAL / 'resource-release.json')
    if resources['owned_active']:
        raise ValueError('本任务GPU进程尚未全部退出')
    out += ['本任务训练与推理进程已退出；GPU计算进程中本任务占用为0。原始快照及其它任务的占用情况见归档内resource-release.json。', '']
    report = REPORT
    local_report = LOCAL / 'report-local' / report.name
    local_report.parent.mkdir(exist_ok=True)
    local_report.write_text('\n'.join(out) + '\n')
    report.write_bytes(local_report.read_bytes())
    dump(LOCAL / 'report-summary.json', {'validation': validation, 'paired': pair_records, 'report': str(report), 'rows': len(out), 'training_updates': planned['updates'], 'features_sha256': isolation['features_sha256']})
    print(report, flush=True)
if __name__ == '__main__':
    main()
