"""从GAP1结构化产物导出公开汇总；不导出逐局记录、种子或文本样本。"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from release_tools.result_tables import cell


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def pct(value, digits=1):
    return str((Decimal(str(value)) * 100).quantize(Decimal(10) ** -digits, rounding=ROUND_HALF_UP)) + '%'


def ratio(n, d):
    return f'{n}/{d} = {pct(n / d)} ({pct(n / d, 0)})' if d else '无该类记录'


class Export:
    def __init__(self, root):
        self.root = root
        self.sources = {}
        self.tables = []

    def load(self, name):
        data = (self.root / name).read_bytes()
        self.sources[name] = {'file': name, 'sha256': sha(data), 'fields': []}
        if name.endswith('.jsonl'):
            return [json.loads(line) for line in data.splitlines() if line]
        return json.loads(data)

    def table(self, title, rows, name, fields, formula='读取原结构化汇总；均值和区间保留原精度。'):
        self.sources[name]['fields'] = sorted(set(self.sources[name]['fields'] + fields))
        converted = []
        for k, v in rows:
            source = {'file': name, 'sha256': self.sources[name]['sha256'], 'formula': formula, 'table': title}
            if str(k).startswith('/'):
                source['json_pointer'] = str(k).removesuffix('/百分比')
            else:
                source['fields'] = fields
            converted.append({'cells': [{**cell(str(k), source), 'source': source}, {**cell(str(v), source), 'source': source}]})
        self.tables.append({'title': title, 'columns': ['指标', '数值'], 'evaluation': {'name': title, 'date': None, 'denominators': '比例在单元格给出分子分母；百分点为概率乘100。'}, 'rows': converted})

    def numeric(self, title, name, selected):
        """selected为明确选定的汇总对象；禁止复制任意源JSON。"""
        rows = []
        fields = []
        def walk(value, pointer):
            if isinstance(value, dict):
                for k, v in value.items():
                    walk(v, pointer + '/' + k.replace('~', '~0').replace('/', '~1'))
            elif isinstance(value, list) and all(isinstance(v, (float, int)) for v in value):
                for i, v in enumerate(value):
                    walk(v, pointer + '/' + str(i))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append((pointer, str(value)))
                fields.append(pointer)
                if abs(value) <= 1 and pointer.endswith(('/mean', '/auc', '/estimate_bounds/0', '/estimate_bounds/1')):
                    rows.append((pointer + '/百分比', pct(value) + ' (' + pct(value, 0) + ')'))
            elif value is None:
                rows.append((pointer, '未知'))
        for pointer, value in selected.items():
            walk(value, pointer)
        self.table(title, rows, name, fields)

    def save(self, out, name):
        dump(out / name, {'schema': 'spire-expert-numeric-tables-v1', 'source_file': 'GAP1结构化汇总', 'source_sha256': None, 'provenance': list(self.sources.values()), 'tables': self.tables})


def bounds(r):
    return (r['net_loss'], r['net_loss']) if r['net_loss'] is not None else tuple(r['net_loss_bounds'])


def fraction_bounds(numerator, denominator):
    if denominator[0] <= 0 <= denominator[1]:
        return None
    values = [n / d for n in numerator for d in denominator]
    return [min(values), max(values)]


def weighted(records):
    if not records:
        return {'sample_points': 0, 'population': 0, 'weighted_loss_bounds': [0., 0.]}
    w = sum(r['sample_weight'] for r in records)
    loss = [sum(r['sample_weight'] * bounds(r)[i] for r in records) for i in (0, 1)]
    return {'sample_points': len(records), 'population': w, 'weighted_loss_bounds': loss, 'mean_loss_bounds': [v / w for v in loss]}


def transfer(root, out):
    e = Export(root)
    stages = e.load('stage-summary.json')
    for cohort, name in [('main', 'main-per-game.jsonl'), ('supplement', 'supplement-per-game.jsonl')]:
        rr = e.load(name)
        for metric, stat in stages[cohort]['metrics'].items():
            assert abs(sum(r[metric] for r in rr) / len(rr) - stat['mean']) < 1e-12
        e.table(cohort + '/逐局重算', [(k, ratio(sum(r[k] for r in rr), len(rr))) for k in stages[cohort]['metrics']], name, list(stages[cohort]['metrics']), '每局4次接管先取均值，再对全部局取均值；不导出逐局记录。')
        c = stages[cohort]
        e.numeric(cohort + '/幕损失与区间', 'stage-summary.json', {f'/{cohort}/{k}': c[k] for k in ['games', 'metrics', 'rates_counts', 'by_role', 'by_scope', 'seed_clusters', 'mc_trials_per_game']})
    rates = stages['main']['rates_counts']
    e.table('保留老师胜局比例', [('模型胜局/老师胜局', ratio(rates['model_full']['wins'], rates['teacher_full']['wins']))], 'stage-summary.json', ['/main/rates_counts/model_full/wins', '/main/rates_counts/teacher_full/wins'])
    losses = e.load('page-v2/loss-summary.json')
    e.numeric('整页闭合访问损失区间', 'page-v2/loss-summary.json', {f'/{k}': losses[k] for k in ['accounts', 'order_only_control', 'rollouts', 'engine_unknown_outcome_rows', 'completed_points', 'paired_worlds']})
    e.numeric('各幕类型及页面成分均价区间', 'page-v2/loss-summary.json', {'/groups': {k: {x: v[x] for x in ['net_loss_per_deviation']} for k, v in losses['groups'].items()}})
    priced = e.load('page-v2/priced-deviations.jsonl')
    for asc, games in [(10, 1200), (0, 200)]:
        pp = [r for r in priced if r['job']['ascension'] == asc]
        groups = defaultdict(list)
        groups['all'] = pp
        for r in pp:
            groups[f'act{r["act"]}/all'].append(r)
            groups[f'act{r["act"]}/{r["kind"]}'].append(r)
            groups[r['kind'] + '/all'].append(r)
            if r.get('component_label'):
                groups[r['kind'] + '/' + r['component_label']].append(r)
        data = {}
        for k, rr in groups.items():
            s = weighted(rr)
            s['differences_per_run'] = s['population'] / games
            s['loss_per_run_bounds'] = [x / games for x in s['weighted_loss_bounds']]
            s['loss_share_bounds'] = [1., 1.] if k == 'all' else fraction_bounds(s['weighted_loss_bounds'], weighted(pp)['weighted_loss_bounds'])
            data[k] = s
        # 两个概率档必须合并所有>=.1的原始档；无直接策略概率单列。
        for label, rr in [('below_10_percent', [r for r in pp if r['teacher_probability_of_actual'] is not None and r['teacher_probability_of_actual'] < .1]), ('at_least_10_percent', [r for r in pp if r['teacher_probability_of_actual'] is not None and r['teacher_probability_of_actual'] >= .1]), ('no_probability', [r for r in pp if r['teacher_probability_of_actual'] is None])]:
            s = weighted(rr)
            s['population_share'] = s['population'] / weighted(pp)['population']
            s['net_loss_share_bounds'] = fraction_bounds(s['weighted_loss_bounds'], weighted(pp)['weighted_loss_bounds'])
            data['probability/' + label] = s
        five = Counter()
        for r in pp:
            a, b = bounds(r)
            if a != b:
                label = 'unknown'
            elif a < 0:
                label = 'model_ahead'
            elif r['no_pairwise_outcome_change']:
                label = 'all_eight_pairs_equal'
            elif a == 0:
                label = 'cancellation'
            elif a <= .125:
                label = 'teacher_ahead_one'
            else:
                label = 'teacher_ahead_two_or_more'
            five[label] += r['sample_weight']
        rows = []
        def flatten(v, prefix):
            for k, value in v.items():
                if isinstance(value, dict):
                    flatten(value, prefix + '/' + k)
                else:
                    rows.append((prefix + '/' + k, value))
                    if 'share' in k and isinstance(value, (int, float)):
                        rows.append((prefix + '/' + k + '/percent', pct(value) + ' (' + pct(value, 0) + ')'))
                    if 'share' in k and isinstance(value, list):
                        rows.append((prefix + '/' + k + '/percent', [pct(x) + ' (' + pct(x, 0) + ')' for x in value]))
        flatten(data, f'A{asc}')
        rows += [('八组/' + k, ratio(v, sum(five.values()))) for k, v in five.items()]
        rows += [('每处分叉配对组数', sorted({r['replicates'] for r in pp})), ('单幕单类型最大抽样数', max(r['cell_sample'] for r in pp))]
        e.table(f'A{asc}/按类型幕概率重算', rows, 'page-v2/priced-deviations.jsonl', ['job.ascension', 'act', 'kind', 'component_label', 'sample_weight', 'net_loss', 'net_loss_bounds', 'teacher_probability_of_actual', 'no_pairwise_outcome_change', 'replicates', 'cell_sample'], '原生按幕×类型分层，页面按幕×类型×component_label分层；各层上限300。按N/n加权；均价=sum(w*净差)/sum(w)；每局损失=sum(w*净差)/局数；五档按净差与八对是否完全相同划分；unknown不填0。')
    causes = e.load('page-v2/cause-loss-summary.json')
    e.numeric('页面成分与文字出现频次', 'page-v2/cause-loss-summary.json', {'/page_counts': causes['page_counts'], '/tool_event_stats_by_ascension': causes['tool_event_stats_by_ascension'], '/groups': {k: {x: v[x] for x in ['decision_units', 'different']} for k, v in causes['groups'].items() if '/frequency/' in k}})
    rows = []
    for k, v in causes['page_counts'].items():
        rows.append((k + '/content_agreement', ratio(v['pages'] - v['different'], v['pages'])))
    for k, v in causes['groups'].items():
        if '/frequency/' in k:
            rows.append((k, ratio(v['different'], v['decision_units'])))
    e.table('内容一致率与频次偏离率', rows, 'page-v2/cause-loss-summary.json', ['/page_counts', '/groups'], '(pages-different)/pages；频次different/decision_units。')
    native = e.load('native-decision-map.jsonl')
    kinds = {'route', 'card_reward', 'rest_action', 'forge_target', 'event', 'other_target', 'removal_target'}
    buckets = defaultdict(Counter)
    for r in native:
        if r['job']['ascension'] != 10 or r['kind'] not in kinds or r['executor'] != 'model' or not r['comparable']:
            continue
        p = r['teacher_top_probability']
        b = '<50%' if p < .5 else '50–70%' if p < .7 else '70–90%' if p < .9 else '90–99%' if p < .99 else '≥99%'
        buckets[b]['n'] += 1
        buckets[b]['different'] += r['different']
    e.table('老师首选置信度七类单步', [('总决策数', sum(v['n'] for v in buckets.values()))] + [(k, ratio(v['different'], v['n'])) for k, v in buckets.items()], 'native-decision-map.jsonl', ['kind', 'executor', 'comparable', 'job.ascension', 'teacher_top_probability', 'different'], 'A10七类单步、model且comparable；五档左闭右开，最后一档含1。')
    for name, selected in [
        ('role-profile-contrasts.json', ['games', 'native_games', 'xver_games', 'contrasts']),
        ('role-act3-conditions.json', ['roles']), ('drift-summary.json', ['auc', 'ci95', 'rows', 'teacher_rows', 'model_rows']),
        ('enc1/summary.json', ['A10_all_changed', 'A10_same_point_noise', 'A10_same_points', 'A10_native_points'])]:
        d = e.load(name)
        e.numeric(name, name, {'/' + k: d[k] for k in selected})
    conditions = e.load('role-act3-conditions.json')
    e.table('老师到第三幕后通关数', [(role, ratio(round(v['teacher_own_act3']['metrics']['teacher_win']['mean'] * v['teacher_own_act3']['games']), v['teacher_own_act3']['games'])) for role, v in conditions['roles'].items()], 'role-act3-conditions.json', ['/roles/*/teacher_own_act3/games', '/roles/*/teacher_own_act3/metrics/teacher_win/mean'], '条件通关数=条件通关均值×进入第三幕局数。')
    enc = e.load('enc1/summary.json')
    same = enc['A10_same_points']; total = enc['A10_native_points']; changed = enc['A10_all_changed']['B']; noise = enc['A10_same_point_noise']['B']
    e.table('ENC1/B', [('全部', ratio(changed, total)), ('一致点', ratio(noise, same)), ('偏离点', ratio(changed - noise, total - same))], 'enc1/summary.json', ['/A10_all_changed/B', '/A10_same_point_noise/B', '/A10_same_points', '/A10_native_points'], '偏离点=全部-一致点。')
    e.numeric('ENC1/B定价关联', 'enc1/summary.json', {'/table3/A10~1全部~1全部': enc['table3']['A10/全部/全部']})
    for name in ['agreement/agreement-report-summary.json', 'agreement/own-page-summary.json']:
        d = e.load(name)
        rr = []
        for k, v in d['groups'].items():
            if '/' not in k or k == 'A10/all':
                c = v['policy_counts']; rr.append((k, ratio(c['correct'], c['denominator'])))
        e.table('三处一致率/' + name, rr, name, ['/groups/*/policy_counts'])
    d = e.load('PARITY.json')
    e.table('20局复现', [('逐请求一致局', ratio(d['identical'], d['n']))], 'PARITY.json', ['/identical', '/n'])
    d = e.load('PARITY-ACCEPTED.json')
    e.table('同请求回复变化', [('不同回复', ratio(d['different_replies'], d['same_input_requests']))], 'PARITY-ACCEPTED.json', ['/different_replies', '/same_input_requests'])
    e.table('引擎异常', [('未知分支结果', ratio(losses['engine_unknown_outcome_rows'], losses['rollouts']))], 'page-v2/loss-summary.json', ['/engine_unknown_outcome_rows', '/rollouts'])
    inventory = e.load('inventory-summary.json')
    aa = [r for r in inventory['games'] if r['job']['ascension'] == 0 and r['scope'] == 'full']
    e.table('A0模型整局', [('通关', ratio(sum(r['win'] for r in aa), len(aa)))], 'inventory-summary.json', ['/games/*/win', '/games/*/job/ascension', '/games/*/scope'], 'A0、scope=full，求win之和。')
    records = []
    hashes = []
    for f in sorted((root / 'teacher-games').glob('*/result.json')):
        data = f.read_bytes()
        hashes.append(sha(data))
        records.append(json.loads(data))
    name = 'teacher-games/*/result.json'
    e.sources[name] = {'file': name, 'sha256': sha(('\n'.join(sorted(hashes)) + '\n').encode()), 'files': len(hashes), 'fields': [], 'digest_definition': '各文件SHA256排序后以换行连接再取SHA256；不导出文件清单。'}
    aa = [r for r in records if r['job']['ascension'] == 0]
    e.table('A0老师整局', [('通关', ratio(sum(r['win'] for r in aa), len(aa)))], name, ['job.ascension', 'win'], '筛选A0后求win之和。')
    e.save(out, 'transfer_gap.json')


def costs(root, out):
    e = Export(root)
    for name, fields in [
        ('cost-supplement-evidence.json', ['frontier_A10_six_group_usd', 'frontier_all_400_game_usd', 'teacher_8250_estimated_cpu_hours', 'v5_usd_per_game', 'v5_usd_per_win', 'selected_training_path_gpu_hours', 'recorded_all_training_gpu_hours']),
        ('gpu-cost-evidence.json', ['model_games', 'wins', 'model_requests', 'model_usage', 'game_seconds', 'requests_per_game', 'whole_controller_window', 'game_phase_reconstructed', 'rl_inference_estimate_only']),
        ('teacher-generation-cost-evidence.json', ['original_results', 'source_games', 'cpu_timed_games', 'source_measured_cpu_hours', 'mean_cpu_seconds', 'cpu_seconds_five_numbers', 'estimate_cpu_hours']),
        ('cpu-cost-evidence.json', ['stages']),
        ('training-cost-evidence.json', ['recorded_step_gpu_hours_subtotal', 'selected_path_known_gpu_hours', 'selected_step2000_v5_update_hours'])]:
        d = e.load(name)
        e.numeric(name, name, {'/' + k: d[k] for k in fields})
    d = e.load('frontier-cost-evidence.json')
    for label, v in d['groups'].items():
        if label.endswith('A10'):
            e.numeric(label, 'frontier-cost-evidence.json', {'/groups/' + label + '/' + k: v[k] for k in ['games', 'wins', 'usage', 'standard_reference_usd', 'usd_per_game', 'usd_per_win']})
            e.table(label + '/通关率', [('胜率', ratio(v['wins'], v['games']))], 'frontier-cost-evidence.json', ['/groups/' + label])
    paper = e.load('cost-sources/alphadefect-table1.json')
    row = next(r for r in paper['rows'] if r[0] == 'Days of training')
    days = sum(float(row[i]) for i in [1, 2, 3, 5, 6])
    e.table('老师训练', [('五角色墙钟日之和', days), ('角色数', 5)], 'cost-sources/alphadefect-table1.json', ['/rows/17'], 'Days of training行五个角色相加，不含Fool。')
    gpu_row = next(r for r in paper['rows'] if r[0] == 'Learner GPU (RTX)')
    e.table('老师训练GPU种类', [(paper['rows'][0][i], gpu_row[i]) for i in [1, 2, 3, 5, 6]], 'cost-sources/alphadefect-table1.json', ['/rows/14'], '论文列出的各角色Learner GPU；保留机型和顺序。')
    html_name = 'cost-sources/alphadefect-table1.html'
    html = (root / html_name).read_bytes()
    assert 'used both GPUs' in html.decode()
    e.sources[html_name] = {'file': html_name, 'sha256': sha(html), 'fields': []}
    e.table('老师初期GPU并行卡数', [('故障机器人初期GPU张数', 2)], html_name, ['S2.T1.5.2/footnote-b'], '论文脚注b的used both GPUs指两张；后续RTX4090单卡。')
    prices = e.load('cost-sources/prices.json')
    e.table('公开GPU价目', [(r['vendor'] + '/' + r['gpu'], f'{r["rate"]} USD/GPU-hour; {r["url"]}') for r in prices['gpu_hour_rates']], 'cost-sources/prices.json', ['/gpu_hour_rates'])
    e.table('API价目', list(d['rates_usd_per_million'].items()), 'frontier-cost-evidence.json', ['/rates_usd_per_million'], '每百万token依次为新输入、缓存输入、输出；思考为输出子项。')
    supp = e.load('cost-supplement-evidence.json')
    e.table('历史训练金额', [('全部已计训练美元', supp['recorded_all_training_gpu_hours'] * prices['gpu_hour_rates'][0]['rate']), ('最终路径美元', supp['selected_training_path_gpu_hours'] * prices['gpu_hour_rates'][0]['rate'])], 'cost-supplement-evidence.json', ['/recorded_all_training_gpu_hours', '/selected_training_path_gpu_hours'], 'GPU小时乘prices.json的Runpod A100单价。')
    cost_text = (root / 'COST.md').read_bytes()
    e.sources['COST.md'] = {'file': 'COST.md', 'sha256': sha(cost_text), 'fields': []}
    line = next(l for l in cost_text.decode().splitlines() if l.startswith('| 第二版末步整局 |'))
    parts = [x.strip() for x in line.strip('|').split('|')]
    e.table('600局正式评测计时', [('局数', int(parts[1].removesuffix('局'))), ('GPU卡数', int(parts[2])), ('墙钟分钟', float(parts[3])), ('GPU小时', float(parts[4])), ('美元', float(parts[4]) * prices['gpu_hour_rates'][0]['rate'])], 'COST.md', ['§2/第二版末步整局'], '读取历史评测计时表的600局第二版示例；美元=GPU小时×A100单价。')
    e.table('API取价日期与网址', [('API取价日期', d['rate_date_utc']), ('API网址', d['rate_url'])], 'frontier-cost-evidence.json', ['/rate_date_utc', '/rate_url'])
    e.table('GPU取价日期', [('GPU取价日期', prices['retrieved'])], 'cost-sources/prices.json', ['/retrieved'])
    e.table('老师论文网址', [('论文网址', paper['url'])], 'cost-sources/alphadefect-table1.json', ['/url'])
    cpu = e.load('cpu-cost-evidence.json')
    gpu = e.load('gpu-cost-evidence.json')
    e.table('诊断总CPU', [('已记录CPU小时', sum(v['measured_cpu_hours_recorded_items_only'] for v in cpu['stages'].values()))], 'cpu-cost-evidence.json', ['/stages/*/measured_cpu_hours_recorded_items_only'], '各阶段已记录小时相加。')
    e.table('单局GPU', [('每局A100分钟', gpu['game_phase_reconstructed']['reserved_gpu_hours'] * 60 / gpu['model_games'])], 'gpu-cost-evidence.json', ['/game_phase_reconstructed/reserved_gpu_hours', '/model_games'], '整局阶段GPU小时×60/局数。')
    train = e.load('training-cost-evidence.json')
    earlier = e.load('antecedent-training-cost.json')
    e.table('统一训练运行计数', [('统一训练运行', len(train['records']))], 'training-cost-evidence.json', ['/records'], '统一训练取records长度。')
    e.table('更早训练运行计数', [('更早训练运行', int(earlier['recorded_updates'] > 0))], 'antecedent-training-cost.json', ['/recorded_updates'], '有实际update记录计一次运行。')
    e.save(out, 'costs.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gap', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('results'))
    a = p.parse_args()
    transfer(a.gap, a.out)
    costs(a.gap, a.out)
    index_path = a.out / 'index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
        names = ['transfer_gap.json', 'costs.json']
        index['files'] = [r for r in index['files'] if Path(r['path']).name not in names]
        for name in names:
            path = a.out / name
            d = json.loads(path.read_text())
            index['files'].append({'path': 'results/' + name, 'schema': d['schema'], 'sha256': sha(path.read_bytes()), 'tables': len(d['tables']), 'date': None})
        dump(index_path, index)


if __name__ == '__main__':
    main()
