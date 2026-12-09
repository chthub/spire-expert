"""导出第四、五版汇总；来源根目录由命令行指定，公开文件只使用相对来源名。"""
import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_HALF_UP
from math import comb
from pathlib import Path
from typing import Any

from release_tools.result_tables import cell, extract


def percent(numerator, denominator):
    return str((Decimal(numerator) * 100 / Decimal(denominator)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def coordinate(text, pointer):
    """定位JSON pointer的值起点，重复字段名也按完整路径区分。"""
    decoder = json.JSONDecoder()
    pos = 0
    for part in pointer.strip('/').split('/') if pointer.strip('/') else []:
        part = part.replace('~1', '/').replace('~0', '~')
        while text[pos].isspace():
            pos += 1
        if text[pos] == '[':
            pos += 1
            for _ in range(int(part)):
                while text[pos].isspace():
                    pos += 1
                _, pos = decoder.raw_decode(text, pos)
                pos = text.index(',', pos) + 1
        else:
            pos += 1
            while True:
                while text[pos].isspace():
                    pos += 1
                key, pos = decoder.raw_decode(text, pos)
                pos = text.index(':', pos) + 1
                while text[pos].isspace():
                    pos += 1
                if key == part:
                    break
                _, pos = decoder.raw_decode(text, pos)
                pos = text.index(',', pos) + 1
        while text[pos].isspace():
            pos += 1
    return dict(line=text.count('\n', 0, pos) + 1, column=pos - text.rfind('\n', 0, pos))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def slim_manifest(groups, sources):
    """公开清单：每个输入分组一个摘要，不逐文件列出。逐文件清单只留本地。"""
    by_name = {s['file']: s for s in sources}
    out = []
    for group in groups:
        files = sorted(group['files'])
        lines = ''.join(f"{by_name[f]['sha256']}  {f}\n" for f in files)
        pointers = sorted({p['json_pointer'] for f in files for p in by_name[f]['fields']})
        out.append(dict(id=group['id'], files=len(files), root=os.path.commonpath(files),
                        sha256=sha(lines.encode()), json_pointers=pointers))
    return dict(schema='spire-expert-source-manifest-v2',
                digest='SHA256 of the lines "<file sha256>  <relative path>\\n", sorted by path',
                groups=out)


class Export:
    def __init__(self, roots):
        self.roots = roots
        self.sources = {}
        self.tables = []
        self.groups = []

    def name(self, path):
        for alias, root in self.roots.items():
            if path.is_relative_to(root):
                return alias + '/' + path.relative_to(root).as_posix()
        raise ValueError(path)

    def load(self, path, fields):
        data = path.read_bytes()
        name = self.name(path)
        # JSON pointer给出嵌套列；字段所在行供文本核对，不输出字段值。
        self.sources[name] = dict(file=name, sha256=sha(data), fields=[
            dict(json_pointer=f, **coordinate(data.decode(), f)) for f in fields])
        return json.loads(data)

    def table(self, title, rows, inputs, formula):
        print(title, flush=True)
        group = len(self.groups)
        self.groups.append(dict(id=group, files=sorted(set(inputs))))
        source = dict(input_group=group, manifest='results/late_sources.json', formula=formula)
        self.tables.append(dict(title=title, columns=['组别', '指标'], evaluation=dict(
            name=title, date=None, denominators='各行显式给出；每局计数以局数为分母。'),
            rows=[dict(cells=[cell(str(label), source), cell(str(value), source)]) for label, value in rows]))

    def games(self, root, field, filename):
        out = {}
        inputs = []
        paths = [game / filename for game in sorted(root.iterdir())]
        with ThreadPoolExecutor(max_workers=8) as pool:
            values = pool.map(lambda path: self.load(path, ['/' + field])[field], paths)
            for path, value in zip(paths, values, strict=True):
                if not isinstance(value, bool):
                    raise ValueError(f'{path}: {field}须为布尔值')
                out[path.parent.name] = value
                inputs.append(self.name(path))
        if not out:
            raise ValueError(f'没有对局: {root}')
        return out, inputs


def enrich_sources(tables, groups, sources, roots):
    """为单文件汇总的每个JSON指标补精确坐标，并让raw字符串继承来源。"""
    for table in tables:
        text = None
        root_node = None
        for row in table['rows']:
            label = row['cells'][0]['raw']
            for value in row['cells']:
                if not value['numbers']:
                    continue
                source = dict(value['numbers'][0]['source'])
                files = groups[source['input_group']]['files']
                if label.startswith('/') and len(files) == 1:
                    name = files[0]
                    if text is None:
                        alias, relative = name.split('/', 1)
                        text = (roots[alias] / relative).read_text()
                        root_node = json.loads(text)
                    remaining = label.lstrip('/')
                    node = root_node
                    parts = []
                    while remaining:
                        assert isinstance(node, dict)
                        key = next(k for k in sorted(node, key=len, reverse=True)
                                   if remaining == k or remaining.startswith(k + '/'))
                        parts.append(key.replace('~', '~0').replace('/', '~1'))
                        node = node[key]
                        remaining = remaining[len(key):].lstrip('/')
                    pointer = '/' + '/'.join(parts)
                    position = coordinate(text, pointer)
                    source.update(file=name, sha256=sources[name]['sha256'], json_pointer=pointer, **position)
                    entry = dict(json_pointer=pointer, **position)
                    if entry not in sources[name]['fields']:
                        sources[name]['fields'].append(entry)
                value['source'] = source
                for number in value['numbers']:
                    number['source'] = source
                for ratio in value['ratios']:
                    ratio['source'] = source


def full_rows(games, keys50):
    rows = [('整局', f'{sum(games.values())}/{len(games)}')]
    groups = {'A0': [k for k in games if '-A00-' in k], 'A5': [k for k in games if '-A05-' in k],
              'A10': [k for k in games if '-A10-' in k], 'GPT同50种子': sorted(keys50)}
    groups.update({c + '/A10': [k for k in games if k.startswith(c + '-A10-')]
                   for c in ['DEFECT', 'IRONCLAD', 'NECROBINDER', 'REGENT', 'SILENT']})
    for label, keys in groups.items():
        assert keys and set(keys) <= games.keys()
        rows.append((label, f'{sum(games[k] for k in keys)}/{len(keys)}'))
    return rows


def reward_counts(trace):
    counts = Counter()
    for room in trace['rooms']:
        page = None
        turns = room['turns']
        for i, turn in enumerate(turns):
            if turn['role'] == 'user' and '当前决策:' in turn['text']:
                page = turn['text'].split('当前决策:')[1].split('\n')[0].strip()[:2]
            if turn['role'] != 'assistant' or page != '奖励':
                continue
            call = json.loads(turn['text'])
            args = call.get('arguments') or {}
            following = turns[i + 1]['text'] if i + 1 < len(turns) and turns[i + 1]['role'] == 'tool' else ''
            counts['calls'] += 1
            counts['invalid'] += any(word in following for word in ['不合法', '非法', '无效', '错误'])
            counts['multi'] += call.get('name') == '奖励' and len(args.get('领取') or []) >= 2
            counts['leave'] += call.get('name') == '奖励' and bool(args.get('离开'))
    return counts


def main():
    rows: list[tuple[str, Any]]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--combat', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--gpt', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    a = parser.parse_args()
    e = Export(dict(combat=a.combat, runs=a.runs, gpt=a.gpt))
    for version, report, extra in [
        ('v4', a.combat / 'log/27B统一训练_第四版.md', a.combat / 'outputs/combat-27b/unified-v4/r5/DIAGNOSIS.md'),
        ('v5', a.combat / 'log/27B统一训练_第五版.md', a.combat / 'outputs/combat-27b/unified-v5/TRAINING-REPORT.md')]:
        result = extract(report, e.name(report), set())
        other = extract(extra, e.name(extra), set())
        result['tables'].extend(other['tables'])
        result['provenance'] = [dict(file=e.name(p), sha256=sha(p.read_bytes())) for p in [report, extra]]
        for table in result['tables']:
            table['evaluation'] = dict(name=table['title'], date=None, denominators='各表单元格或列名给出分母。')
        dump(a.out / f'unified_{version}.json', result)
    for relative in ['outputs/combat-27b/unified-v4/results.json', 'outputs/combat-27b/unified-v5/training-results.json']:
        path = a.combat / relative
        data = e.load(path, ['/'])
        rows = []
        def summaries(value, pointer):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key not in {'per_game', 'games', 'files', 'source_files'}:
                        summaries(child, pointer + '/' + key)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                rows.append((pointer, value))
        summaries(data, '')
        e.table(relative + '/汇总数字', rows, [e.name(path)], '只读字典中的数值标量；不导出列表、逐局记录或字符串。')
    v4 = a.runs / 'unified-v4-r5-final-evaluation'
    mid4 = a.runs / 'unified-v4-r5-formal/r5-formal-20261205T214025'
    v5base = a.runs / 'unified-v5-formal/v5-formal-20261207T021709'
    v5 = v5base / 'formal-evaluation'
    act = a.combat / 'outputs/combat-27b/act1-eval'
    upper = a.combat / 'outputs/combat-27b/unified-v4/r4/upper'
    jobs = e.load(a.gpt / 'jobs.json', ['/0/character', '/0/seed'])
    keys50 = {f"{j['character']}-A10-{j['seed']}" for j in jobs}
    assert len(keys50) == 50
    for version, root in [('第四版', v4), ('第五版', v5)]:
        for checkpoint in ['selected', 'final']:
            games, inputs = e.games(root / checkpoint / 'full/games', 'win', 'result.json')
            assert len(games) == 600
            e.table(version + '/' + checkpoint + '/整局', full_rows(games, keys50), inputs + [e.name(a.gpt / 'jobs.json')], '按进阶、角色和jobs种子筛选后求win之和。')
            deaths = Counter()
            terminal_inputs = []
            for key, win in games.items():
                if not win:
                    path = root / checkpoint / 'full/games' / key / 'terminal-state.json'
                    state = e.load(path, ['/run/act', '/run/room'])
                    deaths[state['run']['act'] + 1] += 1
                    terminal_inputs.append(e.name(path))
            assert sum(deaths.values()) + sum(games.values()) == 600
            entered = 600
            rows = []
            for actno in [1, 2, 3]:
                rows.append((f'第{actno}幕死亡/进入', f'{deaths[actno]}/{entered}'))
                entered -= deaths[actno]
            e.table(version + '/' + checkpoint + '/死亡分布', rows, inputs + terminal_inputs, '未胜局按terminal-state.run.act+1归幕；进入人数扣除前幕死亡。')
    arms = {}
    all_inputs = []
    for label, root, filename in [
        ('老师', act / 'teacher-games', 'result.json'), ('第二版', act / 'v2-a/games', 'act1-checkpoint.json'),
        ('第三版', act / 'v3/games', 'act1-checkpoint.json'), ('第二版老师选路', upper / 'b/games', 'act1-checkpoint.json'),
        ('第四版selected', v4 / 'selected/act1/games', 'act1-checkpoint.json'),
        ('第四版final', v4 / 'final/act1/games', 'act1-checkpoint.json'),
        ('第五版selected', v5 / 'selected/act1/games', 'act1-checkpoint.json'),
        ('第五版final', v5 / 'final/act1/games', 'act1-checkpoint.json')]:
        games, inputs = e.games(root, 'survived', filename)
        arms[label] = {k: v for k, v in games.items() if '-A10-' in k}
        all_inputs.extend(inputs)
    common = set.intersection(*(set(g) for g in arms.values()))
    selection = {p.name for p in (mid4 / 'mid-eval-000100/act1/games').iterdir() if '-A10-' in p.name}
    assert len(common) == 2000 and len(selection) == 400 and selection <= common
    # 选档集合由其检查点文件清单确定并逐文件记SHA。
    selection_inputs = []
    for key in sorted(selection):
        path = mid4 / 'mid-eval-000100/act1/games' / key / 'act1-checkpoint.json'
        e.load(path, ['/survived'])
        selection_inputs.append(e.name(path))
    cohorts = [('全部A10', common), ('选档重合A10', selection), ('未参与选档A10', common - selection)]
    for cohort, keys in cohorts:
        e.table('第一幕/' + cohort, [(label, f'{sum(g[k] for k in keys)}/{len(keys)} ({percent(sum(g[k] for k in keys), len(keys))}%)') for label, g in arms.items()], all_inputs + selection_inputs, '同种子交集；剔除step100中评的400个A10种子得到1600局。')
        rows = []
        x = arms['第五版selected']
        for label, y in arms.items():
            b = sum(x[k] and not y[k] for k in keys)
            c = sum(y[k] and not x[k] for k in keys)
            n = b + c
            p = min(1, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1
            rows.append((label, f'仅第五版selected={b}; 仅对照={c}; p={p:.12g}'))
        e.table('第一幕配对/' + cohort, rows, all_inputs + selection_inputs, '双侧精确McNemar：2*BinomCDF(min(b,c),b+c,0.5)，上限1。')
    for label, base in [('第四版', mid4), ('第五版', v5base)]:
        for midpoint in sorted(base.glob('mid-eval-*')):
            counts = Counter()
            same400 = Counter()
            same_inputs = []
            inputs = []
            paths = [game / 'tool-trace.json' for game in sorted((midpoint / 'act1/games').iterdir())]
            with ThreadPoolExecutor(max_workers=8) as pool:
                values = pool.map(lambda path: reward_counts(e.load(path, ['/rooms'])), paths)
                for path, game_counts in zip(paths, values, strict=True):
                    counts.update(game_counts)
                    inputs.append(e.name(path))
                    if path.parent.name in selection:
                        same400.update(game_counts)
                        same_inputs.append(e.name(path))
            if not inputs:
                raise ValueError(midpoint)
            n = len(inputs)
            rows = [('局数', n)] + [(key + '/每局', f'{counts[key]}/{n} = {counts[key]/n:.6f}') for key in ['calls', 'invalid', 'multi', 'leave']]
            rows += [('多项领取/奖励调用', f"{counts['multi']}/{counts['calls']} ({100*counts['multi']/counts['calls']:.1f}%)"), ('带离开/奖励调用', f"{counts['leave']}/{counts['calls']}")]
            e.table(label + '/' + midpoint.name + '/奖励调用', rows, inputs, '奖励页按最近user当前决策判断；multi为领取至少两项；leave为离开=true；非法按后续tool回执关键词。')
            assert len(same_inputs) == 400
            e.table(label + '/' + midpoint.name + '/同400种子奖励调用',
                    [(key + '/每局', f'{same400[key]}/400 = {same400[key]/400:.6f}') for key in ['calls', 'invalid', 'multi', 'leave']] +
                    [('多项领取/奖励调用', f"{same400['multi']}/{same400['calls']} ({percent(same400['multi'], same400['calls'])}%)")],
                    same_inputs + selection_inputs, '同step100中评400个A10种子；奖励调用定义同全500局表。')
            if label == '第五版':
                path = midpoint / 'result.json'
                result = e.load(path, ['/route_behavior', '/behavior'])
                # 仅导出汇总数字，排除逐例files/轨迹等列表与所有字符串。
                rows = []
                def numeric(value, pointer):
                    if isinstance(value, dict):
                        for key, child in value.items():
                            numeric(child, pointer + '/' + key)
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        rows.append((pointer, value))
                numeric(result['route_behavior'], '/route_behavior')
                for group, values in result['route_behavior']['groups'].items():
                    n, agree = values['n'], values['agree']
                    if n:
                        rows.append((group, f'{agree}/{n} ({100*agree/n:.1f}%)'))
                e.table('第五版/' + midpoint.name + '/选路汇总', rows, [e.name(path)], '直接读取中评result.json的route_behavior汇总数字。')
    enrich_sources(e.tables, e.groups, e.sources, e.roots)
    dump(a.out / 'late_evaluations.json', dict(schema='spire-expert-numeric-tables-v1', source_file='逐局汇总', source_sha256=None, tables=e.tables))
    full = dict(schema='spire-expert-source-manifest-v1', groups=e.groups, sources=[e.sources[k] for k in sorted(e.sources)])
    local = Path('local')
    local.mkdir(exist_ok=True)
    dump(local / 'late_sources_full.json', full)  # 逐文件清单体积大，只留本地核对，不入库
    dump(a.out / 'late_sources.json', slim_manifest(full['groups'], full['sources']))
    index_path = a.out / 'index.json'
    index = json.loads(index_path.read_text())
    new = ['unified_v4', 'unified_v5', 'late_evaluations', 'late_sources']
    index['files'] = [r for r in index['files'] if Path(r['path']).stem not in new]
    for name in new:
        path = a.out / (name + '.json')
        data = json.loads(path.read_text())
        index['files'].append(dict(path=path.as_posix(), schema=data['schema'], sha256=sha(path.read_bytes()), tables=len(data.get('tables', [])), date=None))
    index['fullrun_600']['files'] = sorted(set(index['fullrun_600']['files'] + ['results/unified_v4.json', 'results/unified_v5.json']))
    dump(index_path, index)


if __name__ == '__main__':
    main()
