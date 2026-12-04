"""生成存档曲线、分界面表及平台判定；仅使用真实完成记录。"""
from release_config import path as release_path
import html
from train.sft.unified_curve_protocol import LOCAL, PUBLISH, dump, load
from train.sft.unified_data import lines
from train.sft.unified_report import combat_win, rate

def version_label(version, root=None):
    """仅改变对外名称，保留版本ID与历史过滤版曲线名称。"""
    root = LOCAL if root is None else root
    return '第 2.5 版' if version == 'v2' and 'unfiltered' in str(root) else version

def plateau(points, tolerance=0.01):
    if not points:
        raise ValueError('无曲线点')
    best = max((p['correct'] / p['n'] for p in points))
    return next((p for i, p in enumerate(points[:-1]) if all((q['correct'] / q['n'] >= best - tolerance for q in points[i:]))), None)

def svg(path, title, series, axis='step'):
    width, height = (960, 440)
    left, top, right, bottom = (65, 45, 930, 380)
    allpoints = [p for _, points in series for p in points]
    maximum = max((p[axis] for p in allpoints)) or 1

    def x(v):
        return left + (right - left) * v / maximum

    def y(v):
        return bottom - (bottom - top) * v
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', '<g font-family="sans-serif" font-size="14">', f'<text x="65" y="25">{html.escape(title)}</text>']
    for tick in (0, 0.2, 0.4, 0.6, 0.8, 1):
        s.extend([f'<path d="M{left} {y(tick)}H{right}" stroke="#ddd"/>', f'<text x="18" y="{y(tick) + 5}">{tick * 100:.0f}%</text>'])
    for tick in range(6):
        value = maximum * tick / 5
        label = f'{value / 1000000.0:.1f}M' if axis == 'tokens' else f'{value:.0f}'
        s.append(f'<text x="{x(value) - 15}" y="405">{label}</text>')
    for i, (label, points) in enumerate(series):
        color = ('#1765ad', '#ce4b24')[i % 2]
        d = ' '.join((f'{('M' if j == 0 else 'L')}{x(p[axis]):.1f} {y(p['correct'] / p['n']):.1f}' for j, p in enumerate(points)))
        s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        s.append(f'<text x="{600 + i * 130}" y="25" fill="{color}">{label}</text>')
        for p in points:
            s.append(f'<circle cx="{x(p[axis]):.1f}" cy="{y(p['correct'] / p['n']):.1f}" r="3" fill="{color}"><title>{label} step{p['step']}: {p['correct']}/{p['n']}</title></circle>')
    s.extend(['<text x="400" y="432">' + ('累计输入token' if axis == 'tokens' else '统一训练更新步数') + '</text>', '</g></svg>'])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(s) + '\n')

def main():
    models = load(LOCAL / 'models.json')
    tokens = load(LOCAL / 'training-tokens.json')
    records = {}
    initial = list(lines(LOCAL / 'initial/offline.jsonl'))
    for model in models:
        root = LOCAL / model['id']
        if not (root / 'done.json').exists():
            continue
        rows = list(lines(root / 'offline.jsonl'))
        battle = load(root / 'combat/summary.json')
        tasks = {}
        for task in ('teacher', 'page', 'map', 'knowledge'):
            part = [r for r in rows if r['task'] == task]
            tasks[task] = {'correct': sum((r['correct'] for r in part)), 'n': len(part)}
        tasks['combat'] = {'correct': sum((combat_win(r) for r in battle)), 'n': len(battle)}
        classes = {}
        for category in sorted({r['subtype'] for r in rows if r['task'] == 'teacher'}):
            part = [r for r in rows if r['task'] == 'teacher' and r['subtype'] == category]
            classes[category] = {'correct': sum((r['correct'] for r in part)), 'n': len(part)}
        records[model['id']] = model | {'tokens': tokens[model['version']][str(model['step'])]['input_tokens'], 'tasks': tasks, 'classes': classes}
    out = ['# 两版存档的训练后补测曲线', '', '清单固定：局外21,488调用，读页／读图／知识各500题，局内100场。各点分母相同，末步与起点从原全量结果筛选复用。曲线为训练后补测，不回填为开训前决策。', '', '平台定义：后续全部观测存档距该版最高严格一致率均不超过1个百分点的最早存档；分母为同一21,488调用。未完成整版全部存档时不下平台结论。', '', '| 版本 | 步数 | 累计输入token | 示范严格一致 | 读页 | 读图 | 局内 | 知识 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in records.values():
        out.append('| ' + ' | '.join([version_label(r['version']), str(r['step']), str(r['tokens']), *[rate(r['tasks'][t]['correct'], r['tasks'][t]['n']) for t in ('teacher', 'page', 'map', 'combat', 'knowledge')]]) + ' |')
    conclusions = {}
    for version in ('v1', 'v2'):
        expected = [m for m in models if m['version'] == version]
        done = [records[m['id']] for m in expected if m['id'] in records]
        if len(done) == len(expected):
            points = [{'step': r['step'], 'tokens': r['tokens'], **r['tasks']['teacher']} for r in done]
            p = plateau(points)
            conclusions[version] = p
            if p is None:
                out.extend(['', f'{version_label(version)}尚未观察到满足定义的稳定平台。'])
            else:
                out.extend(['', f'{version_label(version)}最早观测到接近平台：step {p['step']}，累计输入 {p['tokens']:,} token，严格一致 {rate(p['correct'], p['n'])}。'])
    plots = LOCAL / 'plots'
    for task in ('teacher', 'page', 'map', 'knowledge', 'combat'):
        series = []
        for version in ('v1', 'v2'):
            base = [r for r in initial if r['task'] == task] if task != 'combat' else []
            if task == 'combat':
                b = load(LOCAL / 'initial/combat/summary.json')
                point = {'correct': sum((combat_win(r) for r in b)), 'n': 100}
            else:
                point = {'correct': sum((r['correct'] for r in base)), 'n': len(base)}
            points = [{'step': 0, 'tokens': 0, **point}] + [{'step': r['step'], 'tokens': r['tokens'], **r['tasks'][task]} for r in records.values() if r['version'] == version]
            series.append((version_label(version), points))
        for axis in ('step', 'tokens'):
            filename = f'{task}-{axis}.svg'
            svg(plots / filename, task + '正确率', series, axis)
            out.extend(['', f'![{task}-{axis}](plots/{filename})'])
    categories = sorted({c for r in records.values() for c in r['classes']})
    for category in categories:
        out.extend(['', f'## 界面 {category}', '', '| 版本 | 步数 | 严格一致 |', '| --- | --- | --- |'])
        series = []
        for version in ('v1', 'v2'):
            points = []
            for r in records.values():
                if r['version'] != version:
                    continue
                p = r['classes'][category]
                out.append(f'| {version_label(version)} | {r['step']} | {rate(p['correct'], p['n'])} |')
                points.append({'step': r['step'], 'tokens': r['tokens'], **p})
            if points:
                series.append((version_label(version), points))
        if series:
            filename = f'teacher-{category}.svg'
            svg(plots / filename, category + '严格一致', series)
            out.extend(['', f'![{category}](plots/{filename})'])
    dump(LOCAL / 'summary.json', {'records': records, 'plateau': conclusions, 'complete': len(records) == len(models)})
    (LOCAL / 'curves.md').write_text('\n'.join(out) + '\n')
    PUBLISH.mkdir(parents=True, exist_ok=True)
    print({'completed': len(records), 'expected': len(models), 'plateau': conclusions}, flush=True)
