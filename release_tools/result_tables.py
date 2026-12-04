"""将指定Markdown数字表转为可追溯JSON；不读取或导出对局轨迹。"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

NUMBER = re.compile(r'(?<![\w.])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?')
RATIO = re.compile(r'(?<![\d.])(-?\d[\d,]*)\s*/\s*(\d[\d,]*)(?![\d.])')


def cell(raw: str, source: dict[str, Any]) -> dict[str, Any]:
    values = []
    for match in NUMBER.finditer(raw):
        token = match.group().replace(',', '').replace('−', '-')
        value = float(token) if any(x in token.lower() for x in ('.', 'e')) else int(token)
        values.append(dict(value=value, literal=match.group(), source=source))
    ratios = [dict(numerator=int(a.replace(',', '')), denominator=int(b.replace(',', '')), source=source) for a,b in RATIO.findall(raw)]
    output: dict[str, Any] = dict(raw=raw, numbers=values, ratios=ratios)
    outcome = re.fullmatch(r'(True|False)／(\d+)', raw)
    if outcome:
        output['outcome'] = outcome[1] == 'True'
        output['final_floor'] = int(outcome[2])
    return output


def extract(path: Path, source_name: str, selected: set[int], summary_lines: int = 0) -> dict[str, Any]:
    data = path.read_bytes()
    lines = data.decode().splitlines()
    headings: dict[int, str] = {}
    tables = []
    index = 0
    ordinal = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            headings = {k:v for k,v in headings.items() if k < level}
            headings[level] = line.lstrip('#').strip()
        if not line.startswith('|'):
            index += 1
            continue
        ordinal += 1
        start = index
        block = []
        while index < len(lines) and lines[index].startswith('|'):
            block.append(lines[index])
            index += 1
        if selected and ordinal not in selected:
            continue
        columns = [c.strip() for c in block[0].removeprefix('|').removesuffix('|').split('|')]
        title = ' / '.join(headings.values()) + f' / 表{ordinal}'
        rows = []
        for offset, line in enumerate(block[1:], 1):
            parts = [c.strip() for c in line.removeprefix('|').removesuffix('|').split('|')]
            if all(re.fullmatch(r':?-+:?', part) for part in parts):
                continue
            if len(parts) != len(columns):
                raise ValueError(f'表{ordinal}第{start+offset+1}行列数不一致')
            cells = []
            for column, raw in zip(columns, parts, strict=True):
                source = dict(file=source_name, table=title, line=start+offset+1, column=column)
                cells.append(cell(raw, source))
            rows.append(dict(cells=cells))
        tables.append(dict(title=title, ordinal=ordinal, columns=columns, rows=rows, source_file=source_name, source_line=start+1))
    if selected != {t['ordinal'] for t in tables} and selected:
        raise ValueError('指定表号未全部找到')
    if summary_lines:
        title = f'报告开头{summary_lines}行（转换为指标表）'
        rows = [dict(cells=[cell(line, dict(file=source_name, table=title, line=i+1, column='指标及比较'))]) for i,line in enumerate(lines[:summary_lines])]
        tables.insert(0, dict(title=title, ordinal=0, columns=['指标及比较'], rows=rows, source_file=source_name, source_line=1))
    return dict(schema='spire-expert-numeric-tables-v1', source_file=source_name, source_sha256=hashlib.sha256(data).hexdigest(), tables=tables)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--source-name', required=True, help='报告来源别名与相对文件名，不填本机绝对路径')
    p.add_argument('--tables', default='', help='逗号分隔的1起表号；省略纳入全部表')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--summary-lines', type=int, default=0, help='额外纳入报告开头若干行作为指标表')
    a = p.parse_args()
    if Path(a.source_name).is_absolute():
        p.error('--source-name须为相对来源名')
    selected = {int(x) for x in a.tables.split(',') if x}
    result = extract(a.input, a.source_name, selected, a.summary_lines)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
