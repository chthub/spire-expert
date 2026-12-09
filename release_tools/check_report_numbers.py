"""Find exact ratio/percentage evidence for every number in release prose."""
import argparse
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, TypedDict


class NumberRow(TypedDict):
    file: str
    line: int
    number: str
    kind: str
    evidence: list[dict[str, Any]]


class CheckResult(TypedDict):
    checked: int
    matched: int
    unmatched: list[NumberRow]
    numbers: list[NumberRow]
    match_scope: str

NUMBER = re.compile(r'(?<![0-9.])(?P<a>\d[\d,]*(?:\.\d+)?)\s*(?:(?:/|／)\s*(?P<b>\d[\d,]*(?:\.\d+)?)|(?P<p>%|％))')


def tokens(text):
    for match in NUMBER.finditer(text):
        a = str(Decimal(match['a'].replace(',', '')).normalize())
        b = str(Decimal(match['b'].replace(',', '')).normalize()) if match['b'] else None
        yield ('ratio', a, b) if b is not None else ('percent', a), match


def evidence(directory):
    index = {}
    def visit(value, file, path, source):
        if isinstance(value, dict):
            source = value.get('source', source)
            for key, child in value.items():
                visit(child, file, path + '/' + str(key), source)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, file, path + '/' + str(i), source)
        elif isinstance(value, str):
            for key, _ in tokens(value):
                row = dict(file=str(file), json_pointer=path, provenance=source)
                index.setdefault(key, []).append(row)
    for file in sorted(Path(directory).glob('*.json')):
        visit(json.loads(file.read_text()), file, '', None)
    return index


def check(documents, directory) -> CheckResult:
    index = evidence(directory)
    rows: list[NumberRow] = []
    for file in map(Path, documents):
        in_code = False
        for line, text in enumerate(file.read_text().splitlines(), 1):
            if text.lstrip().startswith('```'):
                in_code = not in_code
                continue
            if in_code:  # example pages and commands, not reported results
                continue
            for key, match in tokens(text):
                rows.append(NumberRow(file=str(file), line=line, number=match.group(), kind=key[0], evidence=index.get(key, [])))
    return CheckResult(checked=len(rows), matched=sum(bool(r['evidence']) for r in rows), unmatched=[r for r in rows if not r['evidence']], numbers=rows, match_scope='Exact numeric equality; candidates retain table/row JSON pointers. Check the surrounding prose for semantic agreement.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--documents', nargs='+', default=['README.md', 'docs/REPORT.md'])
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = check(args.documents, args.results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'numbers'}, ensure_ascii=False))
    return int(bool(result['unmatched']))


if __name__ == '__main__':
    raise SystemExit(main())
