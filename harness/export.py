"""将一场 JSONL 导出为离线浏览页。"""
import argparse
import json
from html import escape
from pathlib import Path


def export(rows):
    def pretty(value):
        return escape(json.dumps(value, ensure_ascii=False, indent=2))

    head, final = rows[0], rows[-1]
    blocks = ['<!doctype html><meta charset="utf-8"><title>战斗轨迹</title>',
              '<style>body{max-width:80em;margin:2em auto}pre{white-space:pre-wrap}</style>',
              f'<h1>{escape(head["entry"])}</h1><pre>{pretty(final)}</pre>']
    for row in rows:
        if row['type'] != 'request':
            continue
        blocks.append(f'<h2>{escape(row["round"])} · 请求 {row["number"]} · {escape(row["stop"])}</h2>')
        for key, title in [('messages', '实际请求消息'), ('tools', '工具定义'), ('wire', '接口响应原文')]:
            if key in row:
                blocks.append(f'<details><summary>{title}</summary><pre>{pretty(row[key])}</pre></details>')
        blocks.append(f'<pre>{pretty(row.get("call"))}\n{escape(row.get("return", ""))}</pre>')
    return '\n'.join(blocks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text(encoding='utf-8').splitlines()]
    args.output.write_text(export(rows), encoding='utf-8')


if __name__ == '__main__':
    main()
