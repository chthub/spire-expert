"""回归审计：逐项对照回包中的遗物计数与引擎快照。"""
from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

AUDIT = os.environ.get('STS2_BATCH_AUDIT')
TRIGGER = re.compile(r'→ 触发 ([^：\n]+)：([^\n；]+)')
COUNT = re.compile(r'计数(-?\d+)→(-?\d+)(?:×(\d+))?')


def verify_batch(items: list[tuple[Any, list[str]]], public: Any) -> dict[str, int]:
    """区分旧的跨项合并、已归因（应等于实际差）和引擎尚未归因。"""
    seen: set[str] = set()
    out = Counter({'calls': 1, 'items': len(items), 'old_cross_item': 0, 'unattributed': 0, 'checked': 0})
    for step, lines in items:
        text = '\n'.join(lines)
        assert not re.search(r'[：；，][；，]|[：；，](?:$|\n)', text), text
        labels: set[str] = set()
        rendered: Counter[str] = Counter()
        for label, payload in TRIGGER.findall(text):
            # 标签末尾的 ×N 是同一项内的归并次数；每条变动仍独立累计。
            label = re.sub(r'×\d+$', '', label)
            labels.add(label)
            for start, end, many in COUNT.findall(payload):
                rendered[label] += (int(end) - int(start)) * int(many or 1)
        if seen & labels:
            out['old_cross_item'] = 1
        seen.update(labels)
        old, new = (b.raw['player']['relics'] for b in (step.before, step.after))
        before = {r['id']: r.get('counter', 0) for r in old}
        after = {r['id']: r.get('counter', 0) for r in new}
        traced: Counter[str] = Counter()
        for event in step.events:
            if event['kind'] == 'trigger' and event['source']['kind'] == 'relic' and event['counter'] is not None:
                a, b = event['counter']
                traced[public.name('relics', event['source']['id'])] += b - a
        assert rendered == traced, (rendered, traced, text)
        for ident in before.keys() & after.keys():
            delta = after[ident] - before[ident]
            name = public.name('relics', ident)
            if name in rendered:
                assert rendered[name] == delta, (name, before[ident], after[ident], text)
                out['checked'] += 1
            elif delta:
                out['unattributed'] += 1
    return dict(out)


def record_batch(items: list[tuple[Any, list[str]]], public: Any) -> None:
    if AUDIT and len(items) > 1:
        with Path(AUDIT).open('a', encoding='utf-8') as f:
            f.write(json.dumps(verify_batch(items, public)) + '\n')
