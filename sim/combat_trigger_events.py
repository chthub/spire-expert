"""合并历史事件与触发摘要；归因只使用引擎在事件写入时记录的来源。"""
from __future__ import annotations

from collections import defaultdict
from typing import Any


def events_since(manager: Any, event_offset: int, trigger_offset: int) -> tuple[list[dict[str, Any]], int, int]:
    rows = manager.combat_log()
    traces = manager.combat_triggers() if hasattr(manager, 'combat_triggers') else []
    end = len(rows)
    if end < event_offset or len(traces) < trigger_offset:
        raise RuntimeError('战斗事件记录中断')
    by_pos: dict[int, list[dict[str, Any]]] = defaultdict(list)
    render_scopes: set[int] = set()
    extra_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i in range(trigger_offset, len(traces)):
        trace = traces[i]
        start, stop = trace['start'], trace['end']
        if not event_offset <= start <= stop <= end:
            raise RuntimeError('触发范围越过已结算的动作')
        # 主动牌、药水和招式保留原有正文；恢复选择时则显式显示来源。
        if (trace['source']['kind'] not in {'card', 'potion', 'move'} or trace['choice']
                or trace['source']['id'] == 'DEBT' and any(row['kind'] == 'gold_changed' for _, row in trace.get('extra', ()))):
            render_scopes.add(i)
            by_pos[start].append({'kind': 'trigger', 'trigger_id': i, **trace})
        for at, row in trace.get('extra', ()):
            row['trigger_source'] = {**trace['source'], 'scope': i}
            row['side'] = trace['side']
            if i in render_scopes:
                row['trigger_id'] = i
            extra_rows[at].append(row)
    for row in rows[event_offset:]:
        if source := row.get('trigger_source'):
            scope = source['scope']
            if not trigger_offset <= scope < len(traces):
                raise RuntimeError('事件来源越过已结算的动作')
            if scope in render_scopes:
                row['trigger_id'] = scope
    result = []
    for n in range(event_offset, end + 1):
        result.extend(by_pos.get(n, ()))
        result.extend(extra_rows.get(n, ()))
        if n < end:
            result.append(rows[n])
    return result, end, len(traces)