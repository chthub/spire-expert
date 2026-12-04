"""保留严格失败，并检查是否出现revision7未覆盖的差异字段或编译失败原因。"""
import gzip
import json
import re
from collections import Counter
from pathlib import Path

KNOWN = json.loads(Path(__file__).with_name('strategic_teacher_known_paths.json').read_text())
KNOWN_ERRORS = {
    'ValueError: 用药前药栏发生变化，需按领取与用药停点拆段',
    'ValueError: 待选择缺少原过程可对应目标',
}
ENCHANTED_FLOOR = '/map_point_history/*/*/player_stats/*/cards_enchanted/*/card/floor_added_to_deck'


def audit(folder):
    counts = Counter()
    unknown = []
    records = None
    for row in json.loads((folder/'audit.json').read_text()):
        if row['status'] == 'equal':
            continue
        if row['status'] == 'error':
            reason = row.get('reason')
            if reason in KNOWN_ERRORS:
                counts[reason] += 1
            else:
                unknown.append(row)
            continue
        paths = {re.sub(r'/\d+(?=/|$)', '/*', diff['path']) for diff in row['differences']}
        new = paths-set(KNOWN['paths'])
        if new == {ENCHANTED_FLOOR}:
            # 同完整公开牌面绑定不同物理实例，连带记录不同的取得楼层；仍严格失败。
            if records is None:
                with gzip.open(folder/'decisions.jsonl.gz', 'rt') as stream:
                    records = {r['step']:r for line in stream if (r:=json.loads(line))}
            indices = [int(match[1]) for diff in row['differences'] if (match:=re.fullmatch(r'/players/0/deck/(\d+)/enchantment', diff['path']))]
            deck = records[row['start']]['public_details']['deck']
            if len(indices)==2 and deck[indices[0]]==deck[indices[1]]:
                counts['同完整公开牌面实例位置及取得楼层'] += 1
                continue
        if new:
            unknown.append(row)
        else:
            counts['既往差异字段组合（严格失败保留）'] += 1
    return {'known_pattern_counts':dict(counts), 'unclassified':unknown}
