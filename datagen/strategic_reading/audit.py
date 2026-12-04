"""从最终题面重新取牌面及商店字段，独立于原生快照生成路径。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sim.compact_view import parse_compact_text

REASONS = ('买不起', '药栏已满', '已售出', '不可购买')


def value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def actual_value(row):
    kind = row['subtype']
    if not kind.startswith(('牌面_', '商店_')) or kind in {'商店_买得起集合', '商店_移除已使用', '商店_移除价格', '商店_移除服务'}:
        return False, None
    body, display = row['messages'][0]['content'].rsplit('\n', 1)
    prompt = row.get('question', display)
    state = parse_compact_text(body)['公开局面']
    decision = state['当前决策']
    shelf = re.search(r'货架([0-9]+)', prompt)
    if shelf:
        number = int(shelf[1])
        line = decision['货架'][number]
    else:
        reward = re.search(r'奖励([0-9]+)的第([0-9]+)张', prompt)
        if not reward:
            return False, None
        group, index = map(int, reward.groups())
        line = next(iter(decision['奖励'][group].values()))[index-1].split(' ', 1)[1]
    name = line.partition('（')[0].partition(', $')[0]
    metadata = line.partition('（')[2].partition('）')[0].split('·')
    reason = '已售出' if name == '已售出' else next((r for r in REASONS if re.search('（[^）]*' + r + '[^）]*）', line)), None)
    if kind == '商店_名称':
        return True, name
    if kind == '商店_价格':
        price = re.match(r'[0-9]+', line.partition(', $')[2])
        assert price is not None
        return True, int(price[0])
    if kind == '商店_可购买':
        return True, reason is None
    if kind in {'商店_不可购买原因', '商店_禁用解释'}:
        return True, reason
    if kind == '商店_条目类型':
        if name == '已售出':
            return True, None
        return True, '药水' if any('药水' in m for m in metadata) else '遗物' if any('遗物' in m for m in metadata) else '卡牌'
    if kind == '牌面_名称':
        return True, name
    if kind == '牌面_费用':
        fee = metadata[0].removesuffix('费')
        return True, int(fee) if fee.isdigit() else fee
    if kind == '牌面_类型':
        return True, metadata[1]
    if kind == '牌面_稀有度':
        return True, metadata[2]
    if kind == '牌面_关键词':
        return True, [word for part in metadata[3:] for word in part.split('、')]
    if kind == '牌面_效果说明':
        text = line.partition('：')[2]
        for r in REASONS:
            text = text.removesuffix('（' + r + '）')
        return True, text
    return False, None


def audit(release) -> dict[str, Any]:
    checked = Counter()
    failures = []
    all_ids = set()
    all_inputs = set()
    for file in sorted(release.glob('*.jsonl')):
        with file.open() as stream:
            for line in stream:
                row = json.loads(line)
                assert row['id'] not in all_ids
                assert row['messages'][0]['content'] not in all_inputs
                all_ids.add(row['id'])
                all_inputs.add(row['messages'][0]['content'])
                tested, actual = actual_value(row)
                if tested:
                    checked[row['subtype']] += 1
                    if actual != value(row['messages'][1]['content']):
                        failures.append({'file': file.name, 'id': row['id'], 'subtype': row['subtype'], 'expected': row['messages'][1]['content'], 'from_page': actual, 'question': row.get('question')})
    return {'rows': len(all_ids), 'checked': dict(checked), 'failures': failures}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('release', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.release)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({'rows': result['rows'], 'checked': sum(result['checked'].values()), 'failures': len(result['failures'])}))


if __name__ == '__main__':
    main()
