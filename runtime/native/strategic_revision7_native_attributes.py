"""补查公开引擎数值：相同渲染牌面不能吞掉不同费用、升级、重放或变量。"""

from release_config import path as release_path
import gzip
import json
from collections import Counter
from pathlib import Path

from sim.native_strategic import NativeStrategicAdapter
from strategic_json_host import W

BASES = [W / 'out/strategic-pages/revision4/capture-v7', release_path('STRATEGIC_REVISION7_NATIVE_ATTRIBUTES_LOCAL_LOCAL_STRATEGIC_REVISION7_CAPTURE40', 'local/local-strategic-revision7-capture40')]
OUT = release_path('STRATEGIC_REVISION7_NATIVE_ATTRIBUTES_LOCAL_NATIVE_ATTRIBUTES_JSON', 'local/native-attributes.json')


def key(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def main():
    adapter = NativeStrategicAdapter(W / 'out/game/res/localization/zhs')
    cache = {}
    counts = Counter()
    errors = []
    for base in BASES:
        for job in json.loads((base / 'source150-panel.json').read_text()):
            with gzip.open(base / 'raw' / job['key'] / 'decisions.jsonl.gz', 'rt') as stream:
                for line in stream:
                    row = json.loads(line)
                    counts['pages'] += 1
                    groups = {}
                    for card, detail in zip(row['state']['run']['deck'], row['public_details']['deck'], strict=True):
                        raw = adapter.raw_card(card, detail)
                        raw_key = key(raw)
                        if raw_key not in cache:
                            cache[raw_key] = key(adapter.builder._card(raw))
                        rendered = cache[raw_key]
                        properties = key({'upgrade_level': detail.get('CurrentUpgradeLevel', card.get('up', 0)), 'cost': detail.get('cost', card.get('cost')), 'replay': detail.get('BaseReplayCount', card.get('replay', 0)), 'variables': {name: {'base': value.get('base_value'), 'value': value.get('value')} for name, value in detail.get('variables', {}).items()}})
                        counts['card_instances'] += 1
                        if rendered in groups and groups[rendered] != properties:
                            errors.append({'key': job['key'], 'step': row['step'], 'card': card['id'], 'rendered': json.loads(rendered), 'first_properties': json.loads(groups[rendered]), 'other_properties': json.loads(properties)})
                        groups[rendered] = properties
            print(json.dumps({'key': job['key'], 'cards': counts['card_instances'], 'errors': len(errors)}), flush=True)
    OUT.write_text(json.dumps({'counts': dict(counts), 'errors': errors}, ensure_ascii=False, indent=2) + '\n')
    assert not errors


if __name__ == '__main__':
    main()
