"""检查全部捕获页面的牌面名、资格引用，以及实际对话中的内部标记。"""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_card_refs import deck_names
from strategic_json_host import W
from strategic_reference_audit import audit

MARKERS = ('沿用未列字段', '逐项沿用', '标题沿用', '选项沿用', '移除字段', '当前决策更新', '可升级目标有')


def check_source(base):
    counts = Counter()
    errors = []
    panel = json.loads((base / 'source150-panel.json').read_text())
    for job in panel:
        cross = job['character'] in {'IRONCLAD', 'NECROBINDER'}
        engine = W / ('out/strategic-host-xver7/engine' if cross else 'upstream/game-v0.111.0/engine')
        adapter = NativeStrategicAdapter(W / 'out/game/res/localization/zhs', vocabulary=tuple((engine / 'catalog/vocab.txt').read_text().splitlines()))
        with gzip.open(base / 'raw' / job['key'] / 'decisions.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                counts['pages'] += 1
                counts[row['decision']] += 1
                try:
                    cards = [adapter.raw_card(card, detail) for card, detail in zip(row['state']['run']['deck'], row['public_details']['deck'], strict=True)]
                    names = deck_names(adapter.builder, cards)
                    surface = None
                    if row['decision'] != 'MAP':
                        game = NativeStrategicGame(None, adapter, lambda step, row=row: row)
                        surface = game.surface()
                        assert surface.deck_names == names
                        counts['rendered_nonmap_pages'] += 1
                    assert len(cards) == len(names)
                    fingerprints = [json.dumps(adapter.builder._card(card), ensure_ascii=False, sort_keys=True) for card in cards]
                    by_name = {}
                    for name, fingerprint in zip(names, fingerprints, strict=True):
                        assert name
                        assert name not in by_name or by_name[name] == fingerprint, f'同名异牌面: {name}'
                        by_name[name] = fingerprint
                        counts['card_instances'] += 1
                    if surface is not None:
                        eligible = {root for group in surface.target_roots for root in group}
                        eligible.update(surface.upgrade_roots)
                        eligible.update(a['deck_idx'] for a in surface.actions if a['action'] == 'shop_remove_card')
                        assert all(0 <= root < len(names) and names[root] for root in eligible)
                        summary = surface.snapshot.get('概要', '').rsplit('|', 1)[-1]
                        assert all(name in summary for name in names), '目标名与牌组行不一致'
                        counts['eligible_instances'] += len(eligible)
                except Exception as error:  # noqa: BLE001 -- 所有失败逐条列出，不能跳过页面。
                    errors.append({'game': job['key'], 'step': row['step'], 'page': row['decision'], 'error': repr(error)})
        print(json.dumps({'checked_source':job['key'],'pages':counts['pages'],'errors':len(errors)},ensure_ascii=False),flush=True)
    return {'counts': dict(counts), 'errors': errors}


def check_runs(root):
    references = Counter()
    errors = []
    pages = turns = 0
    viewers = sorted(root.glob('*/viewer.json'))
    for path in viewers:
        viewer = json.loads(path.read_text())
        counts, failures = audit(viewer, str(path))
        references.update(counts)
        errors.extend(failures)
        for room in viewer['rooms']:
            for turn in room['turns']:
                turns += 1
                pages += turn['role'] == 'user'
                for marker in MARKERS:
                    if marker in turn['text']:
                        errors.append({'file': str(path), 'floor': room['floor'], 'marker': marker})
    return {'games': len(viewers), 'pages': pages, 'turns': turns, 'references': dict(references), 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, action='append', default=[])
    parser.add_argument('--runs', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.source and not args.runs:
        parser.error('至少提供一组捕获页或实际执行目录')
    result = {'sources': {str(base): check_source(base) for base in args.source}, 'runs': {str(root): check_runs(root) for root in args.runs}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    assert all(not part['errors'] for group in result.values() for part in group.values())


if __name__ == '__main__':
    main()
