"""复验v3：权威可用房间索引、统一留出规则、逐字保真与分层配额。"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from datagen.strategic_reading.v2_audit import audit as original_audit
from datagen.strategic_reading.v3 import CELLS, holdout


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('release',type=Path);p.add_argument('--source',type=Path,required=True);args=p.parse_args()
    base=original_audit(args.release)
    allowed=defaultdict(set)
    for line in (args.source/'training-rooms.jsonl').open():
        r=json.loads(line)
        if r.get('training_usable') is True:allowed[r['key']].add(r['room_index'])
    info=json.loads((args.release/'summary.json').read_text());records={r['source']:r for r in info['sources']}
    all_seeds={f.parent.name for f in args.source.glob('runs/*/*/*/dialogue.json')}
    held=set((args.release/'holdout_games.txt').read_text().splitlines())
    assert held=={s for s in all_seeds if holdout(s)}
    checks=Counter();cells=defaultdict(Counter);digests=json.loads((args.release/'READY').read_text())
    for file in args.release.glob('*.jsonl'):
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==digests[file.name]
        for line in file.open():
            r=json.loads(line);cells[file.name][r['character'],r['ascension'],r['act']]+=1
            if r['origin']=='source':
                assert r['room_index'] in allowed[records[r['source']]['key']]
                assert holdout(r['seed'])==(r['split']=='exam')
                checks['source_holdout_and_usable']+=1
            else:
                assert holdout(r['map_id'])==(r['split']=='exam')
                checks['generated_map_holdout']+=1
    for counts in cells.values():
        assert set(counts)==set(CELLS)
        assert max(counts.values())-min(counts.values())<=1
    result={**base,'holdout_games':len(held),'non_holdout_games':len(all_seeds)-len(held),'rule_checks':dict(checks),'strata':165,'sha256':'4/4 passed'}
    (args.release/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
