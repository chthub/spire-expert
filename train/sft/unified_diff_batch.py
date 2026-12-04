"""相同600开局上的决策差异CPU流水线；各阶段至多3个worker，给每个原生宿主的bwrap与dotnet留出进程配额。"""

from release_config import path as release_path

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from train.sft.unified_diff_extract import load
from train.sft.unified_v2_protocol import dump

LOCAL = release_path('UNIFIED_DIFF_BATCH_LOCAL_UNIFIED_DECISION_V2', 'local/unified-decision-v2')
V1 = release_path('UNIFIED_DIFF_BATCH__LOCAL_SHARE_STS2_TRAIN_UNIFIED_V1_BALANCED', 'local/sts2-train/unified-v1-balanced')
V2 = release_path('UNIFIED_DIFF_BATCH_LOCAL_UNIFIED_V2', 'local/unified-v2')
NEW = release_path('UNIFIED_DIFF_BATCH_LOCAL_UNIFIED_V2_UNFILTERED', 'local/unified-v2-unfiltered')
OLD = release_path('UNIFIED_DIFF_BATCH_OUTPUTS_COMBAT_27B_UNIFIED_V1_BALANCED_DECISION_DIFF', 'outputs/training-27b/unified-v1-balanced/decision-diff').resolve()


def compact(variant):
    out = LOCAL / variant / 'analysis'
    if not out.exists():
        return
    for source in out.glob('*.json'):
        if source.is_symlink() or source.name in ('first-divergence.json', 'a10-lost-bosses.json', 'verification.json'):
            continue
        payload = source.read_bytes()
        row = json.loads(payload)
        if 'sides' not in row:
            continue
        target = Path(str(source) + '.gz')
        temporary = Path(str(target) + '.partial')
        with gzip.open(temporary, 'wb', compresslevel=1) as stream:
            stream.write(payload)
        temporary.replace(target)
        source.unlink()


def run(variant):
    compact(variant)
    root = LOCAL/variant/'view'; out = LOCAL/variant/'analysis'
    root.mkdir(parents=True, exist_ok=True);out.mkdir(parents=True, exist_ok=True)
    model = {'v1':V2/'eval/v1', 'v2':V2/'eval/final', 'unfiltered':NEW/'eval/final'}[variant]
    offline = V1/'eval/final/offline.jsonl' if variant=='v1' else model/'offline.jsonl'
    for source,target in [(V2/'live-jobs.json',root/'live-jobs.json'),(V1/'eval-targets.jsonl',root/'eval-targets.jsonl'),(V2/'live',root/'live'),(model/'live',root/'eval/final/live'),(offline,root/'eval/final/offline.jsonl')]:
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(source,target_is_directory=source.is_dir())
    jobs=load(root/'live-jobs.json')
    assert len(jobs)==600 and len({j['key'] for j in jobs})==600
    if variant=='v1':
        for j in jobs:
            source=OLD/(j['key']+'.json');target=out/source.name
            if source.exists() and not target.exists() and not Path(str(target)+'.gz').exists():shutil.copyfile(source,target)
        if not (out/'holdout.jsonl').exists():shutil.copyfile(OLD/'holdout.jsonl',out/'holdout.jsonl')
        if not (out/'engine-equivalence-v2').exists():(out/'engine-equivalence-v2').symlink_to(OLD/'engine-equivalence-v2',target_is_directory=True)
        for side in ('teacher','model'):
            for j in jobs:
                source=OLD/'replay-v2'/side/j['key'];target=out/'replay-v2'/side/j['key']
                if (source/'potion-audit.json').exists() and not target.exists():
                    target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(source,target_is_directory=True)
    else:
        teacher=LOCAL/'v1/analysis/replay-v2/teacher';target=out/'replay-v2/teacher'
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(teacher,target_is_directory=True)
    env=os.environ|{'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','STS2_DIFF_ROOT':str(root),'STS2_DIFF_LIVE':str(V2/'live'),'STS2_DIFF_OUT':str(out),'STS2_DIFF_WORKERS':'3','AD_JSON_LOCAL_MIRROR':'local/mapping.json'}
    for stage in ('extract','holdout','engine','replay','live'):
        if (out/(stage+'.done')).exists():continue
        if variant=='v1' and stage=='holdout':continue
        with (out/(stage+'.log')).open('ab') as stream:
            subprocess.run([sys.executable,'-u','-m','train.sft.unified_diff_'+stage],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        (out/(stage+'.done')).write_text('done\n')
    from train.sft.unified_data import lines
    outcomes={side:0 for side in ('teacher','model')}
    for j in jobs:
        pair=load(out/(j['key']+'.json'))
        for side,group in pair['sides'].items():
            for row in group['decisions']:
                assert row['action'] is not None and row['choices'][row['native_action']]==row['action']
            assert load(out/'replay-v2'/side/j['key']/'potion-audit.json')['replay_equal']
            outcomes[side]+=int(group['result']['win'])
    first=load(out/'first-divergence.json')
    assert len(first)==600 and all(r['strict_same_state'] or r.get('automatic_reward_mismatch_verified') for r in first)
    hold=list(lines(out/'holdout.jsonl'));assert len(hold)==21488
    strict=sum(r['strict'] for r in hold)
    assert strict==sum(r['correct'] for r in lines(offline) if r['task']=='teacher')
    candidates=[r for r in hold if r.get('engine_candidate') and not r['equivalent']]
    for row in candidates:
        proof=load(out/'engine-equivalence-v2'/(hashlib.sha256(row['id'].encode()).hexdigest()+'.json'))
        assert proof['validated'] and proof['entry_tools_mode']
    dump(out/'verification.json',{'status':'verified','variant':variant,'jobs':600,'outcomes':outcomes,'holdout':21488,'strict':strict,'engine_candidates':len(candidates),'first_divergences_same_state':sum(r['strict_same_state'] for r in first),'automatic_reward_state_unaligned':sum(not r['strict_same_state'] for r in first)})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--variants',default='v1,v2');args=p.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    with (LOCAL/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for variant in args.variants.split(','):run(variant)


if __name__=='__main__':main()
