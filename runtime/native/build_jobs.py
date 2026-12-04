"""五角色各4个既定评测开局。"""

from release_config import path as release_path
import json
from pathlib import Path
W=Path(__file__).resolve().parents[1]
rows=json.loads(release_path('BUILD_JOBS_LOCAL_ENTRIES_JSON', 'local/entries.json').read_text())
jobs=[{'key':f'{r["character"]}-A10-{r["seed"]}','character':r['character'],'seed':r['seed'],'ascension':10,'profile':'native','loop_cut':False,'stall_turns':0} for r in rows if r['index']<4]
S=release_path('BUILD_JOBS_LOCAL_SEEDS', 'local/seeds')
for role,pool in [('IRONCLAD','R1'),('NECROBINDER','RV1')]:
    for seed in json.loads((S/f'{pool}.json').read_text())['seeds'][:4]:
        jobs.append({'key':f'{role}-A10-{seed}','character':role,'seed':seed,'ascension':10,'profile':'xver','loop_cut':True,'stall_turns':20})
assert len(jobs)==20
(W/'out/jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2)+'\n')
