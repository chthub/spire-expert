"""重放两条截断轨迹，判断记录缺失、宿主卡住或策略循环；不修改冻结策略。"""

from release_config import path as release_path
import gzip
import json
import os
from itertools import pairwise
from pathlib import Path

from strategic_json_host import JsonHost
from strategic_state_diff import field_differences

D=release_path('STRATEGIC_TEACHER_UNKNOWN_RUNS_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')
W=release_path('STRATEGIC_TEACHER_UNKNOWN_RUNS_LOCAL_ALPHADEFECT', 'local/alphadefect')


def saved(host):
    return {key:value for key,value in host.json('strategic_checkpoint').items() if key not in {'start_time','run_time','save_time','win_time'}}


def main():
    os.environ['AD_JSON_LOCAL_MIRROR']='local/mapping.json'
    results=[]
    for seed in ['R801_100028','R801_100109']:
        key='train-REGENT-A00-'+seed
        with gzip.open(D/'native'/key/'replay.jsonl.gz','rt') as stream:
            header=json.loads(next(stream));replay=[json.loads(line) for line in stream]
        last=replay[-1];begin=len(replay)-1
        while begin and replay[begin-1]==last:begin-=1
        host=JsonHost(key+'-unknown-diagnosis',W/'out/strategic-host-v8/native/Sts2Headless.dll')
        checkpoints=[]
        try:
            host.request({'op':'reset','mode':'run','character':'REGENT','seed':seed,'ascension':0,'obs_format':20,'labels':True,'snapshots':True,'route_summary':True,'loop_cut':False,'stall_turns':0})
            for index,record in enumerate(replay[:begin+101]):
                host.request({'op':'step','action':record['a']})
                if index in {begin-1,begin,begin+1,begin+9,begin+99}:
                    state=saved(host);checkpoints.append({'after_steps':index+1,'state':state,'public_state':host.json('state')})
        finally:host.close()
        differences=[field_differences(a['state'],b['state']) for a,b in pairwise(checkpoints)]
        unchanged=bool(differences) and all(not value for value in differences[1:])
        result={'key':key,'header':header,'recorded_actions':len(replay),'same_action_tail_start':begin,'same_action_tail_length':len(replay)-begin,'repeated_action':last,'replayed_complete_prefix':True,'reason':'卡住：重复动作不推进非计时存档状态' if unchanged else '重复动作时状态仍变化，需进一步区分策略循环','unchanged':unchanged,'checkpoint_differences':differences,'checkpoints':checkpoints}
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in {'checkpoints','checkpoint_differences'}},ensure_ascii=False),flush=True)
    path=D/'reports/ad13';path.mkdir(parents=True,exist_ok=True)
    (path/'unknown-native-runs.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
