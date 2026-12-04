"""指定真实入口重放净奖励调用，逐字段对原生原过程终态。"""
import gzip
import json
from pathlib import Path

from strategic_json_host import JsonHost,W
from strategic_net_plan import net_reward_arguments
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_tools import dispatch

BASE=W/'out/strategic-pages/revision4/capture-v7'
KEY='source-SILENT-VW9W4MSPL9'
folder=BASE/'raw'/KEY
result=json.loads((folder/'result.json').read_text())
with gzip.open(result['replay'],'rt') as stream:
    header=json.loads(next(stream))
    replay=[json.loads(line) for line in stream]
with gzip.open(folder/'decisions.jsonl.gz','rt') as stream:
    records=[json.loads(line) for line in stream]
start=177
first=next(row for row in records if row['step']>=start)
end=next(row for row in records if row['step']>start and not row['public_details'].get('reward_items') and row['decision'] not in {'REWARDS','CARD_REWARD'})
rows=[row for row in records if start<=row['step']<end['step']]
host=JsonHost('reward-net-177-v8')
baseline=JsonHost('reward-net-177-v8-baseline')
try:
    host.obs({'op':'reset','mode':'run','character':result['character'],'seed':result['seed'],'ascension':result['ascension'],'obs_format':23,'labels':True,'snapshots':True,'route_summary':True,'loop_cut':False,'stall_turns':0})
    for row in replay[:start]:
        host.obs({'op':'step','action':row['a']})
    factory=lambda step:host.public_row(KEY,result['character'],result['ascension'],result['seed'],step)
    game=NativeStrategicGame(host,NativeStrategicAdapter(W/'out/game/res/localization/zhs'),factory)
    entry=game.row
    args=net_reward_arguments(entry,rows,end['state']['run'])
    response=dispatch(game,'奖励',args)
    actual=host.json('state')['run']
    expected=end['state']['run']
    differences={key:{'expected':expected.get(key),'actual':actual.get(key)} for key in set(expected)|set(actual) if expected.get(key)!=actual.get(key)}
    from strategic_state_diff import field_differences
    baseline.obs({'op':'reset','mode':'run','character':result['character'],'seed':result['seed'],'ascension':result['ascension'],'obs_format':23,'labels':True,'snapshots':True,'route_summary':True,'loop_cut':False,'stall_turns':0})
    for record in replay[:end['step']]:
        baseline.obs({'op':'step','action':record['a']})
    raw_save_diffs=field_differences(baseline.json('strategic_checkpoint'),host.json('strategic_checkpoint'))
    report={'raw_save_differences':raw_save_diffs,'raw_save_equal':not raw_save_diffs,'key':KEY,'start':start,'end':end['step'],'arguments':args,'tool':response.text(),'equal':not differences,'differences':differences}
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
finally:
    host.close()
    baseline.close()
