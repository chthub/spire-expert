"""原生轨迹独立生产；不调用页面渲染或对话编译。"""
import concurrent.futures
import json
import os
import shutil
import sys
from pathlib import Path

import strategic_teacher_worker as worker

FILES=('decisions.jsonl.gz','replay.jsonl.gz','pre-room-checkpoints.jsonl.gz','battles.jsonl','terminal-public.json','result.json')
NATIVE=worker.DATA/'native'


def collect_one(job):
    key=job['key']
    destination=NATIVE/key
    if (destination/'result.json').exists():
        result=json.loads((destination/'result.json').read_text())
        if result.get('complete') or result.get('trajectory_complete'):
            return result
    raw=worker.collect.BASE/'raw'/key
    raw.mkdir(parents=True,exist_ok=True)
    previous=worker.DATA/'diagnostics'/key
    if (previous/'native-result.json').exists():
        for filename in FILES:
            source=previous/('native-result.json' if filename=='result.json' else filename)
            shutil.copyfile(source,raw/filename)
    error_folder=worker.collect.BASE/'errors'/key
    if (error_folder/'result.json').exists():
        result=json.loads((error_folder/'result.json').read_text())
    else:
        result=worker.collect.run_game(job)
    if not result['complete']:
        assert '整局超过6000动作' in result.get('error',''),result
        # 不改变冻结策略与战斗参数，也不把截断伪装成胜负终局。
        raw=error_folder
        result.update(trajectory_complete=True,terminal_observed=False,truncation_reason='原生动作上限6000',win=None)
        entries=[json.loads(line) for line in (raw/'battles.jsonl').read_text().splitlines()]
        result['floor']=entries[-1]['floor'] if entries else 0
        (raw/'terminal-public.json').write_text(json.dumps({'over':False,'won':None,'truncated':True,'reason':result['truncation_reason']})+'\n')
    else:
        result.update(trajectory_complete=True,terminal_observed=True)
    (raw/'result.json').write_text(json.dumps(result,ensure_ascii=False)+'\n')
    destination.mkdir(parents=True,exist_ok=True)
    for filename in FILES:
        temporary=destination/(filename+'.tmp')
        shutil.copyfile(raw/filename,temporary)
        temporary.replace(destination/filename)
    print(json.dumps({'native_published':key,'complete':result['complete'],'trajectory_complete':True},ensure_ascii=False),flush=True)
    for folder in (raw,worker.collect.BASE/'raw'/key,worker.collect.WORK/'games'/key,worker.collect.WORK/'profiles'/key):
        if folder.exists():
            assert folder.is_relative_to(worker.ROOT)
            shutil.rmtree(folder)
    return result


def main():
    jobs=[job for job in json.loads(Path(sys.argv[1]).read_text()) if job['profile']==worker.PROFILE]
    workers=int(os.environ.get('AD_NATIVE_WORKERS','17' if worker.PROFILE=='native' else '11'))
    assert workers<=17
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=worker.initialize) as pool:
        for _ in pool.map(collect_one,jobs):
            pass
    print(json.dumps({'native_profile':worker.PROFILE,'complete':len(jobs)}),flush=True)


if __name__=='__main__':
    main()
