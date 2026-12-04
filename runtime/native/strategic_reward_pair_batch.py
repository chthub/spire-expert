"""来源面板的真实双宿主奖励归并核对，最多8对并行。"""
import argparse
import concurrent.futures
import json
from pathlib import Path

from strategic_reward_pair import run_job


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--limit',type=int,default=150)
    parser.add_argument('--key')
    parser.add_argument('--keys-file',type=Path)
    parser.add_argument('--emit-tools',action='store_true')
    parser.add_argument('--scenes',nargs='+',choices=['REWARDS','SHOP'],default=['REWARDS'])
    args=parser.parse_args()
    if not 1<=args.workers<=8:
        raise ValueError('双宿主任务最多8个Python worker（含bwrap共不超过41进程）')
    jobs=json.loads((args.base/'source150-panel.json').read_text())
    jobs=[job for job in jobs if not args.key or job['key']==args.key]
    if args.keys_file:
        wanted=set(json.loads(args.keys_file.read_text()))
        jobs=[job for job in jobs if job['key'] in wanted]
        if {job['key'] for job in jobs}!=wanted:
            raise ValueError('补测名单含不在来源panel中的局')
    jobs=jobs[:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={}
        for job in jobs:
            existing=args.output/job['key']/'result.json'
            if existing.exists():
                results.append(json.loads(existing.read_text()))
            else:
                futures[pool.submit(run_job,job,args.base,args.output,tuple(args.scenes),args.emit_tools)]=job
        for future in concurrent.futures.as_completed(futures):
            result=future.result()
            results.append(result)
            print(json.dumps({'done':len(results),'total':len(jobs),**result},ensure_ascii=False),flush=True)
            (args.output/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
