"""逐样例在独立原生宿主重放入口，再启用八工具模式采集实际合法候选。"""
import argparse
import concurrent.futures
import gzip
import json
from pathlib import Path

from strategic_json_host import JsonHost


def capture(case):
    job,row=case['job'],case['row']
    key,step=row['key'],row['step']
    host=None
    try:
        with gzip.open(job['replay'],'rt') as stream:
            next(stream)
            replay=[json.loads(line) for line in stream]
        host=JsonHost(key+'-'+str(step)+'-mid-live-v8')
        host.obs({'op':'reset','mode':'run','character':job['character'],'seed':job['seed'],'ascension':job['ascension'],
                  'obs_format':{'DEFECT':19,'REGENT':20,'SILENT':23}[job['character']],'labels':True,'snapshots':True,
                  'route_summary':True,'loop_cut':False,'stall_turns':0})
        for record in replay[:step]:
            host.obs({'op':'step','action':record['a']})
        before=host.json('state')
        if before['run']!=row['state']['run']:
            raise RuntimeError('原生入口重放与已冻结来源的逐字段状态不同')
        host.json('strategic_tools_enable')
        result=host.public_row(key,job['character'],job['ascension'],job['seed'],step)
        result['capture_provenance']={'source_step':step,'native_replayed_steps':step,'source_entry_equal':True,'tool_mode_enabled':True}
        return result
    except Exception as error:
        return {'key':key,'step':step,'capture_error':f'{type(error).__name__}: {error}'}
    finally:
        if host is not None:
            host.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    if not 1<=args.workers<=12:
        raise ValueError('最多12个Python worker与12个独占原生宿主')
    with gzip.open(args.cases,'rt') as stream:
        cases=[json.loads(line) for line in stream]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool,gzip.open(args.output,'wt') as stream:
        futures={pool.submit(capture,case):case for case in cases}
        for done,future in enumerate(concurrent.futures.as_completed(futures),1):
            result=future.result()
            stream.write(json.dumps(result,ensure_ascii=False)+'\n')
            stream.flush()
            print(json.dumps({'done':done,'total':len(cases),'key':result['key'],'step':result['step'],'error':result.get('capture_error')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
