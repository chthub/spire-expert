"""同轮固定世界、策略种子与原权重；A/B 均逐场登记。"""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal, overload

from rl.combat.iteration_plan import load
from rl.combat.iteration_rollout import jobs
from rl.combat.pool import seed_of, sha, store, wire
from rl.combat.sample import protocol

from release_config import path as release_path

ROOT = release_path('FORMAL_R2_ROOT', 'outputs/training-27b/formal-6plus6-r2')
BASE = ROOT.parent
SELF = BASE / 'rl-v2-self-r1'
R1 = BASE / 'formal-6plus6-r1'
ORIGIN = R1 / 'train/formal-run/step-000984'
VALIDATION = SELF / 'state/validation-plan.json'
ORIGINAL = 'c25b0764ae86f28f2e387c64d38d8592b9c6151d87e9830a4067c88a4f15830e'
MODEL = 'mixed27b'
NEW_NAMESPACE = 'formal-6plus6-r2-fresh-policy-v1'
EVAL_NAMESPACE = 'formal-6plus6-r2-new-held-policy-v1'
ROLE_ORDER = ('Defect', 'Ironclad', 'Necrobinder', 'Regent', 'Silent')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_once(path, value):
    if path.exists():
        require(wire(load(path)) == wire(value), f'冻结文件不同：{path}')
    else:
        store(path, value)


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def cohort():
    r = load(ROOT / 'state/screened-cohort.json')
    g = r['groups']
    require(sha(wire(g)) == r['sha256'] and len(g) == r['old']+r['new'] and r['old']==500 and r['new']<=2000, '训练入场清单损坏')
    return g


@overload
def check_job_record(stage: Path, j: dict, *, deep: Literal[False] = False) -> dict[str, Any]: ...


@overload
def check_job_record(stage: Path, j: dict, *, deep: Literal[True]) -> dict[str, str]: ...


def check_job_record(stage: Path, j: dict, *, deep: bool = False) -> dict[str, Any]:
    ident = j['id']
    metric = stage / 'metrics' / f'{ident}.json'
    trace = stage / 'traces' / f'{ident}.jsonl.gz'
    m = load(metric)
    require(m['job'] == j and not m['retryable'] and not m['model_errors'] and trace.is_file(), f'{ident} 落盘或参数不符')
    if deep:
        with gzip.open(trace, 'rb') as f:
            head = json.loads(f.readline())
            req = json.loads(f.readline())
            tail, n = req, 1
            for line in f:
                tail = line
                n += 1
            result = json.loads(tail)
        require(head == {'type': 'header', **j, 'hp_max': m['parts']['hp_max'], 'timed': m['parts']['timed'],
                         'before_room': m['parts']['life']['before_room']}
                and req['type'] == 'request' and req['number'] == 1
                and result == {'type': 'result', **m['result'], 'parts': m['parts'], 'model_errors': []}
                and n == m['result']['requests'] + 1, f'{ident} 轨迹首尾不同')
        return {'metric': file_sha(metric), 'trace': file_sha(trace), 'page': sha(req['messages'][1]['content'].encode())}
    m['trace'] = str(trace.relative_to(BASE))
    return m


def freeze_initial():
    accepted_path = R1/'state/recovery-1803/accepted.json'
    accepted = load(accepted_path)
    final = load(R1/'state/final-checkpoint.json')
    require(Path(accepted['checkpoint']).resolve()==ORIGIN.resolve() and final['step']==final['planned_updates']==984
            and file_sha(ORIGIN/'adapter_model.safetensors')==accepted['adapter_sha256']==ORIGINAL==final['adapter_digest']
            and file_sha(R1/'REPORT.md')==accepted['report_sha256'] and file_sha(R1/'result.json')==accepted['results_sha256'],
            'R1 accepted.json 与实际末步、验收记录不同')
    r1_config = file_sha(ORIGIN/'adapter_config.json')
    require(any(line.split()[0]==r1_config and 'adapter_config.json' in line for p in (R1/'state').glob('final-*.adapter.sha256')
                for line in p.read_text().splitlines()), 'R1 末步 config 与原装载配置不同')
    write_once(ROOT/'state/initial.json',{'adapter_sha256':ORIGINAL,'config_sha256':r1_config,
                                         'accepted_sha256':file_sha(accepted_path),'path':str(ORIGIN)})


def save_plan(name, batch):
    require(len({j['id'] for j in batch})==len(batch), f'{name} ID 重复')
    write_once(ROOT/'state'/f'{name}-plan.json',{'jobs':batch,'sha256':sha(wire(batch))})


def freeze_plans(*, new=False):
    old = load(ROOT/'state/old-cohort.json')
    groups = old['groups']
    require(len(groups)==500 and sha(wire(groups))==old['sha256'], 'R2 旧入场计划不同')
    a,b = (load(R1/'state'/f'{s}-plan.json') for s in ('A','B'))
    for name,d,n in [('A',a,1513),('B',b,2500)]:
        require(sha(wire(d['jobs']))==d['sha256'] and len(d['jobs'])==n, f'R1 {name} 冻结清单损坏')
        require({(j['temperature'],j['top_p'],j['max_tokens'],j['thinking'],j['calls_per_turn'],j['max_turns'],j['model']) for j in d['jobs']}
                =={(.2,.95,768,False,30,300,MODEL)} and all(j['protocol']==protocol() for j in d['jobs']), f'{name} 协议不同')
        require(len(load(R1/f'{name}-after/jobs.json')['jobs'])==n and load(R1/f'{name}-after/complete.json')['count']==n,
                f'{name} R1 冻结对照不完整')
        save_plan(name,d['jobs'])
    b_by = {j['id']:j for j in b['jobs']}
    require(all(b_by[g['id']]['entry']==g['entry'] for g in groups), '旧组与旧 B 世界不同')
    old_sample = load(SELF/'sample/jobs.json')['jobs']+load(R1/'sample/jobs.json')['jobs']
    require(len(old_sample)==15000,'R1 六采计划不完整')
    blocked = {j['sampling_seed'] for j in [*a['jobs'],*b['jobs'],*old_sample]}

    def unique(value):
        while value in blocked:
            value=(value+1) % 2**32
        blocked.add(value)
        return value

    def sample(gs):
        return [j|{'sampling_seed':unique(j['sampling_seed'])} for j in jobs(gs,NEW_NAMESPACE,model=MODEL,digest=ORIGINAL,sampling=True) if j['rep']<6]

    save_plan('sample-old',sample(groups))
    if new:
        unscreened=load(ROOT/'state/cohort.json')
        all_groups=unscreened['groups']
        require(all_groups[:500]==groups and sha(wire(all_groups))==unscreened['sha256'],'旧组或初始候选清单不同')
        new_groups=all_groups[500:]
        require(Counter(g['entry']['character'] for g in all_groups)==dict.fromkeys(ROLE_ORDER,500),'角色配额不同')
        bnew=[j|{'id':j['group'],'sampling_seed':unique(seed_of(EVAL_NAMESPACE,j['group'],str(j['world_seed']))),'life_schema':2}
              for j in jobs(new_groups,EVAL_NAMESPACE,model=MODEL,digest=ORIGINAL,sampling=False)]
        save_plan('new-B',bnew)
        save_plan('sample-new',sample(new_groups))


