"""CPU训练老师单局：原生对局、真实工具重放、逐实际动作概率和价值头。"""

from release_config import path as release_path
import concurrent.futures
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

PROFILE = os.environ['AD_TEACHER_PROFILE']
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', USE_TORCH='0', TOKENIZERS_PARALLELISM='false')
W = Path(__file__).resolve().parents[1]
ROOT = release_path('STRATEGIC_TEACHER_WORKER_LOCAL_LOCAL_STRATEGIC_TEACHER_V1', 'local/local-strategic-teacher-v1')
DATA = release_path('STRATEGIC_TEACHER_WORKER_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1')
sys.path.append('local/local-r8-hf')
sys.path.append('local/site-packages')
if PROFILE == 'xver':
    os.environ['STS2_CONTENT_OLD'] = '1'
    sys.path.insert(0, 'local/python')
    import sts2env.protocol  # noqa: F401
    import sts2rl.features
    import sts2rl.model  # noqa: F401
import strategic_collect as collect
import strategic_reward_pair as pair
import strategic_tool_trace as trace
import torch
from strategic_json_host import JsonHost
from sts2env.protocol import parse

DLL = W / f'out/strategic-host-v8/{PROFILE}/Sts2Headless.dll'
os.environ['STS2_GAME_DIR'] = str(W/'out/game')
TEACHER = []
ROLE = ''


def initialize():
    collect.BASE = ROOT / 'capture'
    collect.WORK = ROOT / 'capture/work'
    collect.DLL = DLL
    if PROFILE == 'native':
        collect.preload()
    else:
        from sts2rl.catalog import Catalog
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state, zero_new_vocab
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        collect.ROLES = {'IRONCLAD': ('ironclad_ema_v24782.pt', 28), 'NECROBINDER': ('necrobinder_raw_v25875.pt', 28)}
        for role, (filename, _) in collect.ROLES.items():
            blob = torch.load(release_path('STRATEGIC_TEACHER_WORKER_LOCAL_WEIGHTS', 'local/weights') / filename, map_location='cpu', weights_only=False)
            net = PolicyValueNet(ModelConfig(**blob['config']['model'])).eval()
            load_state(net, blob['state'], blob.get('content_names'))
            old_n = blob.get('vocab_n') or 4096
            if old_n < Catalog().vocab_size:
                zero_new_vocab(net, old_n, Catalog().vocab_size)
            net.requires_grad_(False)
            collect.NETS[role] = net
    pair.JsonHost = AnnotatedHost
    trace.ToolTrace = AnnotatedTrace


class AnnotatedHost(JsonHost):
    def __init__(self, key, **kwargs):
        super().__init__(key, **kwargs)
        self.teacher_candidate = '-pair-net-' in key
        self.teacher_armed = False
        self.teacher_key = key
        self.probe_checked = False

    def json(self, op):
        value = super().json(op)
        if op == 'strategic_tools_enable':
            self.teacher_armed = True
        elif op == 'strategic_tools_disable':
            self.teacher_armed = False
        return value

    def obs(self, args):
        if args.get('op') == 'step' and self.teacher_candidate and self.teacher_armed:
            # 独立读取观察，不替换渲染器已有的last_observation，也不推进游戏。
            before = self.json('strategic_checkpoint') if not self.probe_checked else None
            choices = self.json('state')['choices'] if not self.probe_checked else None
            observation = parse(self.request({'op': 'strategic_observation'}))
            if before is not None:
                after = self.json('strategic_checkpoint')
                ignore = {'start_time','run_time','save_time'}
                assert {k:v for k,v in before.items() if k not in ignore} == {k:v for k,v in after.items() if k not in ignore}, '只读观察改变了完整存档'
                assert choices == self.json('state')['choices'], '只读观察改变了合法候选顺序'
                self.probe_checked = True
            if observation.in_combat:
                return super().obs(args)
            start = time.monotonic()
            greedy, probabilities, value = collect.inference(observation, ROLE)
            action = args['action']
            assert 0 <= action < len(probabilities)
            probability = probabilities[action]
            assert math.isfinite(probability) and math.isfinite(value)
            TEACHER.append({'id': len(TEACHER), 'host': self.teacher_key, 'native_step': int(observation.steps), 'decision': observation.decision.name, 'action': action, 'teacher_argmax': greedy, 'probability': probability, 'value': value, 'evaluation_seconds': time.monotonic() - start})
        return super().obs(args)


class AnnotatedTrace(trace.ToolTrace):
    def call(self, game, name, args, source_steps=()):
        start = len(TEACHER)
        response = super().call(game, name, args, source_steps)
        assert self.current is not None
        turn = self.current['turns'][-2]
        assert turn['role'] == 'assistant'
        turn['teacher_action_ids'] = list(range(start, len(TEACHER)))
        return response

    def automatic(self, game, operation, source_steps=()):
        start = len(TEACHER)
        result = super().automatic(game, operation, source_steps)
        assert self.current is not None
        self.current['turns'][-1]['teacher_action_ids'] = list(range(start, len(TEACHER)))
        return result


def run(job):
    global ROLE
    ROLE = job['character']
    TEACHER.clear()
    key = job['key']
    destination = DATA / 'diagnostics' / key
    if (destination / 'production-result.json').exists():
        previous=json.loads((destination/'production-result.json').read_text())
        if os.environ.get('AD_TEACHER_RESUME_AD12')=='1' and previous.get('compiler_revision')=='ad12' and previous.get('dialogue_complete'):
            return previous
        recompile=os.environ.get('AD_TEACHER_RECOMPILE')=='1'
        if previous.get('native_complete') and previous.get('dialogue_complete') and not recompile:
            return previous
        if previous.get('native_complete'):
            raw=collect.BASE/'raw'/key
            raw.mkdir(parents=True,exist_ok=True)
            for filename in ('decisions.jsonl.gz','replay.jsonl.gz','pre-room-checkpoints.jsonl.gz','battles.jsonl','terminal-public.json'):
                shutil.copyfile(destination/filename,raw/filename)
            shutil.copyfile(destination/'native-result.json',raw/'result.json')
        attempts=DATA/'diagnostics-attempts'/key
        attempts.mkdir(parents=True,exist_ok=True)
        destination.rename(attempts/f'attempt-{len(list(attempts.iterdir())):03}')
    if os.environ.get('AD_TEACHER_COMPILE_ONLY')=='1':
        native=DATA/'native'/key
        assert (native/'result.json').exists(), f'原生尚未完成:{key}'
        raw=collect.BASE/'raw'/key
        raw.mkdir(parents=True,exist_ok=True)
        for filename in ('decisions.jsonl.gz','replay.jsonl.gz','pre-room-checkpoints.jsonl.gz','battles.jsonl','terminal-public.json','result.json'):
            shutil.copyfile(native/filename,raw/filename)
    source = collect.run_game(job)
    assert source['complete'] or source.get('trajectory_complete'), source
    full_job = {**job, 'replay': str(collect.BASE / 'raw' / key / 'replay.jsonl.gz'), 'expected_win': source['win'], 'expected_floor': source['floor'], 'host_dll': str(DLL), 'room_tolerant': os.environ.get('AD_TEACHER_ROOM_TOLERANT')=='1'}
    output = ROOT / 'execution'
    result = pair.run_job(full_job, collect.BASE, output, ('REWARDS', 'SHOP'), True)
    folder = output / key
    viewer = json.loads((folder / 'viewer.json').read_text())
    demonstrations = []
    for ri, room in enumerate(viewer['rooms']):
        for ti, turn in enumerate(room['turns']):
            if turn['role'] not in {'assistant', 'auto'}:
                continue
            ids = turn.get('teacher_action_ids', [])
            records = [TEACHER[index] for index in ids]
            probabilities = [record['probability'] for record in records]
            zero = any(value == 0 for value in probabilities)
            demonstrations.append({'room_index': ri, 'turn_index': ti, 'role': turn['role'], 'call': json.loads(turn['text']) if turn['role'] == 'assistant' else None, 'source_native_steps': turn['native_steps'], 'teacher_action_ids': ids, 'selected_probabilities': probabilities, 'probability_product': math.prod(probabilities), 'log_probability': None if zero else sum(math.log(value) for value in probabilities), 'zero_probability': zero, 'value_outputs': [record['value'] for record in records]})
    production = {**job, 'native_complete': source['complete'], 'dialogue_complete': viewer['meta']['complete'], 'win': source['win'], 'final_floor': source['floor'], 'terminal': result, 'teacher_actions': len(TEACHER), 'demonstrations': len(demonstrations), 'status': 'pending_checks', 'compiler_revision':'ad12'}
    local = ROOT / 'publish' / key
    local.mkdir(parents=True, exist_ok=True)
    for filename, value in [('viewer.json', viewer), ('demonstrations.json', demonstrations), ('teacher-actions.json', TEACHER), ('production-result.json', production)]:
        (local / filename).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    destination.mkdir(parents=True, exist_ok=True)
    # 每个完成局先原子复制原文和诊断，检查在独立步骤运行；中断可续跑。
    for path in [*folder.iterdir(), *(collect.BASE / 'raw' / key).iterdir(), *local.iterdir()]:
        if path.is_file():
            name = 'native-result.json' if path.parent == collect.BASE / 'raw' / key and path.name == 'result.json' else path.name
            temporary = destination / (name + '.tmp')
            shutil.copyfile(path, temporary)
            temporary.replace(destination / name)
    print(json.dumps({'published': key, 'complete': viewer['meta']['complete'], 'teacher_actions': len(TEACHER)}, ensure_ascii=False), flush=True)
    # 只清理本轮该局的本地副本；共享盘原始记录已逐文件原子落盘。
    for temporary_folder in (folder, local, collect.BASE/'raw'/key, collect.WORK/'games'/key, collect.WORK/'profiles'/key):
        assert temporary_folder.is_relative_to(ROOT)
        if temporary_folder.exists():
            shutil.rmtree(temporary_folder, ignore_errors=False)
    return production


def run_safely(job):
    try:
        return run(job)
    except Exception as error:  # noqa: BLE001 -- 按局保留诊断，检查阶段决定停止。
        failed = {**job, 'native_complete': False, 'dialogue_complete': False, 'status': 'error', 'error': repr(error), 'traceback': traceback.format_exc()}
        path = DATA/'diagnostics'/job['key']/'production-result.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(failed,ensure_ascii=False)+'\n')
        if os.environ.get('AD_TEACHER_ROOM_TOLERANT')=='1':
            import gzip
            from types import SimpleNamespace

            from strategic_teacher_tail import mark_tail
            native=DATA/'native'/job['key']
            with gzip.open(native/'decisions.jsonl.gz','rt') as stream:
                records=[json.loads(line) for line in stream]
            trace_stub=SimpleNamespace(rooms=[])
            battles=[json.loads(line) for line in (native/'battles.jsonl').read_text().splitlines()]
            mark_tail(trace_stub,records,0,error,battles)
            rooms=[{**{key:value for key,value in room.items() if key!='_key'},'usable':False} for room in trace_stub.rooms]
            source=json.loads((native/'result.json').read_text())
            failed.update(native_complete=source['complete'],dialogue_complete=True,win=source['win'],final_floor=source['floor'],terminal={'status':'error','unusable_tail_from':0,'reason':repr(error)})
            viewer={'meta':{'key':job['key'],'character':job['character'],'ascension':job['ascension'],'outcome':'unknown' if source['win'] is None else 'win' if source['win'] else 'loss','final_floor':source['floor'],'complete':True},'rooms':rooms}
            for name,value in [('viewer.json',viewer),('demonstrations.json',[]),('teacher-actions.json',[]),('production-result.json',failed)]:
                (path.parent/name).write_text(json.dumps(value,ensure_ascii=False)+'\n')
        print(json.dumps(failed,ensure_ascii=False),flush=True)
        return failed


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    jobs = [job for job in jobs if job['profile'] == PROFILE]
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(int(os.environ.get('AD_TEACHER_WORKERS', '6' if PROFILE=='native' else '4')),len(jobs)), initializer=initialize) as executor:
        for _result in executor.map(run_safely, jobs):
            pass
    print(json.dumps({'profile': PROFILE, 'finished': len(jobs)}), flush=True)


if __name__ == '__main__':
    main()
