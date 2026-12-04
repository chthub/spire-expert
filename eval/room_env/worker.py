"""每局独立进程，隔离角色网络和宿主。"""
from . import boot
import json
import signal
import sys
import os
import gzip
import pickle
import copy
import contextlib
from typing import Any

from release_config import ROOT
sys.path.insert(0, str(ROOT / 'runtime/native'))
from runtime.native import live_env as env
from runtime.native import strategic_json_host as sh
from runtime.native.live_native_game import RuntimeGame
from runtime.native.live_actions import as_call
from sim.native_strategic import NativeStrategicAdapter
from eval.strategic_tool_harness import StrategicToolHarness
sys.path.append(str(env.W/'upstream/game-v0.111.0/python'))
from runtime.native.native_legacy_combat import observation, bind_action

host: Any = None


def terminate(signum, frame):
    raise SystemExit(0)


signal.signal(signal.SIGTERM, terminate)
try:
    job = json.loads(sys.stdin.readline())
    role, seed, asc = job['character'], job['seed'], job['ascension']
    with contextlib.redirect_stdout(sys.stderr):
        net = env.load_network(role)
    if os.environ.get('EVAL_CHECKPOINTS'):
        from .checkpoint_host import CheckpointHost
        host=CheckpointHost(job['id'],dll=env.W / f'out/dagger/host-build/{env.PROFILE}/release/Sts2Headless.dll',root=boot.ROOT/'hosts')
    else:
        host = sh.JsonHost(job['id'], dll=env.W / f'out/strategic-host-v8/{env.PROFILE}/Sts2Headless.dll', root=boot.ROOT / 'hosts')
    host.obs(dict(op='reset', mode='run', character=role, seed=seed, ascension=asc,
                  obs_format=env.ROLES[role][1], labels=True, snapshots=True, route_summary=True))
    adapter = NativeStrategicAdapter(env.W / 'out/game/res/localization/zhs', vocabulary=tuple((env.W / f'out/strategic-host-v8/{env.PROFILE}/catalog/vocab.txt').read_text().splitlines()))
    game = RuntimeGame(host, adapter, lambda step: host.public_row(job['id'], role, asc, seed, step, tool_mode=True))
    h: Any = StrategicToolHarness(game, lambda s: len(str(s)) // 2, 32768, 2048)

    combat_steps = 0

    def page():
        global combat_steps
        while True:
            h.automatic()
            if game.surface().phase != 'combat':
                break
            while host.last_obs.in_combat and not host.last_obs.done and not host.last_obs.stuck:
                obs, original, current = observation(host)
                action = env.infer(net, obs)
                host.obs(dict(op='step', action=bind_action(action, original, current) if original is not None else action))
                game.native_step += 1
                combat_steps += 1
                if game.native_step > 15000:
                    raise RuntimeError('动作超过15000')
            host.json('strategic_tools_enable')
            host.obs(dict(op='strategic_observation'))
            game.refresh()
            if host.last_obs.stuck:
                raise RuntimeError('宿主卡住')
        request = h.request()
        s = game.surface()
        legal = []
        for i in range(len(s.actions)):
            try:
                name, args = as_call(game, i)
                if name != '药水':
                    legal.append(dict(name=name, arguments=args))
            except (ValueError, KeyError, IndexError):
                pass
        return dict(room=s.room, terminal=s.terminal, phase=s.phase, snapshot=s.snapshot,
                    text=request['messages'][-1]['content'] if request else '本局结束',
                    messages=request['messages'] if request else [], legal_calls=legal,
                    result=dict(character=role, seed=seed, ascension=asc, complete=bool(host.last_obs.done),
                                win=bool(host.last_obs.victory), floor=int(host.last_obs.floor), steps=game.native_step,
                                combat_executor='AlphaDefect', combat_steps=combat_steps, observation_format=env.ROLES[role][1],
                                **({'final_location':{k:(game.row['state'].get('run') or {}).get(k) for k in ['act','floor','room','coord']}, 'terminal_state':game.row['state'] if s.terminal else None} if os.environ.get('EVAL_CHECKPOINTS') else {})))

    def emit(value):
        print(json.dumps(value, ensure_ascii=False), flush=True)

    current: dict[str, Any] = page()
    emit(current)
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd['op']=='checkpoint':
            path=__import__('pathlib').Path(cmd['path'])
            path.parent.mkdir(parents=True,exist_ok=True)
            state={k:v for k,v in game.__dict__.items() if k not in {'host','row_factory','adapter','page'}}
            old_game,old_count=h.game,h.conversation.token_count
            h.game=None
            h.conversation.token_count=None
            try:
                payload=pickle.dumps(dict(engine=host.checkpoint(),game=state,h=h,current=copy.deepcopy(current)))
            finally:
                h.game,h.conversation.token_count=old_game,old_count
            with gzip.GzipFile(str(path)+'.tmp', 'wb') as stream:
                stream.write(payload)
            os.chmod(str(path)+'.tmp',0o600)
            os.replace(str(path)+'.tmp',path)
            emit(dict(ok=True))
            continue
        if cmd['op']=='restore':
            with gzip.GzipFile(cmd['path'], 'rb') as stream:
                saved=pickle.load(stream)
            host.restore(saved['engine'])
            game.__dict__.update(saved['game'])
            game.page=None
            h=saved['h']
            h.game=game
            h.conversation.token_count=lambda s:len(str(s))//2
            current=saved['current']
            emit(current)
            continue
        if cmd['op'] == 'end':
            emit(current['result'])
            break
        if cmd['op'] == 'call':
            result = h.call(cmd['name'], cmd['arguments'])
            if result.reason == '房间结束':
                h.conversation.messages = []
            current = page()
            current['tool_result'] = result.text()
            current['room_ended'] = result.reason == '房间结束' or current['terminal']
            emit(current)
        else:
            emit(current)
except Exception as exc:
    print(json.dumps(dict(error=type(exc).__name__ + ':' + str(exc)), ensure_ascii=False), flush=True)
finally:
    if host:
        host.close()
