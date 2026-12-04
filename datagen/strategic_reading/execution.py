"""独占CPU宿主重放同一公开入口，执行预测题后销毁；不改生产宿主。"""

from release_config import path as release_path
import gzip
import json
import os
import sys
from pathlib import Path

from sim.compact_view import format_compact_text
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_presentation import visible_snapshot
from sim.strategic_tools import dispatch

W = release_path('EXECUTION_LOCAL_ALPHADEFECT', 'local/alphadefect')


def questions(source, viewer, adapter, root, limit=2, diagnostics=None):
    """两次从同一seed重放prefix；答案取真实ToolResult，资源变化用原生state复核。"""
    sys.path.insert(0, str(W / 'ours'))
    from importlib import import_module
    JsonHost = import_module('strategic_json_host').JsonHost
    meta = viewer['meta']
    key = meta['key']
    role = key.split('-')[1]
    seed = key.rsplit('-', 1)[1]
    diag = diagnostics or source / 'diagnostics' / key
    with gzip.open(diag / 'decisions.jsonl.gz', 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    with gzip.open(diag / 'replay.jsonl.gz', 'rt') as stream:
        header = json.loads(next(stream))
        replay = [json.loads(line) for line in stream]
    emitted = 0
    from datagen.strategic_reading.pages import bad_room
    excluded_steps = {step for room in viewer['rooms'] if bad_room(key, room) for turn in room['turns'] for step in turn.get('native_steps', [])}
    dll = W / ('out/strategic-host-v8/xver/Sts2Headless.dll' if role in {'IRONCLAD', 'NECROBINDER'} else 'out/strategic-host-v8/native/Sts2Headless.dll')
    os.environ['STS2_GAME_DIR'] = str(W / 'out/game')
    for captured in rows:
        if emitted >= limit:
            return
        if captured['decision'] != 'REWARDS' or captured['step'] in excluded_steps:
            continue
        # 只选已有卡牌组；随机拾取副作用由实际执行器产生，不事先猜测。
        start = captured['step']
        frozen = NativeStrategicGame(None, adapter, lambda _, captured=captured: captured)
        rewards = frozen.surface().snapshot['当前决策'].get('奖励', [])
        group = next((r for r in rewards if r.get('类型') == '卡牌组' and r.get('候选')), None)
        if group is None:
            continue
        number = group['奖励号']
        pick = len(group['候选'])
        args = {'领取': [[number, pick]]}
        responses = []
        invalid_responses = []
        public_states = []
        page = None
        for clone in range(2):
            host = JsonHost(f'{key}-reading-{start}-{clone}', dll=dll, root=root)
            try:
                host.obs({'op': 'reset', 'mode': 'run', 'character': role, 'seed': seed,
                          'ascension': header['ascension'], 'obs_format': {'DEFECT': 19, 'REGENT': 20, 'SILENT': 23, 'IRONCLAD': 28, 'NECROBINDER': 28}[role],
                          'labels': True, 'snapshots': True, 'route_summary': True})
                for record in replay[:start]:
                    host.obs({'op': 'step', 'action': record['a']})
                factory = lambda step, host=host: host.public_row(key, role, header['ascension'], seed, step)
                game = NativeStrategicGame(host, adapter, factory)
                before = game.surface()
                if page is None:
                    page = format_compact_text({'公开局面': visible_snapshot(before.snapshot)})
                before_invalid = host.json('state')['run']
                invalid = dispatch(game, '奖励', {'领取': [99999]})
                assert host.json('state')['run'] == before_invalid
                invalid_responses.append(invalid.visible_data())
                result = dispatch(game, '奖励', args)
                responses.append(result.visible_data())
                state = host.json('state')
                public_states.append({k: state['run'][k] for k in ('gold', 'hp', 'max_hp', 'deck', 'potions', 'relics')})
            finally:
                host.close()
        if responses[0] != responses[1] or public_states[0] != public_states[1]:
            raise ValueError('克隆入口重复执行结果不同')
        assert page is not None
        assert invalid_responses[0] == invalid_responses[1]
        emitted += 1
        yield page, '执行预测_非法奖励', '现在调用 奖励 {"领取":[99999]}，停点、已执行项数与错误是什么？请用JSON回答。', invalid_responses[0], invalid_responses[1], 2
        import yaml
        receipt = yaml.safe_dump(invalid_responses[0], allow_unicode=True, default_flow_style=True, sort_keys=False, width=10000).strip()
        yield page + '\n工具返回: ' + receipt, '工具返回_纠错', '这次为什么停下，是否已经执行了任何领取？请用JSON给出停点、已执行项数与变化。', invalid_responses[0], invalid_responses[1], 1
        from sim.compact_view import card_text
        expected = card_text(group['候选'][pick - 1])
        if responses[0].get('变化') == {'牌组': '新增' + expected}:
            yield page, '执行预测_奖励调用', '现在调用 奖励 ' + json.dumps(args, ensure_ascii=False) + '，返回的停点、已执行项数与变化是什么？请用JSON回答。', responses[0], responses[1], 2
