"""真实战斗动作、协议门禁及本地假服务。"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from eval.llm_client import OpenAIClient
from harness.combat import Combat
from harness.export import export
from harness.loop import Config, combat_loop
from harness.policies import (
    ASCII_NAMES,
    CHINESE_NAMES,
    OpenAIPolicy,
    Replay,
    Reply,
    ascii_schemas,
    parse_text,
)
from harness.tools import REGISTRY, dispatch
from scripts.combat_harness_audit import Case, Coverage, fixture, prepared
from scripts.combat_turn_preview import INVALID, NEW_TURN, TERMINAL, TOOLS, tool_call


def game(*, potion='BLOCK_POTION', discovery=False):
    cs = prepared('DISCOVERY', 'Ironclad', False) if discovery else fixture('Ironclad', potion=potion)
    case = Case(cs, 'Ironclad', Coverage())
    return Combat(case.rm, case.view.row)


def test_registry():
    assert list(REGISTRY) == ['出牌', '药水', '选择', '结束回合', '查看', '百科']
    assert [schema for schema, _ in REGISTRY.values()] == TOOLS
    assert all(callable(handler) for _, handler in REGISTRY.values())


@pytest.mark.parametrize(('name', 'args'), [
    ('出牌', {'序列': ['1']}), ('药水', {'药水': 999}), ('选择', {'选项': [1]}),
    ('结束回合', {'序列': []}), ('查看', {'对象': '敌人'}), ('百科', {'关键词': []}),
])
def test_tools_invalid(name, args):
    g = game()
    text, stop, keys = dispatch(g, name, args)
    assert stop == INVALID and '第1项不合法' in text and not keys and not g.ledger


def test_play_prefix_and_read_only_queries():
    g = game()
    assert dispatch(g, '查看', {'对象': '抽牌堆'})[0].startswith('抽牌（无序）:')
    assert '防御' in dispatch(g, '百科', {'关键词': '防御'})[0]
    assert not g.ledger
    n = next(k[1]+1 for k in g.actions if k[0] == 'play')
    text, stop, keys = dispatch(g, '出牌', {'序列': [n, 999], '结束回合': True})
    assert stop == INVALID and '未执行: [999]' in text and len(keys) == 1 and g.segment == 1


@pytest.mark.parametrize('verb', ['使用', '丢弃'])
def test_potion(verb):
    g = game()
    assert len(g.board.view['player']['potions']) == 1
    text, stop, keys = dispatch(g, '药水', {'药水': 1, '动作': verb})
    assert stop == '执行完' and '格挡药水' in text and len(keys) == 1
    assert not g.board.view['player']['potions']


def test_choice_interrupts_batch():
    g = game(discovery=True)
    n = next(i for i, c in enumerate(g.board.raw['deck']['hand'], 1) if c['id'] == 'DISCOVERY')
    _, stop, keys = dispatch(g, '出牌', {'序列': [n, 999], '结束回合': True})
    assert stop == '需要选择' and len(keys) == 1 and g.segment == 1
    for name, args in [('选择', {'选项': [999]}), ('结束回合', {}), ('药水', {'药水': 1})]:
        assert dispatch(g, name, args)[1] == INVALID
    text, _, keys = dispatch(g, '选择', {'选项': [1]})
    assert '结果:' in text and len(keys) == 1
    assert g.board.choice_kind is None
    assert dispatch(g, '结束回合', {})[1] == NEW_TURN
    assert g.segment == 2


def test_name_mapping_and_text_parser():
    names = [d['function']['name'] for d in ascii_schemas(TOOLS)]
    assert names == list(ASCII_NAMES.values()) and all(n.isascii() for n in names)
    assert [CHINESE_NAMES[n] for n in names] == list(REGISTRY)
    call = '<tool_call>{"name":"出牌","arguments":{"序列":[1]}}</tool_call>'
    assert parse_text('当前行动\n' + call) == ('出牌', {'序列': [1]})
    for bad in (call*2, call[:-12], '仅正文'):
        assert parse_text(bad) is None
    xml = ('<tool_call>\n<function=出牌>\n<parameter=序列>\n[1, [2, 3]]\n</parameter>\n'
           '<parameter=结束回合>\ntrue\n</parameter>\n</function>\n</tool_call>')
    assert parse_text(xml, TOOLS) == ('出牌', {'序列': [1, [2, 3]], '结束回合': True})
    assert parse_text(xml.replace('结束回合', '序列'), TOOLS) is None


def test_external_round_trip_on_fake_http():
    got = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            assistant = {'role': 'assistant', 'tool_calls': [tool_call('inspect_pile', {'对象': '抽牌堆'}, 't1')]}
            response = {'id': 'fake', 'object': 'chat.completion', 'created': 0, 'model': 'fake',
                        'choices': [{'message': assistant, 'index': 0, 'finish_reason': 'tool_calls'}],
                        'usage': {'prompt_tokens': 20, 'completion_tokens': 8, 'total_tokens': 28}}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        client = OpenAIClient(base_url=f'http://127.0.0.1:{server.server_port}/v1', model='fake', api_key='fake')
        try:
            records = []
            out = combat_loop(game(), OpenAIPolicy(client, ascii_names=True, reasoning_effort='low'),
                              records.append, Config(calls_per_turn=2, ascii_names=True))
        finally:
            client.close()
            server.shutdown()
            thread.join()
    assert out['stop'] == '回合调用上限'
    assert got[0]['parallel_tool_calls'] is False and got[0]['tool_choice'] == 'auto'
    assert got[0]['reasoning_effort'] == 'low'
    assert got[1]['messages'][-2]['tool_calls'][0]['function']['name'] == 'inspect_pile'
    assert got[1]['messages'][-1]['content'] == records[0]['return']
    assert got[1]['messages'][-1]['tool_call_id'] == 't1'
    assert records[0]['call'] == ('查看', {'对象': '抽牌堆'})
    assert records[0]['usage']['prompt_tokens'] == 20


def test_replay_and_terminal_stop():
    def policy(_messages, _tools, n):
        name, args = '结束回合', {}
        return Reply({'role': 'assistant', 'tool_calls': [tool_call(name, args, f't{n}')]}, (name, args)), {}

    g, records = game(), []
    result = combat_loop(g, policy, records.append)
    assert result['terminal'] and result['outcome'] == 'loss'
    assert records[0]['stop'] == NEW_TURN
    assert records[-1]['stop'].startswith(TERMINAL)
    assert all(len(r['messages']) == 2 for r in records)
    actual = []
    combat_loop(game(), Replay(records), actual.append)
    assert [r['return'].encode() for r in actual] == [r['return'].encode() for r in records]
    assert '实际请求消息' in export([{'type': 'header', 'entry': 'fixture'}, *records, {'type': 'result', **result}])
    with pytest.raises(ValueError, match='工具返回'):
        records[0]['return'] += ' '
        combat_loop(game(), Replay(records), actual.append)
