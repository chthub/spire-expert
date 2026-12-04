"""外部接线只用回环假服务；验证数据最小化和故障路径。"""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from time import sleep

import pytest

from eval.llm_client import ModelCallError
from harness.loop import Config, combat_loop
from harness.openai_official import MODEL, USER_AGENT, Official, public_check
from harness.policies import Reply, ascii_schemas
from harness.trace_reader import read_battle_trace
from scripts.combat_turn_preview import TOOLS
from tests.test_game_harness import game


@pytest.mark.parametrize('text', ['local/a', 'PUBLIC_CONTACT', '用户名：某人', 'work.internal',
                                  'https://example.com', 'C:\\Users\\person', '127.0.0.1'])
def test_private_fields(text):
    with pytest.raises(ModelCallError, match='出站内容检查失败') as exc:
        public_check([{'role':'user','content':text}])
    assert text not in str(exc.value)


def test_known_environment():
    for name in ('worker-18','UsernameName'):
        with pytest.raises(ModelCallError, match='出站内容'):
            public_check({'function':{'arguments':name}},identities=('worker-18','usernamename'))
    public_check(ascii_schemas(TOOLS))


def test_round_budget_counts_invalid_attempts():
    records = []

    def decide(*_):
        return Reply({'role':'assistant','content':''}), {}

    outcome = combat_loop(game(),decide,records.append)
    assert outcome['stop']=='回合调用上限' and len(records)==30
    assert [row['number'] for row in records]==list(range(1,31))
    assert all(row['stop']=='下一项不合法' for row in records)


def test_http_combat_and_retries(tmp_path):
    password = 'a-fake-test-secret'
    key = tmp_path/'key'
    key.write_text(password)
    seen, pauses = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert self.headers['User-Agent'] == USER_AGENT
            assert self.headers['Authorization'] == 'Bearer '+password
            seen.append(data)
            if len(seen)==1:
                self.send_error(429, password)
                return
            if len(seen)==2:
                sleep(.1)
                return
            # 第一回合的第一步查看，第二步结束。返回正文不能随下一请求发回。
            native = {'name':'inspect_pile','arguments':'{"对象":"抽牌堆"}'} if len(seen)==3 else {
                'name':'end_turn','arguments':'{}'}
            body = {'status':'completed','output':[{'type':'message','content':[{'type':'output_text','text':'测试助手正文'}]},
                                                    {'type':'reasoning','summary':[{'type':'summary_text','text':'服务端摘要。\n'}]},
                                                    {'type':'function_call',**native}],
                    'usage':{'input_tokens':123,'output_tokens':45,'output_tokens_details':{'reasoning_tokens':33},
                             'input_tokens_details':{'cached_tokens':64}}}
            self.send_response(200)
            self.send_header('Content-Type','application/json')
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            client = Official(key,endpoint=f'http://127.0.0.1:{server.server_port}/v1/responses',
                              test_loopback=True, timeout=.05, pause=pauses.append)
            records=[]
            combat_loop(game(),client,records.append,Config(max_turns=1,ascii_names=True))
            assert pauses==[1,2]
            assert len(records)==2 and seen[2]['input'][0]['content'].find('最多调用30次')>=0
            assert seen[3]['input'][-1]['output']==records[0]['return']
            assert seen[3]['input'][-1]['call_id']=='call_1'
            assert seen[2]['model']==MODEL and seen[2]['store'] is False
            assert seen[2]['reasoning']=={'effort':'high','summary':'auto'} and seen[2]['parallel_tool_calls'] is False
            assert '对象' in seen[2]['tools'][4]['parameters']['properties']
            assert all('测试助手正文' not in str(r['messages']) and password not in str(r) for r in records)
            assert records[0]['usage']['completion_tokens_details']['reasoning_tokens']==33
            assert records[0]['assistant_text']=='测试助手正文'
            assert records[0]['reasoning_summary']==['服务端摘要。\n']
            assert all('服务端摘要' not in str(r['input']) for r in seen)
            trace=tmp_path/'trace.jsonl'
            trace.write_text('\n'.join(json.dumps(r) for r in [{'type':'header'},*records,{'type':'result'}]))
            first=read_battle_trace(trace)['rounds'][0]['requests'][0]
            assert first['assistant_text']=='测试助手正文' and first['reasoning_summary']==['服务端摘要。\n']
            assert first['tool']['arguments']=={'对象':'抽牌堆'} and first['tool_result']==records[0]['return']
            assert first['legal'] is True and first['ns']['model_io']>0
            for r in seen:
                client.check(r['input'])
            with pytest.raises(ModelCallError,match='出站内容'):
                client.request([{'role':'user','content':'测试 local/a'}])
            assert len(seen)==4
        finally:
            server.shutdown()
            thread.join()
