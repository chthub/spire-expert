"""无模型浏览页与匿名本机假服务的离线回归。"""
import json
import httpx
from eval.room_env.providers import Provider
from release_tools.native_smoke import play
from release_tools.room_html import build


def test_native_trace_only_keeps_current_public_counts():
    class Host:
        def __init__(self):
            self.states = iter([{'over':False, 'choices':[0], 'decision':'Combat', 'rng_counters':'do_not_show_rng'}, {'over':True, 'won':False}])
        def request(self, args):
            pass
        def json(self, op):
            return next(self.states)
    trace = []
    result = play(Host(), 'FIXTURE', 'IRONCLAD', 0, 10, trace)
    assert result['complete'] and len(trace) == 1
    assert 'do_not_show_rng' not in json.dumps(trace)
    assert trace[0]['turns'][1]['text'] == '选择第1项'


def test_html_escapes_embedded_script(tmp_path):
    source = tmp_path/'viewer.json'
    source.write_text(json.dumps({'meta':{'key':'fixture'}, 'rooms':[{'room':'fixture', 'turns':[{'text':'</script><script>bad</script>'}]}]}))
    target = tmp_path/'index.html'
    assert build(source, target) == 1
    assert '</script><script>bad' not in target.read_text()
    assert '\\u003c/script>' in target.read_text()


def test_anonymous_provider_does_not_send_empty_authorization():
    def respond(request):
        assert 'authorization' not in request.headers
        return httpx.Response(200, json={'choices':[{'message':{'role':'assistant','tool_calls':[]}}]})
    provider = Provider('chat','fixture','http://127.0.0.1:18766/v1', key_env='SPIRE_TEST_NO_KEY', transport=httpx.MockTransport(respond))
    try:
        assert provider.complete([],[])['message']['role'] == 'assistant'
    finally:
        provider.close()
