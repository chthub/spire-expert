"""录制结构假响应，不访问网络。"""
from eval.room_env import boot
import json
from contextlib import contextmanager


@contextmanager
def fixture_dir():
    p = boot.ROOT / 'outputs/test-fixtures'
    p.mkdir(parents=True, exist_ok=True)
    yield str(p)
import unittest
from pathlib import Path

import httpx
from eval.room_env.providers import Provider, secret

TOOLS = [dict(type='function', function=dict(name='choose', parameters=dict(type='object', properties={}), description='选择'))]
MESSAGES = [dict(role='user', content='选择')]
FIXTURES = {
    'chat': dict(choices=[dict(message=dict(role='assistant', content=None, tool_calls=[dict(id='c1', type='function', function=dict(name='choose', arguments='{}'))]))], usage=dict(prompt_tokens=12, completion_tokens=3)),
    'responses': dict(output=[dict(type='function_call', call_id='c1', name='choose', arguments='{}')], usage=dict(input_tokens=12, output_tokens=3)),
    'anthropic': dict(content=[dict(type='thinking', thinking='比较', signature='fixture-signature'), dict(type='tool_use', id='c1', name='choose', input={})], usage=dict(input_tokens=12, output_tokens=3, cache_read_input_tokens=4))}


class Tests(unittest.TestCase):
    def test_roundtrip(self):
        for protocol in FIXTURES:
            with self.subTest(protocol=protocol):
                seen = []
                def respond(request):
                    seen.append(json.loads(request.content))
                    return httpx.Response(200, json=FIXTURES[protocol])
                p = Provider(protocol, 'fixture', 'https://example.invalid/v1', transport=httpx.MockTransport(respond), rpm=1e9, reasoning='high')
                result = p.complete(MESSAGES, TOOLS)
                message = result['message']
                self.assertEqual(message['tool_calls'][0]['function']['name'], '选择')
                self.assertTrue(result['usage'])
                _, payload = p.payload(MESSAGES + [message, dict(role='tool', tool_call_id='c1', content='完成')], TOOLS)
                self.assertTrue(payload)
                self.assertEqual(len(seen), 1)
                p.close()

    def test_retry(self):
        count = []
        def respond(request):
            count.append(1)
            return httpx.Response(429, headers={'retry-after':'0'}) if len(count) == 1 else httpx.Response(200,json=FIXTURES['chat'])
        p = Provider('chat','fixture','https://example.invalid/v1',transport=httpx.MockTransport(respond),rpm=1e9)
        p.complete(MESSAGES, TOOLS)
        self.assertEqual(len(count),2)
        p.close()

    def test_no_secret_in_logs_or_errors(self):
        with fixture_dir() as d:
            key, log = Path(d)/'key', Path(d)/'usage'
            key.write_text('TEST-SECRET-DO-NOT-LOG')
            key.chmod(0o600)
            p = Provider('chat','fixture','https://example.invalid/v1',key_file=key,usage_path=log,transport=httpx.MockTransport(lambda r:httpx.Response(401,text='TEST-SECRET-DO-NOT-LOG')))
            with self.assertRaisesRegex(RuntimeError,'401') as error:
                p.complete(MESSAGES, TOOLS)
            self.assertNotIn(key.read_text(), str(error.exception)+log.read_text())
            p.close()

    def test_permissions(self):
        with fixture_dir() as d:
            f = Path(d)/'key'
            f.write_text('fixture')
            f.chmod(0o644)
            with self.assertRaises(ValueError):
                secret(file=f)

    def test_tool_names_and_thinking(self):
        p = Provider('anthropic','fixture','https://example.invalid')
        t = [dict(type='function', function=dict(name='选择', parameters=dict(type='object', properties={})))]
        _, body = p.payload(MESSAGES, t)
        self.assertEqual(body['tools'][0]['name'], 'choose')
        message = p.normalize(FIXTURES['anthropic'])['message']
        _, body = p.payload(MESSAGES + [message, dict(role='tool', tool_call_id='c1', content='成功')], t)
        self.assertEqual(body['messages'][1]['content'][0]['signature'], 'fixture-signature')
        self.assertEqual(body['messages'][-1]['content'][0]['tool_use_id'], 'c1')
        p.close()

    def test_responses_reasoning(self):
        p = Provider('responses','fixture','https://example.invalid',reasoning='high')
        raw = dict(FIXTURES['responses'])
        raw['output'] = [dict(type='reasoning', encrypted_content='fixture-encrypted')] + raw['output']
        m = p.normalize(raw)['message']
        _, body = p.payload(MESSAGES + [m, dict(role='tool',tool_call_id='c1',content='成功')],TOOLS)
        self.assertEqual(body['input'][1]['encrypted_content'],'fixture-encrypted')
        self.assertFalse(body['store'])
        p.close()

    def test_transport_failure(self):
        def fail(request):
            raise httpx.ConnectError('fixture failure')
        p = Provider('chat','fixture','https://example.invalid',retries=0,transport=httpx.MockTransport(fail))
        with self.assertRaisesRegex(RuntimeError,'重试耗尽'):
            p.complete(MESSAGES,TOOLS)
        p.close()

    def test_bad_url(self):
        with self.assertRaises(ValueError):
            Provider('chat','fixture','https://example.invalid?key=fixture')

    def test_retry_exhausted(self):
        p = Provider('chat','fixture','https://example.invalid',retries=0,transport=httpx.MockTransport(lambda r: httpx.Response(503)))
        with self.assertRaisesRegex(RuntimeError,'重试耗尽'):
            p.complete(MESSAGES,TOOLS)
        p.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
