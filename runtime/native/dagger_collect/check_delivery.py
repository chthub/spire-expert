"""全量结束后核对两份成品内容、完整局数与逐点隔离断言。"""
from release_config import path as release_path
import concurrent.futures
import hashlib
import json
from pathlib import Path
BASE = Path(str(release_path('DAGGER_WORK', 'local/dagger-v2model') / ''))
LOCAL = BASE / 'data/strategic_dagger_v2model'
DEST = Path(str(release_path('DATA_ROOT', 'data') / 'strategic_dagger_v2model'))

def digest(path, secret=b''):
    value = hashlib.sha256()
    previous = b''
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            if secret:
                assert secret not in previous + block, '发现服务密钥:' + str(path)
                previous = block[-len(secret):]
            value.update(block)
    return value.hexdigest()

def main():
    key_file = BASE / 'key'
    secret = key_file.read_bytes().strip() if key_file.exists() else b''
    files = sorted((p for p in LOCAL.rglob('*') if p.is_file()))
    hashes = []
    model_requests = 0
    expected_system = '你在打《杀戮尖塔2》，用工具行动。\n每次调用一个工具，读结果再继续。'

    def verify_file(path):
        requests = 0
        relative = path.relative_to(LOCAL)
        expected = digest(path, secret)
        assert expected == digest(DEST / relative, secret), str(relative)
        if path.suffix == '.gz':
            import gzip
            with gzip.GzipFile(path, 'rb') as stream:
                for line in stream:
                    if secret:
                        assert secret not in line, '压缩记录中发现服务密钥:' + str(relative)
                    record = json.loads(line)
                    if record.get('kind') == 'request':
                        assert record['messages'][0] == {'role': 'system', 'content': expected_system}, str(relative)
                        requests += 1
        return (f'{expected}  {relative}\n', requests)
    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as pool:
        for i, (line, requests) in enumerate(pool.map(verify_file, files), 1):
            hashes.append(line)
            model_requests += requests
            if i % 1000 == 0:
                print(json.dumps({'verified_files': i, 'total': len(files)}), flush=True)
    (DEST / 'SHA256SUMS').write_text(''.join(hashes))
    jobs = json.loads((BASE / 'jobs.json').read_text())
    assert len(jobs) == 2000
    points = 0
    expected_requests = 0
    for job in jobs:
        folder = BASE / 'runs' / job['key']
        result = json.loads((folder / 'result.json').read_text())
        assert result['complete'] and result['terminal'] and (not result['stuck']), job['key']
        expected_requests += result['model_requests']
        labels = json.loads((folder / 'labels.json').read_text())
        assert len(labels) == result['model_requests'] + len(result.get('fallbacks', []))
        assert [t['point'] for t in labels] == list(range(len(labels)))
        assert all((t['original_state_unchanged'] for t in labels))
        published = json.loads((LOCAL / 'decisions' / (job['key'] + '.json')).read_text())
        assert len(published) == len(labels)
        first = None
        for tag in published:
            if not tag['prior_divergence'] and tag.get('net_equal') is False:
                assert first is None
                first = tag['point']
                assert tag['steps_since_first_divergence'] == 0
            if tag['prior_divergence']:
                assert first is not None
                assert tag['steps_since_first_divergence'] == tag['point'] - first
        points += len(labels)
    assert model_requests == expected_requests
    summary = json.loads((DEST / 'manifest.json').read_text())
    assert summary['usable_rooms'] == summary['usable_checks_passed']
    check = {'games': len(jobs), 'points': points, 'original_state_unchanged': points, 'files_readback_equal': len(files), 'service_key_absent': bool(secret), 'requests_with_exact_system': model_requests, 'usable_rooms': summary['usable_rooms'], 'three_checks_passed': summary['usable_checks_passed']}
    (BASE / 'delivery-check.json').write_text(json.dumps(check, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(check, ensure_ascii=False))
if __name__ == '__main__':
    main()
