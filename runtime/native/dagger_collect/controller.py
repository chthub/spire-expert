"""20局验收后采满2000局，检查并发布；整批独立于交互会话。"""
from release_config import path as release_path
import json
import os
import subprocess
import time
from pathlib import Path
from runtime.native.dagger_collect import batch
BASE = batch.BASE
HERE = Path(__file__).resolve().parent
PYTHON = ['uv', 'run', '--no-project', '--python', '/tmp/alphadefect-xver/venv/bin/python']

def command(args, name):
    with (BASE / (name + '.log')).open('a') as log:
        subprocess.run(PYTHON + args, stdout=log, stderr=subprocess.STDOUT, check=True)

def main():
    smoke = batch.jobs()[:20]
    while not all(((BASE / 'runs' / j['key'] / 'result.json').exists() for j in smoke)):
        time.sleep(30)
    while not (BASE / 'smoke-complete.json').exists():
        time.sleep(5)
    command([str(HERE / 'finish.py'), '--smoke'], 'smoke-verify')
    summary = json.loads((BASE / 'smoke-verification/summary.json').read_text())
    assert summary['games'] == 20 and (not summary['failures']), summary['failures']
    assert summary['usable_rooms'] > 0
    for job in smoke:
        tags = json.loads((BASE / 'runs' / job['key'] / 'labels.json').read_text())
        assert all((t['original_state_unchanged'] for t in tags))
        assert not any(('样本初始公开页面' in (t.get('error') or '') for t in tags))
    batch.write(BASE / 'smoke-acceptance.json', summary)
    command([str(HERE / 'batch.py'), 'formal'], 'formal')
    assert (BASE / 'formal-complete.json').exists(), '新类别失败超过2%，批量已暂停'
    pid = int((BASE / 'service.pid').read_text())
    process = Path(f'/proc/{pid}/cmdline')
    if process.exists() and str(HERE / 'service.py').encode() in process.read_bytes():
        os.killpg(pid, 15)
    command([str(HERE / 'finish.py')], 'finish')
    summary = json.loads((BASE / 'verification/summary.json').read_text())
    assert summary['games'] + len([f for f in summary['failures'] if not (BASE / 'runs' / f['key'] / 'result.json').exists()]) == 2000
    assert summary['usable_rooms'] == summary['usable_checks_passed']
    command([str(HERE / 'publish.py')], 'publish')
    command([str(HERE / 'check_delivery.py')], 'delivery-check')
if __name__ == '__main__':
    main()
