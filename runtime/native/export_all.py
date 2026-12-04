"""同一 Python 进程顺序调用三次文档评测入口，复用 CPU 依赖的导入缓存。"""

import contextlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ours'))


def main():
    from export_game import main as export

    specs = [
        ('DEFECT', 'student_e_v165018.pt', 19),
        ('REGENT', 'regent_student_e8.pt', 20),
        ('SILENT', 'silent_ema_v26428.pt', 23),
    ]
    (ROOT / 'out/traces').mkdir(exist_ok=True)
    for role, filename, fmt in specs:
        folder = ROOT / ('out/eval' if role == 'DEFECT' else 'out/eval-paper') / role
        rows = [json.loads(line) for line in (folder / 'runs_s0.jsonl').read_text().splitlines()]
        assert len(rows) == 50
        seed = next(row['seed'] for row in rows if row['win'])
        seed_file = ROOT / f'out/trace-{role}-seeds.json'
        seed_file.write_text(json.dumps({'seeds': [seed]}))
        trace = ROOT / f'out/traces/{role}.jsonl'
        result = ROOT / f'out/export_eval/{role}/runs_s0.jsonl'
        if trace.exists() and trace.stat().st_size and result.exists():
            finished = [json.loads(line) for line in result.read_text().splitlines()]
            if len(finished) == 1 and not finished[0]['stuck']:
                print(f'{role} 已有完整导出，保留原文件', flush=True)
                continue
        os.environ['TRACE_JSONL'] = str(trace)
        sys.argv = [
            str(ROOT / 'ours/export_game.py'), '--character', role,
            '--ckpt', str(ROOT / 'out/weights' / filename), '--asc', '10-10',
            '--runs', '1', '--seeds-file', str(seed_file), '--envs', '1',
            '--device', 'cpu', '--out', str(ROOT / 'out/export_eval' / role),
            '--req-extra', json.dumps({'obs_format': fmt, 'labels': True}),
        ]
        with (ROOT / f'out/export-{role}.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            export()
        print(f'{role} 逐步导出完成', flush=True)


if __name__ == '__main__':
    main()
