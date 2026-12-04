"""revision7实际房间正文长度；现有system与八工具模板只作长度对照。"""

from release_config import path as release_path
import json
import os
import time
from pathlib import Path

from strategic_token_report import measure, tokenizer

OLD = release_path('STRATEGIC_REVISION7_TOKENS_LOCAL_LOCAL_STRATEGIC_REVISION6_V3_FULL150', 'local/local-strategic-revision6-v3-full150')
NEW = release_path('STRATEGIC_REVISION7_TOKENS_LOCAL_LOCAL_STRATEGIC_REVISION7_FULL150', 'local/local-strategic-revision7-full150')
REVIEW = release_path('STRATEGIC_REVISION7_TOKENS_LOCAL_LOCAL_STRATEGIC_REVISION7_NEW40_V4', 'local/local-strategic-revision7-new40-v4')
OUT = release_path('STRATEGIC_REVISION7_TOKENS_LOCAL_TOKEN_FINAL_JSON', 'local/token-final.json')


def wait_complete(root, expected):
    while True:
        try:
            rows = json.loads((root / 'summary.json').read_text())
            if len(rows) == expected:
                failures = [row for row in rows if row.get('status') == 'error']
                assert not failures, failures
                assert all(json.loads((root / row['key'] / 'viewer.json').read_text())['meta']['complete'] for row in rows)
                return
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        pid = int((root / 'run.pid').read_text())
        os.kill(pid, 0)
        time.sleep(30)


def main():
    tok = tokenizer()
    print('27B分词器就绪，等待两组实际执行全部完成', flush=True)
    wait_complete(NEW, 150)
    wait_complete(REVIEW, 40)
    result = {'tokenizer': 'Qwen3.8-27B', 'scope': '全部实际user/assistant/tool/auto原文换行连接，不筛失败房；含模板统计沿用现有system与当前八工具声明作长度对照，本轮不定训练system。', 'revision6_150': measure(OLD, tok), 'revision7_150': measure(NEW, tok), 'revision7_review40': measure(REVIEW, tok, pattern='review-*/viewer.json')}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = ['# 全部实际房间 token 分布', '', result['scope'], '', '| 数据 | 房型 | 房间数 | 最小/P25/中位/P75/P90/最大 |', '|---|---|---|---|']
    for version in ('revision6_150', 'revision7_150', 'revision7_review40'):
        for kind, stats in result[version]['by_type'].items():
            lines.append('|' + version + '|' + kind + '|' + str(stats['n']) + '|' + '/'.join(str(stats[key]) for key in ('min', 'p25', 'median', 'p75', 'p90', 'max')) + '|')
        count = sum(row['template_tokens'] > 4096 for row in result[version]['details'])
        lines.extend(['', f'{version}：完整旧模板超过4096 token {count}/{result[version]["rooms"]}房。', ''])
    OUT.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('token统计完成', flush=True)


if __name__ == '__main__':
    main()
