"""统一发布问法并核对正文去重，重算最终token分布。"""

from release_config import path as release_path
import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from datagen.strategic_reading.report import write_report
from datagen.strategic_reading.wording import variants


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    body, displayed = row['messages'][0]['content'].rsplit('\n', 1)
    canonical = row.get('question', displayed)
    prefixes = ('请根据当前页面回答：', '核对页面，不作战略选择：', '请根据已给出的页面作答：', '核对页面后回答：')
    while any(canonical.startswith(prefix) for prefix in prefixes):
        for prefix in prefixes:
            canonical = canonical.removeprefix(prefix)
    if canonical == '请读出候选行中的火、精、店、问、怪，最小/最大数量分别的数值。':
        canonical = '候选行中的火、精、店、问、怪，最小/最大数量分别是多少？'
    if row.get('subtype', '').startswith('牌面_') and '货架' in canonical and '卡牌' not in canonical and '牌面' not in canonical:
        canonical = re.sub(r'货架([0-9]+)', r'货架\1卡牌', canonical, count=1)
    row['question'] = canonical
    row['messages'][0]['content'] = body + '\n' + variants(canonical)[int(row['id'][:8], 16) % 3]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, default=release_path('STYLES_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = p.parse_args()
    result = json.loads((args.release / 'summary.json').read_text())
    assert result['maps_full_rendering'] and result['vocabulary_completed']
    (args.release.parent / 'READY').unlink(missing_ok=True)
    result['released'] = False
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    stage = args.release / 'wording-stage'
    generation = 1
    while stage.exists():
        generation += 1
        stage = args.release / f'wording-stage-{generation}'
    stage.mkdir()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    tok = Tokenizer.from_file(str(args.tokenizer))
    prompt_hashes = set()
    row_ids = set()
    for name in ('page', 'map'):
        for split in ('train', 'exam'):
            rows = [normalize(json.loads(line)) for line in (args.release / f'{name}_{split}.jsonl').open()]
            assert dict(Counter(r['subtype'] for r in rows)) == result[name]['splits'][split]['types']
            lengths = []
            for start in range(0, len(rows), 128):
                batch = rows[start:start+128]
                lengths.extend(len(e.ids) for e in tok.encode_batch(['\n'.join(m['content'] for m in row['messages']) for row in batch]))
            for row in rows:
                signature = hashlib.sha256(row['messages'][0]['content'].encode()).hexdigest()
                assert signature not in prompt_hashes and row['id'] not in row_ids
                prompt_hashes.add(signature)
                row_ids.add(row['id'])
            with (stage / f'{name}_{split}.jsonl').open('x') as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stats = result[name]['splits'][split]
            stats['tokens_min_p25_p50_p75_p95_max'] = np.quantile(lengths, [0,.25,.5,.75,.95,1]).tolist()
            stats['tokens_over4096'] = sum(n > 4096 for n in lengths)
    for file in stage.glob('*.jsonl'):
        shutil.move(str(file), args.release / file.name)
    examples = [normalize(row) for row in json.loads((args.release / 'samples100.json').read_text())]
    assert len(examples) == 100 and all(row['id'] in row_ids for row in examples)
    result['unique_user_prompts'] = len(prompt_hashes)
    result['wording_normalized'] = True
    result['released'] = True
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (args.release / 'samples100.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    write_report(result, examples, args.report, args.release)
    hashes = {}
    for file in sorted(args.release.glob('*.jsonl')):
        with file.open('rb') as stream:
            hashes[file.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    (args.release.parent / 'READY').write_text(json.dumps({'release': args.release.name, 'sha256': hashes}, indent=2) + '\n')
    print(f'完成：{len(row_ids)}条，正文与问题完整去重通过', flush=True)


if __name__ == '__main__':
    main()
