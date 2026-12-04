"""停止路线采集后的第一阶段交付：先隔离额外回合标记未通过核验的对话。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from datagen.combat_tools.collect import rows, write_line


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    p.add_argument('report', type=Path)
    p.add_argument('prior_log', type=Path)
    a = p.parse_args()
    log = a.prior_log.read_text(encoding='utf-8')
    # 上一次完整分词和复验已跑到最终覆盖 gate；子集沿用同样的逐条证明。
    if '逐字节通过 500 段' not in log or '全量数据未覆盖所有用法' not in log:
        raise ValueError('没有首次验收的全量分词及重放记录')
    src = a.dataset / 'train.jsonl'
    draft = src.with_suffix('.partial')
    count, errors, tags, checks, ids = Counter(), Counter(), Counter(), Counter(), set()
    with draft.open('w', encoding='utf-8') as out:
        for row in rows(src):
            if row['checks'].get('普通页误标额外'):
                count['隔离未核验额外标记'] += 1
                continue
            ident = row['id']
            if row['split'] != 'train' or ident in ids or not row.get('signature'):
                raise ValueError(f'{ident} 缺签名、重复或切分错误')
            ids.add(ident)
            opening = row['messages'][1]['content']
            count['训练回合'] += 1
            count['计划路线'] += '\n计划路线: ' in opening
            count['路线带历史'] += bool(re.search(r'\n计划路线: .+→\[', opening))
            checks.update(row['checks'])
            tags.update(row['tags'])
            if row['kind'] == 'correction':
                errors[row['subtype']] += 1
            write_line(out, row)
    required = {'使用药水', '选择屏', '已给稀有牌描述，直接行动', '抽到新牌后续接', '新回合另开', '停点截断续接'}
    if (not required <= tags.keys() or len(errors) != 4 or not count['路线带历史']
            or any(checks[k] for k in ('目标违规', '普通页误标额外', '真实额外开场漏标', '回合号不符', '开场待选择有后缀'))):
        raise ValueError(f'隔离后验收失败：{checks}，{count}，{errors}')
    original = src.with_name('train.before-extra-quarantine.jsonl')
    if original.exists():
        raise ValueError('隔离已经完成')
    original.hardlink_to(src)
    draft.replace(src)
    report = {'counts': count, 'checks': checks, 'tags': tags, 'errors': errors}
    a.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
