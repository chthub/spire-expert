"""分词核对、监督计数与数据卡实测附表；不连接推理服务。"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from datagen.combat_tools.collect import exclusion, rows
from datagen.combat_tools.examples import audit_page, stop_line
from train.sft.combat_tools_train import BASE, features, stat


def inspect(directory):
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    excluded, _, _ = exclusion()
    report = {}
    source_runs, holdout_runs = set(), set()
    for name in ('train', 'quiz', 'imitation'):
        lengths, supervised, played = [], [], Counter()
        stops, kinds, calls, offered = Counter(), Counter(), Counter(), Counter()
        for r in rows(directory / f'{name}.jsonl'):
            run = (r['character'], r['seed'])
            assert run[1] >= 100 and run not in excluded
            (source_runs if name == 'train' else holdout_runs).add(run)
            for message in r['messages']:
                if message['role'] in {'user', 'tool'}:
                    audit_page(message['content'])
            f = features(tk, r)
            assert len(f['input_ids']) <= 16384
            lengths.append(len(f['input_ids']))
            supervised.append(sum(f['completion_mask']))
            kinds[r['kind']] += 1
            calls[r.get('calls', 0)] += 1
            seen = set()
            for i, assistant in enumerate(r['messages'][:-1]):
                if not assistant.get('tool_calls'):
                    continue
                fn = assistant['tool_calls'][0]['function']
                payload = r['messages'][i+1]['content']
                if fn['name'] in {'查看', '百科'}:
                    key = fn['name'], fn['arguments']
                    assert key not in seen
                    seen.add(key)
                    stops['查询'] += 1
                    continue
                stop = stop_line(payload)
                if '项不合法：' in stop:
                    assert i not in r['supervise']
                    stops['下一项不合法'] += 1
                else:
                    stops[stop.split('：')[0]] += 1
                if r['kind'] == 'demo' and fn['name'] == '出牌':
                    offered[len(json.loads(fn['arguments'])['序列'])] += 1
                    result = payload.split('停在:', 1)[0].split('敌方行动:', 1)[0].split('回合开始:', 1)[0]
                    played[len(re.findall(r'^\d+\. \d+号 ', result, re.MULTILINE))] += 1
        report[name] = {'rows': len(lengths), 'kinds': kinds, 'tokens': stat(lengths),
                        'token_total': sum(lengths), 'supervised_tokens': stat(supervised),
                        'supervised_total': sum(supervised), 'stop': stops, 'calls_per_turn': calls,
                        'demo_cards_per_play_call': played, 'demo_requested_per_play_call': offered}
    assert not (source_runs & holdout_runs)
    report['train_runs_character_seed'] = len(source_runs)
    report['holdout_runs_character_seed'] = len(holdout_runs)
    report['eval_overlap'] = 0
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', type=Path)
    args = p.parse_args()
    report = inspect(args.dataset)
    (args.dataset / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
