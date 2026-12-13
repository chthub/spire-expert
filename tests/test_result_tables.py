"""数字表溯源、空单元格和GPT配对汇总回归。"""
import hashlib
import json
import math
from pathlib import Path
import pytest
from release_tools.result_tables import extract

ROOT = Path(__file__).resolve().parents[1]


def test_table_keeps_empty_last_cell(tmp_path):
    p = tmp_path/'source.md'
    p.write_text('# 数字\n| 指标 | 胜场 | 空列 |\n|---|---|---|\n| 合计 | 1/10 | |\n')
    doc = extract(p, 'source.md', {1})
    row = doc['tables'][0]['rows'][0]
    assert row['cells'][-1]['raw'] == ''
    ratio = row['cells'][1]['ratios'][0]
    assert (ratio['numerator'], ratio['denominator']) == (1,10)
    assert ratio['source']['file'] == 'source.md'
    assert ratio['source']['table'].endswith('表1')
    assert ratio['source']['line'] == 4


def test_gpt_fifty_paired_counts():
    doc = json.loads((ROOT/'results/gpt_a10_50.json').read_text())
    game = next(t for t in doc['tables'] if t['ordinal'] == 8)
    assert len(game['rows']) == 50
    outcomes = [[c['outcome'] for c in r['cells'][1:]] for r in game['rows']]
    assert [sum(r[i] for r in outcomes) for i in range(5)] == [1,36,12,24,23]
    for i,expected in [(3,(0,1,24,25)),(1,(1,0,35,14))]:
        counts = tuple(sum((r[0],r[i]) == pattern for r in outcomes) for pattern in [(True,True),(True,False),(False,True),(False,False)])
        assert counts == expected
        b,c = counts[1:3]
        p = min(1.0, 2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))/2**(b+c))
        pair = next(t for t in doc['tables'] if t['ordinal'] == 2)
        row = pair['rows'][0 if i == 3 else 1]
        assert p == pytest.approx(row['cells'][-1]['numbers'][0]['value'], rel=1e-8)


def test_all_results_have_numeric_sources():
    index = json.loads((ROOT/'results/index.json').read_text())
    assert {Path(item['path']).name for item in index['files']} == {
        'unified_v1.json', 'unified_v2.json', 'unified_v25.json',
        'unified_v3.json', 'gpt_a10_50.json', 'gpt_400.json',
        'act1_eval.json', 'combat_fullrun.json', 'gpt_lookup_share.json',
        'unified_v4.json', 'unified_v5.json', 'late_evaluations.json', 'late_sources.json',
        'late_training.json', 'transfer_gap.json', 'costs.json',
    }
    manifest = json.loads((ROOT/'results/late_sources.json').read_text())
    for item in index['files']:
        doc = json.loads((ROOT/item['path']).read_text())
        if 'sha256' in item:
            assert hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest() == item['sha256']
        if doc['schema'] == 'spire-expert-source-manifest-v2':
            assert doc['groups']
            for number, group in enumerate(doc['groups']):
                assert group['id'] == number and group['files'] >= 1
                assert not Path(group['root']).is_absolute()
                assert len(group['sha256']) == 64
                assert all(pointer.startswith('/') for pointer in group['json_pointers'])
            continue
        assert len(doc['tables']) == item['tables']
        if doc['schema'] == 'spire-expert-gpt-sweep-v1':
            assert doc['games'] == 400
            assert len(doc['tables']) == 8
            assert sum(table['games'] for table in doc['tables']) == 400
            for table in doc['tables']:
                assert table['games'] == 50
                assert table['source']['sha256'] == item['source_sha256']
                assert len(table['source']['rows']) == 50
                assert table['win_ratio'] == f"{table['wins']}/50"
                assert table['evaluation']['date'] == '2026-12-03'
            continue
        if 'source_sha256' in item and 'source_sha256' in doc:
            assert doc['source_sha256'] == item['source_sha256']
        elif 'source_sha256' in item:
            assert Path(item['path']).name in {'combat_fullrun.json', 'act1_eval.json'}
            assert all(isinstance(row, list) for t in doc['tables'] for row in t['rows'])
        allowed = {doc['source_file']}
        if isinstance(doc.get('provenance'), list):
            allowed.update(p['file'] for p in doc['provenance'])
        for table in doc['tables']:
            for row in table['rows']:
                if isinstance(row, list):
                    # 既有简表没有逐单元格结构，保留其原格式。
                    assert len(row) == len(table['columns'])
                    assert doc['source_file']
                    continue
                for cell in row['cells']:
                    for number in cell['numbers']:
                        source = number['source']
                        if 'input_group' in source:
                            assert source['manifest'] == 'results/late_sources.json'
                            assert 0 <= source['input_group'] < len(manifest['groups'])
                        else:
                            assert source['file'] in allowed
                            assert source['table'] == table['title']
