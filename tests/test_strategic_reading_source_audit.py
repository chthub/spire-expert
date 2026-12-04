"""整局隔离与公开词汇普查的最小回归。"""
import io
import json
import tarfile

from datagen.strategic_reading.source_audit import (
    archived_viewers,
    census,
    evaluation_seeds,
)


def test_excludes_actual_evaluations_not_entire_seed_pool(tmp_path):
    mixed = tmp_path / 'entries.json'
    mixed.write_text(json.dumps([{'seed': 'A'}]))
    folder = tmp_path / 'eval' / 'IRONCLAD'
    folder.mkdir(parents=True)
    (folder / 'runs_s0.jsonl').write_text(json.dumps({'seed': 'B'}) + '\n')
    (folder / 'pool.json').write_text(json.dumps({'seeds': ['C']}))
    excluded, evidence = evaluation_seeds(mixed, folder.parent)
    assert {'A', 'B', '0', '19'} <= excluded
    assert 'C' not in excluded
    assert len(evidence) == 2


def test_census_never_counts_assistant_predictions():
    viewer = {'rooms': [{'turns': [
        {'role': 'user', 'text': '公开局面:\n  玩家: 50/80|金币99|药水（1/2）: 1:瓶中精灵\n'},
        {'role': 'tool', 'text': '{停点: 下一项不合法, 已执行: 1, 下一项: 2, 错误: 金币不足}'},
        {'role': 'assistant', 'text': '可选牌面: 不应计入'},
    ]}]}
    marks, fields, stops, roles = census(viewer)
    assert marks['药栏占用/容量'] == 1
    assert marks['可选牌面'] == 0
    assert stops == {'下一项不合法': 1}
    assert fields['玩家'] == 1
    assert roles['assistant'] == 1


def test_archive_is_streamed_without_extracting_paths(tmp_path):
    path = tmp_path / 'input.tar.gz'
    with tarfile.open(path, 'w:gz') as archive:
        for name in ['../escape.py', './run/viewer.json']:
            blob = json.dumps({'rooms': []}).encode()
            member = tarfile.TarInfo(name)
            member.size = len(blob)
            archive.addfile(member, io.BytesIO(blob))
    assert list(archived_viewers(path)) == [('./run/viewer.json', {'rooms': []})]
    assert not (tmp_path.parent / 'escape.py').exists()
