"""冻结清单只导出统计量。"""
import json

from release_tools.late_training import export


def test_manifest_numeric_export(tmp_path):
    for version in ['unified_v4_r5', 'unified_v5']:
        folder = tmp_path / version
        folder.mkdir()
        (folder / 'manifest.json').write_text(json.dumps(dict(
            total_unique_training_rows=100,
            instruction_language_counts={'zh': 60, 'en': 40},
            train_files=[dict(path='/private/data/routes.jsonl', rows=10)],
            private_text='不应复制的文本'), ensure_ascii=False))
    data = export(tmp_path)
    serialized = json.dumps(data, ensure_ascii=False)
    assert '/private' not in serialized
    assert '不应复制' not in serialized
    assert len(data['tables']) == 2
    assert data['tables'][0]['rows'][0]['cells'][1]['source']['json_pointer'] == '/total_unique_training_rows'
    assert data['tables'][0]['rows'][-1]['cells'][1]['raw'] == '10'
