"""从冻结清单导出第四、五版训练规模，不读取训练样本。"""
import argparse
import json
from pathlib import Path
from typing import Any

from release_tools.late_results import coordinate, dump, percent, sha
from release_tools.result_tables import cell

KEYS = ['total_unique_training_rows', 'total_training_sequence_exposures',
        'actual_optimizer_steps_planned', 'unique_qualified_general_replay',
        'instruction_language_counts', 'sampling_instruction_language_counts',
        'first_act_routes', 'low_hp_qualified_all', 'act1_shops_accepted',
        'general_weighted_supervision_share', 'sequence_ratio_domain_to_general',
        'source_loss_weights', 'domain_rows', 'general_supervised_tokens']


def export(data_root) -> dict[str, Any]:
    tables = []
    provenance = []
    for directory in ['unified_v4_r5', 'unified_v5']:
        path = data_root / directory / 'manifest.json'
        text = path.read_text()
        data = json.loads(text)
        name = f'training-manifests/{directory}/manifest.json'
        digest = sha(path.read_bytes())
        provenance.append(dict(file=name, sha256=digest))
        rows = []
        def add(label, pointer, value):
            source = dict(file=name, sha256=digest, table=directory + '/冻结训练规模', json_pointer=pointer, **coordinate(text, pointer))
            rows.append(dict(cells=[cell(label, source), dict(cell(str(value), source), source=source)]))
        def walk(value, pointer):
            if isinstance(value, dict):
                for key, child in value.items():
                    walk(child, pointer + '/' + key.replace('~', '~0').replace('/', '~1'))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                add(pointer, pointer, value)
        for key in KEYS:
            if key in data:
                walk(data[key], '/' + key)
        for i, entry in enumerate(data['train_files']):
            # 只显示数据类别名和行数，不复制文件路径或样本。
            add(Path(entry['path']).name + '/行数', f'/train_files/{i}/rows', entry['rows'])
        domain = sum(entry['rows'] for entry in data['train_files'])
        add('train_files行数合计', '/train_files', domain)
        if 'general_weighted_supervision_share' in data:
            add('通用监督份额（占全部加权监督）', '/general_weighted_supervision_share',
                percent(data['general_weighted_supervision_share'], 1) + '%')
        tables.append(dict(title=directory + '/冻结训练规模', columns=['指标', '值'],
                           evaluation=dict(name='冻结训练规模', date=None, denominators='序列数量与监督权重；逐行给出指标名。'), rows=rows))
    return dict(schema='spire-expert-numeric-tables-v1', source_file='冻结训练清单汇总', source_sha256=None, provenance=provenance, tables=tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    a = parser.parse_args()
    path = a.out / 'late_training.json'
    data = export(a.data)
    dump(path, data)
    index_path = a.out / 'index.json'
    index = json.loads(index_path.read_text())
    index['files'] = [r for r in index['files'] if r['path'] != path.as_posix()]
    index['files'].append(dict(path=path.as_posix(), schema=data['schema'], sha256=sha(path.read_bytes()), tables=len(data['tables']), date=None))
    dump(index_path, index)


if __name__ == '__main__':
    main()
