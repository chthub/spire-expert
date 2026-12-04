"""发布只读原数据上的过滤版入口，写回校验所有新文件和两个引用链接。"""
from __future__ import annotations
from release_config import path as release_path
import json
import os
from runtime.native.dagger_collect.fix_training_entry import OUT, SOURCE, VERSION, digest, room_key
DEST = SOURCE.with_name(VERSION)

def ratio(n, d):
    return f'{n}/{d}（{100 * n / d:.2f}%）'

def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    selected = [json.loads(line) for line in (OUT / 'training-rooms.jsonl').read_text().splitlines()]
    excluded = [json.loads(line) for line in (OUT / 'excluded-stops.jsonl').read_text().splitlines()]
    assert len(selected) == summary['training_rows'] == 102363
    assert len(excluded) == summary['newly_excluded_rows'] == 1366
    rooms = {room_key(row) for row in excluded if row['page_type'] == 'MINIGAME'}
    assert len(rooms) == 299
    assert all((row['page_type'] != 'MINIGAME' and row['behavior_executor'] != 'fallback' and (room_key(row) not in rooms) for row in selected))
    assert sum((row['page_type'] == 'MINIGAME' for row in excluded)) == 1038
    assert sum((row['behavior_executor'] == 'fallback' for row in excluded)) == 16
    assert all((row['training_usable'] is True for row in selected))
    assert all((row['training_usable'] is False for row in excluded))
    assert len({row['key'] for row in selected + excluded}) == 103729
    assert digest(SOURCE / 'manifest.json') == summary['source_manifest_sha256']
    assert digest(SOURCE / 'SHA256SUMS') == summary['source_sha256sums_sha256']
    assert digest(SOURCE / 'training-rooms.jsonl') == summary['source_training_index_sha256']
    call = summary['within_room_calls']
    assert sum((row['room_call_ordinal'] >= 2 for row in selected)) == call['after_filter_later']
    text = f'# 第二版模型纠偏：过滤版训练入口\n\n本版仅发布过滤后的训练索引与审查记录，复用相邻只读版本`strategic_dagger_v2model`的原对话和实际执行记录，不复制或改写原标签。训练只读取本目录`training-rooms.jsonl`。\n\n|项目|数量|\n|---|---:|\n|原训练入口|103729|\n|水晶球整房排除|1350|\n|其中MINIGAME|1038|\n|其中同房EVENT|299|\n|其中同房REWARDS|13|\n|fallback排除|16|\n|水晶球整房与fallback重叠|0|\n|新训练入口|{len(selected)}|\n\n每个停点独立重开完整页面，不带同房间之前的历史。\n同一房间按原始对局键、引擎act、floor和coord识别；调用序号按全部原始停点先计数，再进行训练过滤。模拟器自动推进的原生动作不另计调用。\n\n- 原入口同房第2次及以后调用：{ratio(call['before_filter_later'], call['before_filter_total'])}。\n- 新入口同房第2次及以后调用：{ratio(call['after_filter_later'], call['after_filter_total'])}。\n- 独立完整页结构已核对：103729/103729个原训练候选均恰有1条user、1条assistant，user为首条且context_reset=true。\n\n`excluded-stops.jsonl`保留新增排除的每个停点及实际执行者；`room-call-ordinals.jsonl`保存房间序号和纳入结果。原执行者字段缺失的9条保持null，未改写成model或fallback。\n\n`runs`、`decisions`为指向只读源版本的相对符号链接。原对话中的training_usable保留源版本含义，本版训练资格以新版索引为准。manifest钉住源版本manifest、SHA清单及原训练索引的SHA256。\n'
    (OUT / 'README.md').write_text(text)
    manifest = {**summary, 'training_ready': True, 'symlinks': {'runs': '../strategic_dagger_v2model/runs', 'decisions': '../strategic_dagger_v2model/decisions'}}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    assert not DEST.exists(), '过滤版已存在，不原地覆盖'
    stage = DEST.with_name(VERSION + '-publishing')
    stage.mkdir(exist_ok=True)
    names = ['training-rooms.jsonl', 'excluded-stops.jsonl', 'room-call-ordinals.jsonl', 'summary.json', 'README.md', 'manifest.json']
    hashes = {}
    for name in names:
        content = (OUT / name).read_bytes()
        target = stage / name
        target.write_bytes(content)
        hashes[name] = digest(OUT / name)
        assert digest(target) == hashes[name], name
    sums = ''.join((f'{hashes[name]}  {name}\n' for name in sorted(hashes)))
    (OUT / 'SHA256SUMS').write_text(sums)
    (stage / 'SHA256SUMS').write_text(sums)
    assert digest(stage / 'SHA256SUMS') == digest(OUT / 'SHA256SUMS')
    for name, target in manifest['symlinks'].items():
        link = stage / name
        if not link.is_symlink():
            os.symlink(target, link)
        assert os.readlink(link) == target
        assert link.resolve() == (SOURCE / name).resolve()
    reread = [json.loads(line) for line in (stage / 'training-rooms.jsonl').read_text().splitlines()]
    assert reread == selected
    rejected = [json.loads(line) for line in (stage / 'excluded-stops.jsonl').read_text().splitlines()]
    assert rejected == excluded
    assert {entry.name for entry in stage.iterdir()} == {*names, 'SHA256SUMS', 'runs', 'decisions'}
    stage.replace(DEST)
    for name, expected in hashes.items():
        assert digest(DEST / name) == expected
    assert digest(DEST / 'SHA256SUMS') == digest(OUT / 'SHA256SUMS')
    proof = {'destination': str(DEST), 'files_sha256_checked': len(hashes) + 1, 'sha256_mismatches': 0, 'training_rows_checked': len(reread), 'excluded_rows_checked': len(rejected), 'links_checked': 2, 'source_unchanged': True, 'counts': summary['counts'], 'within_room_calls': call, 'training_index_sha256': hashes['training-rooms.jsonl']}
    (OUT / 'delivery-complete.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    sidecar = DEST.with_name(VERSION + '.delivery.json')
    sidecar.write_bytes((OUT / 'delivery-complete.json').read_bytes())
    assert sidecar.read_bytes() == (OUT / 'delivery-complete.json').read_bytes()
    print(json.dumps(proof, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
