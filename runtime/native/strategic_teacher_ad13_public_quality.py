"""复核全量公开发布、逐房训练索引与示范掩码；保留失败房分母。"""
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from strategic_teacher_check import DATA, write
from strategic_teacher_finalize import OUT
from strategic_tool_public_audit import inspect, reject_constant


def read(path):
    return json.loads(path.read_text(), parse_constant=reject_constant)


def check_job(job, eligible):
    key = job['key']
    base = DATA/'runs'/job['character']/f"A{job['ascension']:02}"/job['seed']
    viewer = read(base/'dialogue.json')
    examples = read(base/'demonstrations.json')
    result = read(base/'result.json')
    battles = read(base/'battles.json')
    errors = []
    for name, value in [('dialogue', viewer), ('demonstrations', examples), ('battles', battles)]:
        inspect(value, key+'/'+name, errors)
    assert not errors, errors[:10]
    assert viewer['meta']['complete'] and result['all_rooms_checked'], key
    rooms = viewer['rooms']
    indices = {i for i, room in enumerate(rooms) if room['training_usable']}
    assert indices == eligible[key], key
    assert len(indices) == result['training_usable_rooms'], key
    assert len(rooms) == result['total_rooms'], key
    assert all(all(rooms[i]['checks'].values()) and rooms[i]['tokens'] <= 4096 for i in indices), key
    assert all(example['training_usable'] == rooms[example['room_index']]['training_usable'] for example in examples), key
    if result['win'] is None:
        assert not indices and viewer['meta']['outcome'] == 'unknown', key
    counts = Counter(games=1, rooms=len(rooms), usable_rooms=len(indices), demonstrations=len(examples), unknown_games=result['win'] is None)
    for room in rooms:
        for name, passed in room['checks'].items():
            if not passed:
                assert not room['training_usable'], key
                counts['disabled:'+name] += 1
    return counts


def main():
    jobs = read(DATA/'jobs.json')
    report = read(DATA/'reports/ad12/summary.json')
    eligible = defaultdict(set)
    count = 0
    with (DATA/'training-rooms.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            assert row['training_usable'] and row['room_index'] not in eligible[row['key']]
            eligible[row['key']].add(row['room_index'])
            count += 1
    assert count == report['usable_rooms'] == 400276
    counts = Counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        for offset in range(0, len(jobs), 24):
            for result in pool.map(lambda job: check_job(job, eligible), jobs[offset:offset+24]):
                counts.update(result)
            if offset % 240 == 0:
                print(json.dumps({'public_quality_games':counts['games'],'games':len(jobs)}), flush=True)
    assert counts['games'] == 8250 and counts['rooms'] == report['rooms']
    assert counts['usable_rooms'] == report['usable_rooms'] and counts['unknown_games'] == 2
    assert counts['disabled:unique_names_and_native_attributes'] == 2
    public_files = sorted((OUT/'viewer').glob('*.json'))
    assert len(public_files) == 6
    errors = []
    public_rooms = 0
    for path in public_files:
        value = read(path)
        inspect(value, path.name, errors)
        viewers = [value] if 'rooms' in value else [entry for entries in value['categories'].values() for entry in entries]+value['events']
        for viewer in viewers:
            assert viewer['rooms'] and all(room['training_usable'] for room in viewer['rooms'])
            public_rooms += len(viewer['rooms'])
    assert not errors, errors[:10]
    write(OUT/'public-quality-final.json', {'counts':dict(counts),'training_index_rows':count,'public_json_files':len(public_files),'public_rooms_including_repeated_samples':public_rooms,'privacy_errors':errors,'nonfinite_json_values':0,'all_training_masks_match_rooms':True,'empty_room_policy':'两局卡住末战无对话，占位计长0，整局不可用','complete':True})
    print(json.dumps({'complete':True,'counts':dict(counts)}), flush=True)


if __name__ == '__main__':
    main()
