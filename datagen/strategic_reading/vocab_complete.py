"""补齐附魔后缀、房间坐标及层数字段，重算读页题配比与长度。"""

from release_config import path as release_path
import argparse
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from datagen.strategic_reading.build import Pool, digest, graph_digest, load, publish
from datagen.strategic_reading.pages import bad_raw
from datagen.strategic_reading.report import write_report
from sim.compact_view import format_compact_text, parse_compact_text
from sim.native_strategic import NativeStrategicAdapter
from sim.native_strategic_game import NativeStrategicGame
from sim.strategic_card_refs import deck_names
from sim.strategic_presentation import visible_snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--refresh', action='store_true', help='在本次未使用的版本内重新核对词汇；输出独立阶段目录')
    p.add_argument('--include-native-pilot', action='store_true', help='补入小批清单中已完成原生快照、暂缺完整对话的局')
    p.add_argument('--weights', type=Path)
    p.add_argument('--exclusions', type=Path)
    p.add_argument('--tokenizer', type=Path, default=release_path('VOCAB_COMPLETE_LOCAL_TOKENIZER_JSON', 'local/tokenizer.json'))
    args = p.parse_args()
    result = load(args.release / 'summary.json')
    if result.get('vocabulary_completed') and not args.refresh:
        raise ValueError('附魔词汇已完成，请使用新版本目录')
    result['released'] = False
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    if args.include_native_pilot:
        from datagen.strategic_reading.source_audit import census
        from datagen.strategic_reading.sources import freeze
        included = {record['seed'] for record in result['sources']}
        exam_counts = Counter(record['character'] for record in result['sources'] if record['split'] == 'exam')
        target = max(exam_counts.values(), default=4)
        excluded = set(map(str, load(args.exclusions or args.source / 'exclusions.json')['excluded_seeds']))
        for job in sorted(load(args.source / 'pilot-jobs.json'), key=lambda j: digest(j['seed'])):
            if job['seed'] in included or job['seed'] in excluded:
                continue
            try:
                folder = freeze(args.source, job['key'], args.release.parent / 'input-cache')
            except FileNotFoundError:
                continue
            viewer_path = args.source / 'runs' / job['character'] / job['key'].split('-')[2] / job['seed'] / 'dialogue.json'
            split = result.get('seed_assignments', {}).get(job['seed'], 'exam' if exam_counts[job['character']] < target else 'train')
            if split == 'exam':
                exam_counts[job['character']] += 1
            record = {k: job[k] for k in ('key', 'seed', 'character')}
            record.update(split=split, extended=True, native_only=not viewer_path.exists())
            evidence = viewer_path if viewer_path.exists() else folder / 'decisions.jsonl.gz'
            record['sha256'] = hashlib.sha256(evidence.read_bytes()).hexdigest()
            if viewer_path.exists():
                a, b, c, _ = census(load(viewer_path))
                for field, counter in [('vocabulary', a), ('fields', b), ('stops', c)]:
                    values = Counter(result[field])
                    values.update(counter)
                    result[field] = dict(values)
            result['sources'].append(record)
            included.add(job['seed'])
    pool = Pool()
    pending = defaultdict(list)
    isolated_drops = 0
    prediction_drops = 0
    pool.seen.update(result['page']['verified_candidates'])
    pool.failures.update(result['page']['mismatches'])
    for split in ('train', 'exam'):
        with (args.release / f'page_{split}.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                if row['subtype'] == '商店_名称':
                    pool.seen['商店_名称'] += 1
                    body, displayed_question = row['messages'][0]['content'].rsplit('\n', 1)
                    question = row.get('question', displayed_question)
                    number = int(question.rsplit('货架', 1)[1].partition('的')[0])
                    shown = parse_compact_text(body)['公开局面']['当前决策']['货架'][number].partition(', $')[0]
                    if shown != row['messages'][1]['content']:
                        pool.failures['商店_名称'] += 1
                        continue
                if row['subtype'] == '执行预测_奖励调用':
                    body, displayed_question = row['messages'][0]['content'].rsplit('\n', 1)
                    question = row.get('question', displayed_question)
                    arguments, _ = json.JSONDecoder().raw_decode(question[question.index('{'):])
                    group_number, pick = arguments['领取'][0]
                    group = parse_compact_text(body)['公开局面']['当前决策']['奖励'][group_number]
                    card = next(iter(group.values()))[pick - 1].split(' ', 1)[1]
                    name = card.partition('（')[0]
                    payload = json.loads(row['messages'][1]['content'])
                    if payload.get('变化') != {'牌组': '新增' + name}:
                        prediction_drops += 1
                        continue
                if not row.get('map_id'):
                    pending[row['seed']].append(row)
                    continue
                pool.rows[split, row['subtype']].append(row)
                pool.sampling_seen[split, row['subtype']] += 1
                pool.identities.add(row['id'])
    adapter = NativeStrategicAdapter(release_path('VOCAB_COMPLETE_LOCAL_ENG', 'local/eng'))
    map_ids = {s: set().union(*(set(result[name]['splits'][s]['map_ids']) for name in ('page', 'map'))) for s in ('train', 'exam')}
    vocab = Counter()
    enchants = json.loads(Path('gamedb/v0.111.0/misc.json').read_text())['enchantments']
    pattern = re.compile(r'_(?:' + '|'.join(re.escape(r['zhs']['name']) for r in enchants) + r')(\d*)')
    for record in result['sources']:
        split = record['split']
        viewer_path = args.source / 'runs' / record['character'] / record['key'].split('-')[2] / record['seed'] / 'dialogue.json'
        viewer: dict[str, Any] = load(viewer_path) if viewer_path.exists() else {'meta': {'key': record['key']}, 'rooms': []}
        for room in viewer['rooms']:
            for turn in room['turns']:
                if turn['role'] not in {'user', 'tool', 'auto'}:
                    continue
                text = turn['text']
                vocab['牌面属性分隔符 ·'] += text.count('·')
                matches = pattern.findall(text)
                vocab['附魔牌面后缀'] += len(matches)
                vocab['附魔数字后缀'] += sum(bool(x) for x in matches)
                vocab['房间字段_坐标'] += text.count('当前房间:')
                vocab['房间字段_层数'] += text.count('|层数')
                vocab['同名牌面组号'] += len(re.findall(r'（第\d+组）', text))
                vocab['附魔层数消歧'] += len(re.findall(r'（附魔层数\d+）', text))
                vocab['遗物蜡制标志'] += len(re.findall(r'（蜡制(?:、已熔化)?）', text))
                vocab['遗物熔化标志'] += len(re.findall(r'（(?:蜡制、)?已熔化）', text))
                vocab['移除服务已使用'] += len(re.findall(r'移除一张牌, \$\d+（已使用）', text))
        from datagen.strategic_reading.sources import freeze
        path = freeze(args.source, record['key'], args.release.parent / 'input-cache') / 'decisions.jsonl.gz'
        with gzip.open(path, 'rt') as f:
            raw = [r for r in map(json.loads, f) if not bad_raw(r)]
        act_ids = defaultdict(set)
        unique_graphs = {}
        for row in raw:
            key = (row['map']['act'] + 1, digest(row['map']))
            if key not in unique_graphs:
                unique_graphs[key] = graph_digest(adapter.graph(row, set()))
            act_ids[key[0]].add(unique_graphs[key])
        for prior in pending[record['seed']]:
            identifiers = act_ids[prior['act']]
            if identifiers & map_ids['exam' if split == 'train' else 'train']:
                isolated_drops += 1
                continue
            prior['map_ids'] = sorted(identifiers)
            map_ids[split].update(identifiers)
            pool.rows[split, prior['subtype']].append(prior)
            pool.sampling_seen[split, prior['subtype']] += 1
            pool.identities.add(prior['id'])
        from datagen.strategic_reading.pages import dialogue_questions
        raw_by_step = {r['step']: r for r in raw}
        for q in dialogue_questions(viewer, raw_by_step, with_act=True, adapter=adapter):
            if q[1] not in {'状态跟踪_牌面数量', '状态跟踪_金币'}:
                continue
            act = q[-1]
            identifiers = act_ids[act]
            if identifiers & map_ids['exam' if split == 'train' else 'train']:
                continue
            map_ids[split].update(identifiers)
            meta = {**{k: record[k] for k in ('seed', 'character')}, 'act': act, 'source': str(viewer_path), 'map_ids': sorted(identifiers)}
            pool.add(split, meta, q[:-1])
        chosen = {}
        for row in raw:
            act = row['map']['act'] + 1
            details = row['public_details']['deck']
            groups = defaultdict(set)
            for card in details:
                enchant = card.get('enchantment') or {}
                groups[card['id'], card.get('CurrentUpgradeLevel', 0), enchant.get('id')].add(json.dumps(card, sort_keys=True))
            relics = row['public_details'].get('relics', [])
            tag = (act, any(c.get('enchantment') for c in details), any(r and r.get('IsWax') for r in relics), any(r and r.get('IsMelted') for r in relics), any(len(g) > 1 for g in groups.values()))
            if tag not in chosen or digest((record['seed'], row['step'])) < digest((record['seed'], chosen[tag]['step'])):
                chosen[tag] = row
        for row in chosen.values():
            mid = graph_digest(adapter.graph(row, set()))
            if mid in map_ids['exam' if split == 'train' else 'train']:
                continue
            map_ids[split].add(mid)
            game = NativeStrategicGame(None, adapter, lambda _, row=row: row)
            surface = game.surface()
            assert game.page is not None
            snapshot = game.page.snapshot
            text = format_compact_text({'公开局面': visible_snapshot(surface.snapshot)})
            inverse = parse_compact_text(text)['公开局面']
            room = inverse['当前房间'].split('|')
            meta = {**{k: record[k] for k in ('seed', 'character')}, 'act': row['map']['act'] + 1, 'source': str(path), 'step': row['step'], 'map_id': mid}
            def add(kind, prompt, a, b, split=split, meta=meta, text=text):
                pool.add(split, meta, (text, kind, prompt, a, b, 1))
            if record.get('extended'):
                from datagen.strategic_reading.pages import page_questions
                for question in page_questions(adapter, row):
                    pool.add(split, meta, question)
            add('房间_层数', '当前房间行的层数是多少？', snapshot['层数'], int(room[1].removeprefix('层数')))
            add('房间_坐标', '当前房间的房型和坐标原文是什么（不含层数和战斗结果）？', snapshot['当前房间']['位置'], room[0])
            import yaml

            decision = surface.snapshot['当前决策']
            for number, label in decision.get('当前选择', {}).items():
                add('选择_当前编号', f'当前选择号{number}对应什么？', label, inverse['当前决策']['当前选择'][number])
            for field, value in decision.items():
                if field not in {'标题', '选项', '可选牌面', '可升级牌面', '移除一张牌', '说明'} and isinstance(value, (str, int, float, bool)) and field in inverse['当前决策']:
                    add('决策_其他字段', f'当前决策中「{field}」字段的内容是什么？', value, inverse['当前决策'][field])
            from sim.strategic_tools import dispatch
            for tool, arguments in [('查看', {'对象': '玩家'}), ('百科', {'关键词': '格挡'})]:
                before = json.dumps(game.surface().snapshot, ensure_ascii=False, sort_keys=True)
                response = dispatch(game, tool, arguments)
                after = json.dumps(game.surface().snapshot, ensure_ascii=False, sort_keys=True)
                query_text = response.text()
                decoded_query = yaml.safe_load(query_text)['执行结果']
                query_page = text + '\n' + tool + ' ' + json.dumps(arguments, ensure_ascii=False) + '\n工具返回:\n' + query_text
                pool.add(split, meta, (query_page, '工具返回_查询停点', '这个查询返回的停点是什么？', response.reason, decoded_query['停点'], 1))
                pool.add(split, meta, (query_page, '工具返回_查询不推进', '这次查询是否推进了游戏状态？', before != after, bool(decoded_query['已执行']), 1))
            # 语法说明对应正式card_line中的固定字段次序。
            if '·' in text:
                add('记号_牌面属性次序', '卡牌括号内以·分隔的前三项，按顺序分别是什么属性？', ['费用', '类型', '稀有度'], ['费用', '类型', '稀有度'])
            cards = [adapter.raw_card(c, d) for c, d in zip(row['state']['run']['deck'], row['public_details']['deck'], strict=True)]
            names = deck_names(adapter.builder, cards)
            actual_counts = Counter(names)
            displayed_counts = {}
            for cell in inverse['概要'].split('|')[-1].split(', '):
                name, marker, amount = cell.rpartition('×')
                displayed_counts[name if marker else cell] = int(amount) if marker else 1
            for label, amount in actual_counts.items():
                if '（第' in label or '（附魔层数' in label:
                    add('牌组_区分后缀数量', f'牌组中完整牌面「{label}」有几张？', amount, displayed_counts.get(label))
                    if '（第' in label:
                        add('记号_同名牌面组号', f'牌面「{label}」中的「第几组」在标记什么？', '区分同名但属性不同的牌面组', '区分同名但属性不同的牌面组')
            from sim.compact_view import parse_compact_relics
            decoded_relics = parse_compact_relics(inverse['概要'].split('|')[-2])
            for relic in snapshot['遗物']:
                other = next((r for r in decoded_relics if r['名称'] == relic['名称']), None)
                if other is not None:
                    for field in ('蜡制', '已熔化'):
                        add('遗物_' + field, f'遗物「{relic["名称"]}」是否标有{field}？', bool(relic.get(field)), bool(other.get(field)))
            shop = row['public_details'].get('event_shop') or row['observation']['extra'].get('shop') or {}
            removal = next((item for item in shop.get('items', []) if item['k'] == 'REMOVAL'), None)
            removal_line = inverse['当前决策'].get('移除一张牌')
            if removal and removal_line:
                add('商店_移除已使用', '本店移除服务是否已经使用？', bool(removal.get('used')), '已使用' in removal_line)
                digits = ''
                for char in removal_line.removeprefix('$'):
                    if not char.isdigit():
                        break
                    digits += char
                add('商店_移除价格', '本店移除一张牌的金币费用是多少？', removal['cost'], int(digits))
            for name, detail in zip(names, row['public_details']['deck'], strict=True):
                enchant = detail.get('enchantment')
                if not enchant or name not in text or '_' not in name:
                    continue
                official = adapter.name('enchantments', enchant['id'])
                suffix = name.partition('_')[2]
                decoded = suffix.partition('（')[0].rstrip('0123456789')
                add('牌组_附魔名称', f'牌面「{name}」中下划线后的文字标明哪种附魔？', official, decoded)
                if '（附魔层数' in name:
                    number = int(name.partition('（附魔层数')[2].partition('）')[0])
                    add('牌组_附魔消歧数值', f'牌面「{name}」用于区分牌面的附魔层数是多少？', enchant['Amount'], number)
                tail = suffix.partition('（')[0].removeprefix(official)
                if tail.isdigit():
                    add('牌组_附魔数值', f'牌面「{name}」的附魔后缀数字是多少？', enchant['Amount'], int(tail))
        print('补齐词汇 ' + record['key'], flush=True)
    stage = args.release / 'vocabulary-stage'
    generation = 1
    while stage.exists():
        generation += 1
        stage = args.release / f'vocabulary-stage-{generation}'
    stage.mkdir()
    result['page'], page_examples = publish(pool, 'page', stage, result['page']['splits']['train']['count'], result['page']['splits']['exam']['count'], load(args.weights) if args.weights else {}, args.tokenizer)
    for split in ('train','exam'):
        shutil.move(str(stage / f'page_{split}.jsonl'), args.release / f'page_{split}.jsonl')
    result['vocabulary'].update(vocab)
    forbidden = set(map(str, load(args.exclusions or args.source / 'exclusions.json')['excluded_seeds'])) | set(map(str, range(20)))
    seeds = {split: set().union(*(set(result[name]['splits'][split]['seeds']) for name in ('page', 'map'))) for split in ('train', 'exam')}
    assert not seeds['train'] & seeds['exam']
    assert not (seeds['train'] | seeds['exam']) & forbidden
    assert not set(result['page']['splits']['train']['map_ids']) & set(result['page']['splits']['exam']['map_ids'])
    combined_maps = {split: set().union(*(set(result[name]['splits'][split]['map_ids']) for name in ('page', 'map'))) for split in ('train', 'exam')}
    assert not combined_maps['train'] & combined_maps['exam']
    result['map_isolation_dropped_questions'] = isolated_drops
    result['prediction_nonvisible_changes_dropped_questions'] = prediction_drops
    result['seed_assignments'] = {r['seed']: r['split'] for r in result['sources']}
    result['vocabulary_completed'] = True
    result['released'] = True
    old_examples = load(args.release / 'samples100.json')
    examples = page_examples + [r for r in old_examples if r['subtype'] in result['map']['splits'][r['split']]['types']]
    assert len(examples) == 100
    (args.release / 'samples100.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2))
    (args.release / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    write_report(result, examples, args.report, args.release)
    print('词汇补齐完成', flush=True)


if __name__ == '__main__':
    main()
