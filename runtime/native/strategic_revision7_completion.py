"""revision7第一、二部分验收；生产保持暂停，逐项读取完成证据。"""

from release_config import path as release_path
import json
import re
import tarfile
from pathlib import Path

from strategic_json_host import W

OUT = W / 'out/strategic-pages/revision7'


def load(path):
    return json.loads(path.read_text())


def archived_games(path):
    viewers = 0
    results = 0
    counts = {'equal': 0, 'different': 0, 'errors': 0}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name.endswith('/viewer.json') or member.name.endswith('/result.json'):
                stream = archive.extractfile(member)
                assert stream is not None
                data = json.load(stream)
                if member.name.endswith('/viewer.json'):
                    assert data['meta']['complete']
                    viewers += 1
                else:
                    assert data.get('status') != 'error'
                    results += 1
                    for key in counts:
                        counts[key] += data[key]
    return {'viewers': viewers, 'results': results, **counts}


def main():
    checks = {}
    summary = load(OUT / 'review-summary.json')
    checks['roles_150_plus_40'] = [summary['roles'][role]['games'] for role in ('Defect', 'Regent', 'Silent', 'Ironclad', 'Necrobinder')] == [50, 50, 50, 20, 20]
    source = load(OUT / 'source-final.json')
    checks['all_source_names'] = all(not group['errors'] for group in source['sources'].values()) and sum(group['counts']['card_instances'] for group in source['sources'].values()) == 618058
    native = load(OUT / 'native-attributes.json')
    checks['native_visible_attributes'] = native['counts']['card_instances'] == 618058 and not native['errors']
    runs = load(OUT / 'runs-final.json')
    checks['actual_references_and_markers'] = all(not group['errors'] and group['references']['references'] == group['references']['resolved'] for group in runs['runs'].values())
    public = load(OUT / 'public-final.json')
    checks['public_boundary_and_inverse'] = not public['errors'] and public['counts']['reversible_user_pages'] == 10307
    reference = load(OUT / 'reference40.json')
    checks['native40_paired_outcomes'] = len(reference) == 40 and all(row['complete'] and row['win'] == row['reference_win'] and row['floor'] == row['reference_floor'] and row['action_counts'][0] == row['action_counts'][1] for row in reference)
    actions = load(OUT / 'action-parity40.json')
    checks['native40_public_action_parity'] = len(actions) == 40 and sum(row['steps'] for row in actions) == 25591 and all(not row['public_differences'] for row in actions)
    behaviour = load(OUT / 'behaviour-comparison.json')
    checks['existing150_behaviour'] = behaviour['checked'] == 14160 and not behaviour['changed'] and not behaviour['missing_sources'] and not behaviour['in_progress_sources']
    delivery = load(OUT / 'delivery-audit.json')
    checks['five_public_files'] = len(list((OUT / 'viewer').iterdir())) == 5 and {path.name for path in (OUT / 'viewer').iterdir()} == set(delivery['public_files'])
    samples = load(OUT / 'viewer/samples.json')
    checks['latest_samples'] = len(samples['categories']) == 18 and all(len(rows) == 3 for rows in samples['categories'].values()) and len(samples['events']) == 10
    checks['public_references'] = delivery['public_references']['resolved'] == delivery['public_references']['references'] == 864 and not delivery['public_reference_errors']
    illegal = load(OUT / 'invalid-examples.json')
    checks['illegal_returns'] = len(illegal) == 12 and all(row['return']['停点'] == '下一项不合法' and ('请' in row['text'] or '先' in row['text']) for row in illegal)
    fixture = load(OUT / 'battle-remove-fixture.json')
    checks['battle_remove_fixture_labeled'] = fixture['fixture'] and fixture['catalog']['round_trip'] and fixture['selection']['round_trip']
    tokens = load(OUT / 'token-final.json')
    checks['all_room_tokens'] = tokens['revision7_150']['rooms'] == 7134 and tokens['revision7_review40']['rooms'] == 1621
    checks['long_tail_disclosed'] = '7653' in (OUT / 'STRATEGIC_PAGES.md').read_text()
    quality = load(OUT / 'validation/quality/quality.json')
    unit = (OUT / 'validation/quality/unit.log').read_text()
    checks['quality'] = quality['exit_code'] == 0 and re.search(r'\d+ passed, 1 skipped', unit) is not None
    artifacts = {name: archived_games(OUT / 'validation' / name) for name in ('execution150.tar.gz', 'execution40.tar.gz')}
    checks['archive_readback'] = artifacts['execution150.tar.gz'] == {'viewers': 150, 'results': 150, 'equal': 13730, 'different': 418, 'errors': 12} and artifacts['execution40.tar.gz'] == {'viewers': 40, 'results': 40, 'equal': 3105, 'different': 73, 'errors': 5}
    checks['inputs_and_seeds'] = len(load(OUT / 'validation/inputs.json')['sha256']) == 10 and len(load(OUT / 'validation/review40-seeds.json')['selected']) == 40
    checks['production_paused'] = summary['production_started'] is False and not release_path('STRATEGIC_REVISION7_COMPLETION_LOCAL_STRATEGIC_TEACHER_V1', 'local/strategic_teacher_v1').exists()
    result = {'complete': all(checks.values()), 'scope': '页面与三检查、两新增角色各20局复核；8250局生产暂停', 'checks': checks, 'remaining': [key for key, value in checks.items() if not value], 'archive_readback': artifacts}
    (OUT / 'completion-audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))
    assert result['complete'], result['remaining']


if __name__ == '__main__':
    main()
