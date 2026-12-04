"""遭遇分层、分母和报告拼接回归。"""
from rl.combat.encounter_report import END, MARK, merge
from rl.combat.encounters import ABSTRACT, UNLISTED, choose, database, select


def candidate(n, asc=0, kind='原采集', role='Silent'):
    return {'key': f'{n}/{asc}', 'encounter': 'TUNNELERWEAK', 'character': role,
            'ascension': asc, 'run_seed': n, 'kind': kind}


def test_encounter_taxonomy():
    db = database()
    assert len(db) == 90
    assert db[ABSTRACT]['category'] == '事件抽象基类'
    assert db[UNLISTED]['category'] == '普通强（未入池）'
    assert db['PUNCHCONSTRUCTNORMAL']['category'] == '普通强'
    assert db['PUNCHOFFEVENTENCOUNTER']['category'] == '事件战斗'
    assert all(db[f'BATTLEWORNDUMMYEVENTV{i}ENCOUNTER']['category'] == '事件战斗' for i in (1, 2, 3))


def test_quota_and_holdout():
    xs = [candidate(950 + j, j % 3 * 5) for j in range(16)]
    xs += [candidate(7), candidate(913), candidate(1500, 10, '新随机'), candidate(950, 5)]
    selected = select(xs, {('Silent', 954)}, {7, 913})['TUNNELERWEAK', 'Silent']
    assert len(selected) == 8 and len({r['run_seed'] for r in selected}) == 8
    assert {r['ascension'] for r in selected} == {0, 5, 10}
    assert all(r['kind'] == '原采集' and r['run_seed'] not in {7, 913, 954} for r in selected)
    assert len(choose([candidate(956, 5), candidate(956, 10)])) == 1


def test_report_merge_is_idempotent():
    doc = '# 标题\n\n## 运行与续跑\n\n日志\n'
    section = f'{MARK}\n\n数字\n\n{END}\n'
    result = merge(doc, section)
    assert result.count(MARK) == 1 and result.index(MARK) < result.index('## 运行与续跑')
    assert merge(result, section) == result
    assert '新数字' in merge(result, section.replace('数字', '新数字'))
