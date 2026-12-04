"""用已采到的动作轨迹重渲染，统计公开牌面和实际出牌。"""
from collections import Counter, defaultdict

from datagen.combat_tools.examples import clone
from harness.tools import dispatch
from scripts.combat_turn_preview import CHOICE, REVEAL, tool_arguments
from sim.combat_preview_faces import PRIMARY_TARGET_PREVIEW, direct_events


def trace(game, call):
    trial = clone(game)
    steps = []
    advance = trial.advance

    def observed(key):
        step = advance(key)
        steps.append(step)
        return step

    trial.advance = observed
    result = dispatch(trial, *call)
    return trial, result, steps


def rematerialize(game, row):
    """只追加公开目标引用；执行动作和停点必须与采集相同。"""
    trial, result, steps = trace(game, row['call'])
    if not steps:
        raise ValueError('老师调用没有执行动作')
    name, args, _ = tool_arguments(steps)
    call = [name, args]
    if call[0] != row['call'][0]:
        raise ValueError('重渲染改变了工具种类')
    if call != row['call']:
        trial, result, steps = trace(game, call)
    if result[1] != row['stop'] or result[2] != [(key[0], tuple(key[1])) if key[0] == 'choose'
                                               else tuple(key) for key in row['applied']]:
        raise ValueError('重渲染改变了执行动作或停点')
    return call, *result, steps, trial


def overshoot(game, call, stop, applied, trial):
    """停点后仍留在手中的旧牌可列为未执行；实际后续调用完全不动。"""
    if call[0] != '出牌' or stop not in {REVEAL, CHOICE} or trial.terminal or trial.segment != game.segment:
        return None
    args = call[1]
    spent = {x[0] if isinstance(x, list) else x for x in args['序列']}
    later = set(trial.board.page.hand_ids)
    for n, uid in enumerate(game.board.page.hand_ids, 1):
        if n in spent or uid not in later:
            continue
        b = game.board
        from scripts.combat_turn_preview import target_keys, target_ref

        keys = target_keys(b, 'play', n - 1)
        if not keys:
            continue
        key = min(keys)
        target = target_ref(b, key)
        item = n if target is None else [n, target]
        extended = ['出牌', args | {'序列': [*args['序列'], item]}]
        payload, boundary, actual = dispatch(clone(game), *extended)
        if boundary == stop and actual == applied and '\n未执行: ' in payload:
            yield uid, n, extended, payload


def known_mismatch(step, ident, current, label, preview, actual):
    if label != '伤害':
        return None
    p = step.before.raw['player']
    amount = actual[0]
    if (ident == 'THRASH' and current.get('random_preview') and amount == preview + 1
            and step.before.raw['deck']['hand'][step.key[1]].get('combat_vars', {}).get('thrash_fold_rem_num')):
        return '痛殴累计小数，预览提前舍去'
    osty = (p.get('osty') or {}).get('alive')
    strength = sum(x['amount'] for x in p['powers'] if x['name'] == 'STRENGTH')
    if (ident == 'HIGH_FIVE' and current.get('random_preview') and osty and strength
            and amount - preview == -strength and any((e.get('dealer') or {}).get('id') == 'Osty' for e in step.events)):
        return '击掌随机回退误套玩家力量'
    if (ident == 'PHOTON_CUT' and current.get('random_preview') and amount == 2 * preview
            and any(r['id'] == 'PEN_NIB' and not r.get('is_melted') and r.get('counter', 0) % 10 == 9 for r in p['relics'])):
        return '光子切割随机回退漏笔尖翻倍'
    return None


def play_audit(call, steps, *, witness=None):
    """只比较可定位于牌与目标的数值；不把敌人血量上限当成伤害。"""
    count = Counter()
    if call[0] != '出牌':
        if call[0] == '结束回合':
            board = steps[0].before
            count['单独结束_有可打牌' if any(k[0] == 'play' for k in board.legal) else '单独结束_无可打牌'] += 1
        return count
    seq = call[1]['序列']
    base = steps[0].before
    if call[1].get('结束回合'):
        count['出牌附带结束'] += 1
    from scripts.combat_turn_preview import target_keys, target_ref

    for pos, (item, step) in enumerate(zip(seq, steps, strict=False)):
        b, key = step.before, step.key
        explicit = isinstance(item, list)
        idx = item[0] if explicit else item
        expected = b.view['hand'][key[1]]
        initial = base.view['hand'][idx - 1]
        target = target_ref(b, key)
        foes = sum(not e['out_of_combat'] for e in b.view['enemies'])
        count['显式目标' if explicit else '裸牌号'] += 1
        count['省略单体目标'] += int(target is not None and not explicit)
        count['目标违规'] += int((explicit and target is None) or (not explicit and target is not None and
                                 (foes > 1 or len(target_keys(b, 'play', key[1])) > 1)))
        ident = b.raw['deck']['hand'][key[1]]['id']
        events = list(direct_events(step.events, ident))
        actual = defaultdict(list)
        for e in events:
            if e['kind'] == 'block' and e['receiver']['kind'] == 'player':
                actual['格挡'].append(e['amount'])
            if e['kind'] == 'damage' and e['receiver']['kind'] == 'monster':
                uid = e['receiver']['uid']
                at = next((i for i, enemy in enumerate(b.raw['encounter']) if enemy['uid'] == uid), None)
                if at is not None and (ident not in PRIMARY_TARGET_PREVIEW or at == key[2]):
                    actual['伤害', at].append(e['blocked'] + e['unblocked'])

        def values(card):
            return {'格挡': card.get('block')} | {('伤害', d['target']): d['damage'] for d in card.get('per_target_damage', ())}

        initial_values, expected_values = values(initial), values(expected)
        count['出牌项'] += 1
        count['无法直接配对的出牌项'] += int(not any(v is not None and field in actual for field, v in initial_values.items()))
        for field, value in initial_values.items():
            if value is None or not actual[field]:
                continue
            count['可比牌面数值'] += 1
            if value == actual[field][0]:
                continue
            label = field if isinstance(field, str) else field[0]
            if pos and expected_values.get(field) is None:
                reason = '序列中途当前不可直接配对'
            elif pos and expected_values.get(field) == actual[field][0]:
                if base.orientation != b.orientation:
                    reason = '序列中途朝向变化'
                elif base.raw['player']['powers'] != b.raw['player']['powers'] or (
                    not isinstance(field, str) and base.raw['encounter'][field[1]]['powers'] != b.raw['encounter'][field[1]]['powers']
                ):
                    reason = '序列中途状态变化'
                else:
                    reason = '序列中途其他结算变化'
            elif len(actual[field]) > 1 and value in actual[field]:
                reason = '多次结算，非首击数值'
            else:
                now = expected_values.get(field)
                reason = known_mismatch(step, ident, expected, label, now, actual[field]) if now is not None else None
                if not reason:
                    reason = '待核对：当前页与结果仍不同'
            count[f'{label}·{reason}'] += 1
            if witness is not None:
                witness(step, field, value, expected_values.get(field), actual[field], reason)
    return count
