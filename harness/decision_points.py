"""复原有续打估值的检查点，只向模型呈现回合页与编号。"""

from release_config import path as release_path
import argparse
import gzip
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from harness.combat import Combat, bridge, engine
from scripts import combat_candidate_followup as followup
from scripts import combat_candidate_resolution as original
from scripts.combat_turn_preview import Step, bind, dumps, tool_arguments

DATA = release_path('DECISION_POINTS_DATA_COMBAT_PRIOR', 'data/combat_prior')
SYSTEM = '你在《杀戮尖塔2》的一个战斗决策点。根据当前页面，从末尾的候选里选一项。只回复该候选的阿拉伯数字编号，不输出工具调用、说明或标点。'


def band(scores):
    top = max((s for s in scores if s is not None), default=None)
    return [i for i, s in enumerate(scores) if s is not None and top-s <= .02+1e-12]


def display(game, action):
    key, _ = bridge(action)
    b = game.board
    if key not in game.actions:
        raise ValueError('候选不是当前合法动作')
    step = Step(b, b, key, [], set(), game.segment, game.label(), game.label())
    name, args, items = tool_arguments([step])
    # 公共菜单归并同牌面选项时，比较归并后的引用，而不重写模拟器动作。
    rebound = bind(b, name, items[0], b.page.hand_ids, set())
    if rebound != key and (key[0]!='choose' or tuple(map(b.option_number, rebound[1])) != tuple(map(b.option_number, key[1]))):
        raise ValueError('公开写法不能回绑候选')
    return name+'('+dumps(args)+')'


def build(group, ident, role, kind, row, prefix, rm, targets, truth, weights, near, *, significant, potion=False):
    rm.set_record_combat_log(True)
    rm.set_record_combat_triggers(True)
    game = Combat(rm, row)
    for a in prefix:
        game.advance(bridge(a)[0])
    view = game.board.page.text(game.label(), opening=True)
    actions = [display(game,a) for a in targets]
    # 同牌面候选共用工具选项号，但离线答题仍逐条列出，不泄漏实例号。
    order = list(range(len(actions)))
    random.Random(ident).shuffle(order)
    return {'id': ident, 'source': group, 'role': role, 'kind': kind, 'potion': potion,
            'page': view, 'actions': actions, 'truth': truth, 'weights': weights, 'band': near,
            'significant': significant, 'order': order, 'aliased': len(actions)!=len(set(actions)), 'hp': game.board.raw['player']['hp']}


def followup_start(point):
    ref = tuple(point['source'])
    if Path(ref[0]).parent.name == 'entries' and Path(ref[0]).stem.startswith('G_'):
        ref = tuple(original.entry(ref)['origin'])
    if point['probe']=='TOOLBOX':
        return followup.toolbox_entry(ref)
    row = followup.constructed_row(ref,point['probe'])
    return row,original.make_entry(row)


def candidate(group, item):
    p = item['point']
    if group == 'candidate':
        original.restore(p)
        row = original.entry(tuple(p['source']))
        rm = original.make_entry(row)
        kind = '选择画面' if p['kind']=='choice' else '普通出牌'
    else:
        followup.restore(p)
        row, rm = followup_start(p)
        kind = {'generated':'生成牌选牌','entropy':'熵','cast':'手持生成牌'}[p['group']]
    src = item['true']
    n = len(p['candidates'])
    chosen = p['trace_root']['chosen']
    truth = [{'loss':a['loss'], 'deaths':a['deaths'], 'n':a['n']} for a in src['stats']]
    if len(truth)!=n or any(x['n']!=32 for x in truth):
        raise ValueError('候选续打不齐')
    scores = [a['q'] for a in p['trace_root']['actions']]
    return build(group,p['id'],p['character'],kind,row,p['prefix'],rm,[c['run'] for c in p['candidates']],
                 truth,[int(i==chosen) for i in range(n)],band(scores),significant=src['significant'])


def fight(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def fork(item, root, refs):
    key = item['entry']
    world = item['world_idx']
    k = item['step']-1
    runs = [fight(root/'base'/f'{key}-{world}-{i}.json.gz') for i in range(6)]
    anchor = runs[item['search_idx'][0]]
    prefix = [s['action'] for s in anchor['trace'][:k]]
    actions = [r['action'] for r in item['roots']]
    by_action = [[r for r in runs if len(r['trace'])>k and [s['action'] for s in r['trace'][:k]]==prefix
                  and r['trace'][k]['action']==a] for a in actions]
    if not all(by_action) or len({r['world_seed'] for r in runs})!=1:
        raise ValueError('分叉续打不在同一前缀、世界或动作下')
    row = original.entry(tuple(refs[key]))
    cs = engine.state_from_dict(row['state']).sample_world(anchor['world_seed'])
    if cs.ordered_hash()!=anchor['initial']['ordered']:
        raise ValueError('世界复原哈希不同')
    rm = original.manager(row,cs)
    rm.debug_set_loadout(None,[r['id'] for r in row['spec']['relics']])
    # 此批按终局前净损血，阵亡依旧按入点全部生命计；不使用后续战后遗物回复。
    hp = anchor['initial']['hp'] if not k else anchor['trace'][k-1]['hp']
    truth = [{'loss': sum(hp if r['dead'] else hp-r['hp_combat_end'] for r in g)/len(g),
              'deaths':sum(r['dead'] for r in g),'n':len(g)} for g in by_action]
    roots = [r for r in runs if len(r['trace'])>k and [s['action'] for s in r['trace'][:k]]==prefix]
    reference = min(roots,key=lambda r:r['search_idx'])
    root_actions = {original.action_key(r['action']):r['q']
                    for r in reference['trace'][k]['root']['actions'] if r['visits']}
    scores = [root_actions.get(bridge(a)[0]) for a in actions]
    # 在两个已估值候选里应用同一个原根顶分阈值。
    qmax = max(root_actions.values(),default=float('-inf'))
    near = [i for i,q in enumerate(scores) if q is not None and qmax-q <= .02+1e-12]
    kind = '选择画面' if item['choice'] else '普通出牌'
    return build('variance',f'{key}@{world}',row['character'],kind,row,prefix,rm,actions,truth,
                 [len(g) for g in by_action],near,significant=False,potion=item['potion'])


def prepare(task):
    group,item,*args = task
    try:
        return fork(item,*args) if group=='variance' else candidate(group,item)
    except (ValueError, RuntimeError, KeyError, IndexError, StopIteration) as exc:
        ident = item['entry']+f'@{item["world_idx"]}' if group=='variance' else item['point']['id']
        return {'id':ident,'source':group,'error':str(exc)}


def messages(point, near=False):
    order = [i for i in point['order'] if not near or i in point['band']]
    options = '\n'.join(f'{n}. {point["actions"][i]}' for n,i in enumerate(order,1))
    prompt = point['page']+'\n\n候选（只选一项）：\n'+options
    return [{'role':'system','content':SYSTEM},{'role':'user','content':prompt}], order


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=10)
    args=p.parse_args()
    source=DATA/'candidate_resolution'
    var=DATA/'variance_decomp'
    groups=[('candidate',x) for x in original.load(source/'summary.json')]
    groups += [('followup',x) for x in original.load(source/'followup/supp_summary.json')]
    refs=original.load(var/'manifest.json')['entry_ref']
    groups += [('variance',x,var,refs) for x in original.load(var/'summary.json')['divergence']['rows'][:20]]
    with ProcessPoolExecutor(args.workers) as pool, args.output.open('w',encoding='utf-8') as out:
        for row in pool.map(prepare,groups):
            print(dumps(row),file=out,flush=True)


if __name__=='__main__':
    main()
