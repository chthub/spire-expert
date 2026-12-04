"""只读绑定：老师药水使用、同场反事实和整局配对。"""
from __future__ import annotations

from release_config import path as release_path

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
from statistics import mean, quantiles, stdev
from typing import Any

OUT = release_path('TEACHER_POTION_AUDIT_DATA_COMBAT_PRIOR_POTION_AUDIT', 'data/combat_prior/potion_audit')
BASE = Path('log/baseline_v7_full_20261116')
ROLES = ('Ironclad', 'Silent', 'Defect', 'Regent', 'Necrobinder')
ARMS = ('base', 'no-normal', 'boss-only', 'oc15', 'oc25', 'oc40', 'none', 'w12', 'w20', 'w30', 'oc-tier', 'net-hold8')
DB = {x['id']: x for x in json.loads(Path('gamedb/v0.111.0/potions.json').read_text())}
DRINK = ('drink_potion', 'potion')
POTION_ALIASES = {re.sub('[^A-Z0-9]','', k): k for k in DB}


def ident(s):
    raw = s.removeprefix('POTION.')
    return POTION_ALIASES.get(re.sub('[^A-Z0-9]','',raw.upper()),
                              re.sub(r'(?<=[a-z0-9])(?=[A-Z])','_',raw).upper())


def loss(events):
    return sum(max(0, e['hp_before']-max(0,e['hp_after'])) for e in events
               if e['kind']=='damage' and e['receiver']['kind']=='player')


def config(arm, role=None):
    env = {k: v for k,v in os.environ.items() if not k.startswith(('STS2_RUNAI_', 'STS2_ROLLOUT_', 'STS2_MCTS_'))}
    env.update(STS2_RUNAI_HONEST='belief', STS2_RUNAI_MCTS_OVERRIDES='c_puct=1.0,leaf_playouts=4',
               RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if arm=='none':
        env['STS2_RUNAI_POTION_ABLATION']='no-drinks'
    if arm.startswith('oc'):
        env.update(STS2_RUNAI_POTION_OC=str((OUT/f'{arm}.json').resolve()), STS2_RUNAI_POTION_WEIGHT='0',
                   STS2_RUNAI_POTION_SWAP='0')
    if arm.startswith('w'):
        env['STS2_RUNAI_POTION_WEIGHT']=arm[1:]
    if arm=='net-hold8':
        env['STS2_ROLLOUT_NET']=str((OUT/f'hold-{role}.json').resolve())
    return env


def tables():
    OUT.mkdir(parents=True, exist_ok=True)
    for price in (15,25,40):
        d = {'version':1,'character':'all','units':'hp_equiv','source':'教师用药诊断','default_oc':price,
             'entries':[{'potion':'POTION.FIRE_POTION','act':a,'oc':price} for a in (1,2,3)]}
        (OUT/f'oc{price}.json').write_text(json.dumps(d)+'\n')
    tiers = {'Common':8,'Uncommon':12,'Rare':20,'Event':30,'Token':0}
    d.update(default_oc=8, entries=[{'potion':f'POTION.{k}','act':a,'oc':tiers[x['rarity']]}
                                  for k,x in DB.items() for a in (1,2,3)])
    (OUT/'oc-tier.json').write_text(json.dumps(d)+'\n')
    for role in ROLES:
        p = release_path('TEACHER_POTION_AUDIT_THIRD_PARTY_SPIRE_MENTOR_STS2_RS_DATA_ROLLOUT_NETS', 'third_party/spire-mentor/sts2-rs/data/rollout_nets')/f'{role.lower()}.json'
        net = json.loads(p.read_text())
        # x[2] 只在用药动作置 1；连没有专用嵌入行的新药也覆盖到。树照常纳入用药。
        net['lin'][2] -= 1e6
        (OUT/f'hold-{role}.json').write_text(json.dumps(net,separators=(',',':'))+'\n')


def run_key(a) -> tuple[Any, ...]:
    k = a['action']
    if k in ('play','play_card'):
        return ('play', a.get('card_index',a.get('hand_idx')), a.get('target_index'))
    if k in DRINK:
        return ('drink',a.get('slot',a.get('potion_slot')),a.get('target_index'))
    return (k,)


def current_events(rm):
    return rm.combat_log()


def step(combat, rm, ban, slot=None):
    # 在副本执行一次原搜索；禁止动作改成根上最高 Q 的合法替代。
    def blocked(a):
        return a['action'] in DRINK and (slot is None or run_key(a)[1]==slot)

    if not ban or not any(blocked(a) for a in rm.available_actions()):
        return rm, combat.step(rm)
    shadow = rm.clone()
    rec = combat.step(shadow)
    if rec is None or not blocked(rec['action']):
        return shadow, rec
    qs = {run_key(r['action']):r['q'] for r in rec['combat_search']['actions']
          if r['visits'] and not blocked(r['action'])}
    legal = [a for a in rm.available_actions() if run_key(a) in qs]
    if not legal:
        raise RuntimeError('禁止喝药时根上没有可执行替代')
    alt = max(legal, key=lambda a:qs[run_key(a)])
    rm.take_action(alt)
    return rm, rec | {'action':alt,'deferred':True}


def counterfactual(s, entry, budget):
    os.environ['STS2_RUNAI_POTION_ABLATION']='no-drinks'
    try:
        agent = s.MctsCombatAgent(sims=budget['sims'],boss_sims=budget['boss_sims'],seed=0)
    finally:
        os.environ.pop('STS2_RUNAI_POTION_ABLATION',None)
    for _ in range(600):
        if entry.phase()!='combat' or entry.is_over():
            d = {'loss':loss(current_events(entry)), 'dead':bool(entry.is_over() and not entry.player_won),
                 'hp':entry.current_hp, 'log_dropped':entry.combat_log_dropped()}
            return d
        rec = agent.step(entry)
        if rec is None or rec['action']['action'] in DRINK:
            raise RuntimeError('禁药反事实没有合法非药动作')
    raise RuntimeError('禁药战斗超过动作上限')


def one_bottle(s, at, action, budget, entry_hp, step_before_loss):
    original_slot = action['potion_slot']
    marked = ident(at.potions()[original_slot])
    outcomes = {}
    for ban in (False,True):
        rm = at.clone()
        agent = s.MctsCombatAgent(sims=budget['sims'],boss_sims=budget['boss_sims'],seed=0)
        slot = original_slot
        # 两边从同一时点、同一新搜索种子起跑。喝药臂强制实战动作；同样消耗一次搜索编号。
        for i in range(600):
            if rm.phase()!='combat' or rm.is_over():
                break
            if not ban and i==0:
                agent.step(rm.clone())
                rm.take_action(action)
            else:
                previous = rm.potions()
                if ban and (slot>=len(previous) or ident(previous[slot])!=marked):
                    raise RuntimeError('追踪槽位已变化')
                rm, rec = step(agent,rm,ban,slot)
                if rec is None:
                    raise RuntimeError('单瓶反事实没有合法动作')
                act = rec['action']
                if ban and act['action'] in DRINK:
                    used = act['potion_slot']
                    assert used != slot
                    if used<slot:
                        slot -= 1
        else:
            raise RuntimeError('单瓶反事实超过动作上限')
        dead = bool(rm.is_over() and not rm.player_won)
        if rm.combat_log_dropped():
            raise RuntimeError('单瓶反事实伤害日志溢出')
        damage = max(step_before_loss,loss(current_events(rm)))
        outcomes['hold' if ban else 'drink']={'loss':entry_hp if dead else damage,'dead':dead,'hp':rm.current_hp}
    return outcomes


def trace_root(rec, raw, potions, legal):
    search = rec.get('combat_search') or {}
    select = run_key(rec['action'])
    rows = []
    for r in search.get('actions',[]):
        a = r['action']
        k = run_key(a)
        item = raw['deck']['hand'][k[1]] if k[0]=='play' else None
        rows.append({'action':a,'card':item['id'] if item else None,'upgraded':bool(item and item.get('upgraded')),
                     'potion':potions[k[1]] if k[0]=='drink' and k[1]<len(potions) else None,
                     'q':r['q'] if r['visits'] else None,'visits':r['visits'],'win':r['p_win'],
                     'chosen':k==select})
    return {'candidates':rows,'legal':legal,'chosen':list(select),'enemies':[e.get('id') for e in raw.get('encounter',[]) if isinstance(e,dict)]}


def rollout_probe(s, state, role, seeds=16, cap=80):
    path = release_path('TEACHER_POTION_AUDIT_THIRD_PARTY_SPIRE_MENTOR_STS2_RS_DATA_ROLLOUT_NETS', 'third_party/spire-mentor/sts2-rs/data/rollout_nets')/f'{role.lower()}.json'
    text = path.read_text()
    cfg = json.loads(text)
    net = s.LearnedPlayout(text)
    mask = cfg.get('no_early_end_turn',False)
    temperature = cfg.get('temperature',1.0)
    out = []
    for seed in range(seeds):
        initial = state.belief_view(seed)
        for forced in (False, True):
            cs = initial.clone()
            if forced:
                info = net.explain(cs)
                playable = [(v,a) for v,a in zip(info['logits'],info['actions'],strict=True)
                            if a['action'] not in DRINK and a['action']!='end_turn']
                if not playable:
                    playable = [(0,a) for a in cs.legal_actions() if a['action']=='end_turn']
                if not playable:
                    continue
                cs.apply_step(max(playable,key=lambda v:v[0])[1])
            packed = net.play_many([cs],[seed+10000],temperature=temperature,no_early_end=mask,
                                   max_steps=cap,belief=False)
            sizes, chosen, allowed = (iter(packed[k]) for k in ('n_act','chosen','allowed'))
            start = len(s.state_to_dict(cs)['player']['potions'])
            drank = first = 0
            for i in range(cap):
                if cs.terminal_value()[0]:
                    break
                acts = cs.legal_actions()
                if not acts:
                    break
                hide_end = mask and any(a['action']=='play' for a in acts)
                ok = [not (hide_end and a['action']=='end_turn') for a in acts]
                if sum(ok)>1:
                    assert next(sizes)==len(acts) and [bool(next(allowed)) for _ in acts]==ok
                    action = acts[next(chosen)]
                else:
                    action = acts[ok.index(True)]
                if action['action'] in DRINK:
                    drank += 1
                    first = first or i+1
                cs.apply_step(action)
            assert next(sizes,None) is None and next(chosen,None) is None
            out.append({'seed':seed,'deferred_first':forced,'start':start,'drinks':drank,'first':first,
                        'terminal':bool(cs.terminal_value()[0]),'kept':len(s.state_to_dict(cs)['player']['potions'])})
    return out


def run_one(arm, role, seed, audit, asc=10, detail_limit=10000, surface_overflow=True):
    s = import_module('sts2_rs')
    from sim.env import SpireEnv, Teacher

    class AuditEnv(SpireEnv):
        def _record_entered_room(self, act, position):
            # 仅紧凑视图读取此侧车；PPO 不读取。固定为审计启动时的行为。
            pass

    prot = json.loads((BASE/f'{role}_A{asc}/attempt-01/protocol.json').read_text())['protocol']
    budget = prot['game']
    env: Any = AuditEnv().reset(seed,role,asc,prot['game_version'],neow_start=prot['neow_start'],
                                mode=prot['teacher_decision_mode'],player_choices=False,
                                interactive_potion_swap=surface_overflow)
    combat = s.MctsCombatAgent(seed=0,sims=budget['sims'],boss_sims=budget['boss_sims'])
    meta = Teacher(seed=prot['combat_teacher_seed'],sims=budget['sims'],boss_sims=budget['boss_sims'])
    if audit:
        env.rm.set_record_combat_log(True)
    fights = []
    cases = []
    drink_rows = []
    counter: Counter[str] = Counter()
    dropped_by_kind: Counter[str] = Counter()
    acquired_by_kind: Counter[str] = Counter()
    discarded_by_kind: Counter[str] = Counter()
    entry: Any = None
    current: dict[str, Any] | None = None
    begun = time.monotonic()
    steps = 0
    belt_start = list(env.rm.potions())
    while not env.is_over and steps<budget['max_steps']:
        live = env.in_combat
        room = (env.rm.current_room() or {}).get('room_type','monster')
        if live and current is None:
            current = {'floor':env.floor,'act':env.rm.act_index,'room':room,'encounter':env.combat_state().encounter_id,
                       'belt':list(map(ident, env.rm.potions())),'entry_hp':env.rm.current_hp,'uses':[],'number':len(fights)}
            if audit:
                entry = env.rm.clone()
        before_belt = list(map(ident,env.rm.potions()))
        before = Counter(before_belt)
        over = env.rm.potions_overflow_dropped
        record = at = None
        legal = []
        hp0 = env.rm.current_hp
        if live:
            cs = env.combat_state()
            raw = s.state_to_dict(cs) if audit and before else None
            hp0 = raw['player']['hp'] if raw else env.rm.current_hp
            legal = env.rm.available_actions() if raw else []
            at = env.rm.clone() if any(a['action'] in DRINK for a in legal) else None
            if raw and room=='monster' and any(DB.get(k,{}).get('rarity') in ('Rare','Event') for k in before):
                snap = cs.clone()
            else:
                snap = None
            forbid = (arm=='no-normal' and room not in ('elite','boss')) or (arm=='boss-only' and room!='boss')
            env.rm, record = step(combat,env.rm,forbid)
        else:
            snap = raw = None
            record = meta.step(env)
        if record is None:
            raise RuntimeError(f'没有动作于 {env.floor}/{env.phase}')
        act = record.get('action') or {}
        kind = act.get('action')
        steps += 1
        # 冻结老师原来直接跳过满栏奖励；只记录被跳过的名字，再无条件拒领。
        while env.rm.pending_potion_swap:
            offered = ident(env.rm.pending_potion_swap)
            decline = next(a for a in env.rm.available_actions() if a['action']=='potion_swap' and a.get('discard_slot') is None)
            env.rm.take_action(decline)
            dropped_by_kind[offered] += 1
        after = Counter(map(ident,env.rm.potions()))
        added, removed = after-before, before-after
        counter['overflow'] += env.rm.potions_overflow_dropped-over
        counter['acquired'] += added.total()
        acquired_by_kind.update(added)
        if kind in DRINK:
            counter['used'] += 1
            if (not live or (arm=='none') or (arm=='no-normal' and room not in ('elite','boss'))
                    or (arm=='boss-only' and room!='boss')):
                counter['forbidden'] += 1
            if current is not None:
                belt = before_belt
                slot = act['potion_slot']
                potion = belt[slot] if slot<len(belt) else next(iter(removed),'UNKNOWN')
                live_after = env.combat_state() if env.in_combat else None
                hp1 = s.state_to_dict(live_after)['player']['hp'] if audit and live_after else env.rm.current_hp
                usage = {'potion':potion,'turn':raw['turn'] if raw else None,'step':steps,'hp':hp0,
                         'max_hp':raw['player']['max_hp'] if raw else None,
                         'after_hp':hp1,'floor':current['floor'],'act':current['act'],'room':room,
                         'encounter':current['encounter'],'fight':current['number']}
                if at is not None:
                    try:
                        usage['bottle'] = one_bottle(s,at,act,budget,current['entry_hp'],loss(current_events(at)))
                    except (Exception,AssertionError) as exc:  # noqa: BLE001
                        usage['bottle_error'] = f'{type(exc).__name__}: {exc}'
                current['uses'].append(usage)
                drink_rows.append(usage)
                if snap is not None and DB.get(potion,{}).get('rarity') in ('Rare','Event'):
                    item = usage | trace_root(record,raw,belt,legal)
                    cases.append((item,snap))
        elif removed:
            counter['discarded'] += removed.total()
            discarded_by_kind.update(removed)
        if record.get('deferred'):
            counter['deferred'] += 1
        if current is not None and (not env.in_combat or env.is_over):
            current.update(hp=env.rm.current_hp,dead=bool(env.is_over and not env.won))
            if audit:
                current.update(loss=loss(current_events(env.rm)),log_dropped=env.rm.combat_log_dropped())
                if entry is not None and current['uses']:
                    try:
                        current['dry'] = counterfactual(s,entry,budget)
                    except Exception as exc:  # noqa: BLE001
                        current['dry_error']=str(exc)
            fights.append(current)
            current = entry = None
    details = []
    for info, state in cases[:detail_limit]:
        try:
            info['rollouts'] = rollout_probe(s,state,role)
        except Exception as exc:  # noqa: BLE001
            info['rollout_error']=f'{type(exc).__name__}: {exc}'
        details.append(info)
    terminal = list(map(ident,env.rm.potions()))
    counter['terminal'] = len(terminal)
    counter['balance'] = len(belt_start)+counter['acquired']-counter['discarded']-counter['used']-len(terminal)
    return {'arm':arm,'character':role,'seed':seed,'binding':s.src_hash(),'won':bool(env.won),'status':('victory' if env.won else 'death') if env.is_over else 'limit',
            'floor':env.floor,'steps':steps,'seconds':time.monotonic()-begun,'potions':dict(counter),'terminal':terminal,
            'fights':fights,'uses':drink_rows,'traces':details,'usage_version':3,'asc':asc,
            'discarded_by_kind':dict(discarded_by_kind),'acquired_by_kind':dict(acquired_by_kind),
            'overflow_by_kind':dict(dropped_by_kind),'untyped_overflow':counter['overflow']-dropped_by_kind.total()}


def execute(job, timeout):
    arm,role,seed,*_ = job
    try:
        p = subprocess.run([sys.executable,'-m','scripts.teacher_potion_audit','worker'],input=json.dumps(job),
                           capture_output=True,text=True,env=config(arm,role),timeout=timeout,check=False)
        if not p.returncode:
            return json.loads(p.stdout)
        error = p.stderr[-4000:]
    except subprocess.TimeoutExpired:
        error = f'超过 {timeout:g} 秒'
    return {'arm':arm,'character':role,'seed':seed,'status':'error','error':error}


def batch(args):
    tables()
    path = OUT/f'{args.name}.jsonl'
    jobs = [(a,c,n,a=='base' and (n>=20 or args.asc==0) and not args.no_audit,args.asc) for n in range(args.first,args.last+1)
            for c in args.roles for a in args.arms]
    if args.retry_from:
        incomplete = {(r['arm'],r['character'],r['seed']) for r in rows(OUT/f'{args.retry_from}.jsonl')
                      if r['status'] not in ('victory','death')}
        jobs = [j for j in jobs if j[:3] in incomplete]
    random.Random(21).shuffle(jobs)
    with path.open('x',buffering=1) as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs = [pool.submit(execute,j,args.timeout) for j in jobs]
        for i, fut in enumerate(as_completed(fs),1):
            r = fut.result()
            f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
            if i%10==0 or i==len(jobs) or r['status']=='error':
                print(i,len(jobs),r['arm'],r['character'],r['seed'],r['status'],r.get('error',''),flush=True)


def six(xs):
    if not xs:
        return []
    return [mean(xs),min(xs),*(quantiles(xs,n=4,method='inclusive') if len(xs)>1 else xs*3),max(xs)]


def paired(xs):
    return [mean(xs),stdev(xs)/math.sqrt(len(xs)) if len(xs)>1 else None] if xs else []


def mcnemar(b,c):
    n=b+c
    return min(1.0,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n) if n else 1.0


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip() and line.endswith('\n')]


def info(k):
    x = DB.get(k, {})
    return x.get('name', {}).get('zhs', k), x.get('rarity_zhs', '未核对')


def audit_summary(valid) -> dict[str, Any]:
    audit = [r for r in valid if r['arm']=='base' and (r['seed']>=20 or r.get('asc')==0)]
    uses = []
    fights = []
    roots = []
    for r in audit:
        anchor = {k:r[k] for k in ('character','seed')}
        lookup = {f['number']:f for f in r['fights']}
        for f in r['fights']:
            fights.append(anchor | f)
        for u in r['uses']:
            f = lookup[u['fight']]
            uses.append(anchor | u | {'battle_loss':f.get('loss'),'battle_dead':f['dead'], 'dry':f.get('dry')})
        roots.extend(anchor | x for x in r['traces'])
    assert sum(r['potions'].get('used',0) for r in audit)==len(uses)
    use_buckets = defaultdict(list)
    for u in uses:
        for k in ('all',u['room'],u['potion'],u['potion']+'/'+u['room']):
            use_buckets[k].append(u)
    stats = {}
    for k, us in sorted(use_buckets.items()):
        paired_bottles = [u['bottle'] for u in us if 'bottle' in u]
        saves = [p['hold']['loss']-p['drink']['loss'] for p in paired_bottles]
        hp_saves = [p['drink']['hp']-p['hold']['hp'] for p in paired_bottles]
        stats[k] = {'uses':len(us),'normal':sum(u['room']=='monster' for u in us),'paired':len(saves),
                    'lt5':sum(x<5 for x in saves),'5_to_12':sum(5<=x<12 for x in saves),'ge12':sum(x>=12 for x in saves),
                    'saved_loss':six(saves),'saved_end_hp':six(hp_saves),
                    'dies_unless_drunk':sum(p['hold']['dead'] and not p['drink']['dead'] for p in paired_bottles),
                    'dies_when_drunk':sum(p['drink']['dead'] and not p['hold']['dead'] for p in paired_bottles),
                    'both_die':sum(p['hold']['dead'] and p['drink']['dead'] for p in paired_bottles),
                    'small_without_death':sum(d<5 and not p['hold']['dead'] and not p['drink']['dead']
                                             for d,p in zip(saves,paired_bottles,strict=True)),
                    'dry_survive':sum(u['dry'] is not None and not u['dry']['dead'] for u in us),
                    'floor':six([u['floor'] for u in us]),'act':dict(Counter(u['act'] for u in us)),
                    'hp_fraction':six([u['hp']/u['max_hp'] for u in us if u.get('max_hp')]),
                    'battle_loss':six([u['battle_loss'] for u in us if u['battle_loss'] is not None]),
                    'battle_dead':sum(u['battle_dead'] for u in us)}
    dry = [f for f in fights if f.get('dry') and not f.get('log_dropped') and not f['dry'].get('log_dropped')]
    robust_win = sum(not f['dead'] and not f['dry']['dead'] and abs(f['dry']['loss']-f['loss'])<5
                     and abs(f['hp']-f['dry']['hp'])<5 for f in dry)
    # 正式稀有优先，事件药另列；没有 20 次就显示缺额。
    rare = [x for x in roots if DB.get(x['potion'],{}).get('rarity')=='Rare']
    sample = sorted(rare,key=lambda x:hashlib.blake2b(f"{x['character']}/{x['seed']}/{x['step']}".encode()).digest())[:20]
    amber = [u for u in uses if u['potion']=='AMBERGRIS']
    amber_held = sum(any('AMBERGRIS' in f['belt'] for f in r['fights']) or 'AMBERGRIS' in r['terminal']
                     or any(u['potion']=='AMBERGRIS' for u in r['uses']) or bool(r.get('acquired_by_kind',{}).get('AMBERGRIS'))
                     for r in audit)
    amber_rows = [u | {'heal_overflow':max(0,u['hp']-u['max_hp']+u['max_hp']//2),
                       'near_death':u['hp']<=u['max_hp']*0.2} for u in amber]
    amber_rollouts = [x for x in roots if x['potion']=='AMBERGRIS']
    amber_pairs = [u['bottle'] for u in amber_rows if 'bottle' in u]
    by_room = {room: {'fights':sum(f['room']==room for f in fights),
                      'fights_with_active_use':sum(f['room']==room and bool(f['uses']) for f in fights),
                      'bottle_count':sum(u['room']==room for u in uses)} for room in sorted({f['room'] for f in fights})}
    amber_summary = {'uses':len(amber_rows), 'runs_using':len({(u['character'],u['seed']) for u in amber_rows}),
                     'tracked_gains':sum(r.get('acquired_by_kind',{}).get('AMBERGRIS',0) for r in audit),
                     'runs_tracking_gains':sum(r.get('usage_version',0)>=3 for r in audit),
                     'rooms':dict(Counter(u['room'] for u in amber_rows)),
                     'hp_before':six([u['hp'] for u in amber_rows]),
                     'observed_heal':six([u['after_hp']-u['hp'] for u in amber_rows]),
                     'overheal':six([u['heal_overflow'] for u in amber_rows]),
                     'near_death':sum(u['near_death'] for u in amber_rows),
                     'near_death_hold_dies_drink_wins':sum(u['near_death'] and u.get('bottle',{}).get('hold',{}).get('dead',False)
                                                          and not u['bottle']['drink']['dead'] for u in amber_rows),
                     'pairs':len(amber_pairs),
                     'hold_dies_drink_wins':sum(p['hold']['dead'] and not p['drink']['dead'] for p in amber_pairs),
                     'saved_loss':six([p['hold']['loss']-p['drink']['loss'] for p in amber_pairs]),
                     'saved_end_hp':six([p['drink']['hp']-p['hold']['hp'] for p in amber_pairs])}
    gaps = []
    for x in sample:
        q = next((r['q'] for r in x['candidates'] if r['chosen']),None)
        alt = [r['q'] for r in x['candidates'] if r['q'] is not None and not r['potion']]
        avail = [r['q'] for r in x['candidates'] if r['q'] is not None]
        if q is not None and alt:
            gaps.append({'gap_nonpotion':q-max(alt),'gap_best':q-max(avail),'q_span':max(avail)-min(avail),
                         'visits':sum(r['visits'] for r in x['candidates'])})
    streams = {str(flag):[r for x in sample for r in x.get('rollouts',[]) if r['deferred_first']==flag] for flag in (False,True)}
    rollout_stats = {k:{'n':len(v),'drank':sum(r['drinks']>0 for r in v),'terminal':sum(r['terminal'] for r in v),
                        'terminal_kept':sum(r['terminal'] and r['kept']>0 for r in v),'first':six([r['first'] for r in v if r['first']])}
                     for k,v in streams.items()}
    fight_damage = [f['loss'] for f in fights if f.get('loss') is not None and not f.get('log_dropped')]
    roles = {c: {'runs':sum(r['character']==c for r in audit),
                 'fights':sum(f['character']==c for f in fights),
                 'uses':sum(u['character']==c for u in uses),
                 'single_bottle_pairs':sum(u['character']==c and 'bottle' in u for u in uses)} for c in ROLES}
    return {'runs':len(audit),'n_fights':len(fights),'by_room':by_room,'by_role':roles,'arm_stats':arm_stats(audit),
            'battle_loss':six(fight_damage),'battle_damage_n':len(fight_damage),'battle_zero_damage':fight_damage.count(0),
            'battle_deaths':sum(f['dead'] for f in fights),
            'amber_held_runs':amber_held,'amber':amber_rows,'amber_summary':amber_summary,'amber_root_samples':amber_rollouts[:8],
            'gaps':gaps,'rollout_probe':rollout_stats,
            'whole_fight_pairs':len(dry),'whole_fight_little_effect':robust_win,
            'whole_fight_survives':sum(not f['dry']['dead'] for f in dry),
            'whole_fight_saves':six([(f['entry_hp'] if f['dry']['dead'] else f['dry']['loss'])-
                                    (f['entry_hp'] if f['dead'] else f['loss']) for f in dry]),
            'use_stats':stats,'root_sample':sample,'root_rare':len(rare),'root_event':len(roots)-len(rare),
            'bottle_errors':dict(Counter(u.get('bottle_error','没有分支') for u in uses if 'bottle' not in u)),
            'used_by_floor':dict(Counter(f"{u['act']}/{u['floor']}/{u['room']}" for u in uses))}


def num(x):
    return '／'.join(f'{a:.2f}' for a in x) if x else '—'


def arm_stats(rs) -> dict[str, Any]:
    bosses = [len(f['belt']) for r in rs for f in r['fights'] if f['room']=='boss']
    occupancy = Counter(ident(k) for r in rs for f in r['fights'] for k in f['belt'])
    tracked = [r for r in rs if r.get('usage_version',0)>=3]
    occ = Counter(ident(k) for r in tracked for f in r['fights'] for k in f['belt'])
    drops = sum((Counter(r['overflow_by_kind']) for r in tracked),Counter())
    discarded = sum((Counter(r['discarded_by_kind']) for r in tracked),Counter())
    gains = sum((Counter(r['acquired_by_kind']) for r in tracked),Counter())
    types = {k:{'occupied_fights': occupancy.get(k,0),'gains': gains.get(k,0),'tracked_occupied':occ.get(k,0),
                'fights_per_gain':occ.get(k,0)/gains[k] if gains[k] else None,
                'overflow':drops.get(k,0),'removed':discarded.get(k,0)}
             for k in sorted(occupancy.keys() | drops.keys() | discarded.keys() | gains.keys())}
    usage = [u for r in rs for u in r['uses']]
    good = [u for u in usage if DB.get(u['potion'],{}).get('rarity') in ('Rare','Event')]
    active_by_tier = {tier: {'total':sum(DB[u['potion']]['rarity']==tier for u in good),
                             'boss':sum(DB[u['potion']]['rarity']==tier and u['room']=='boss' for u in good)}
                      for tier in ('Rare','Event')}
    ended = Counter(ident(k) for r in rs for k in r['terminal'])
    return {'n':len(rs),'win':sum(r['won'] for r in rs),'floor':six([r['floor'] for r in rs]),
            'terminal_by_potion':dict(ended),'terminal_empty':sum(not r['terminal'] for r in rs),
            'seconds':six([r['seconds'] for r in rs]),'bosses':len(bosses),'empty':bosses.count(0),'boss_belt':six(bosses),
            'use_logged':len(usage),'use_count':sum(r['potions'].get('used',0) for r in rs),
            'occupancy':types,'tracked_runs':len(tracked),'untyped_overflow':sum(r['potions'].get('overflow',0) for r in rs)-drops.total(),
            'good':len(good),'good_boss':sum(u['room']=='boss' for u in good),'active_by_tier':active_by_tier,
            'potion_by_room':dict(Counter(u['room'] for u in usage)),
            'potion_totals':{k:sum(r['potions'].get(k,0) for r in rs) for k in ('acquired','used','discarded','overflow','terminal','forbidden','deferred')},
            'balance_errors':sum(bool(r['potions'].get('balance')) for r in rs),
            'potions':{k:six([r['potions'].get(k,0) for r in rs]) for k in ('acquired','used','discarded','overflow','terminal')}}


def summarize(name, supplemental=()):
    source = rows(OUT/f'{name}.jsonl')
    data = {(r['arm'],r['character'],r['seed']):r for r in source}
    for file in supplemental:
        for row in rows(OUT/f'{file}.jsonl'):
            k = (row['arm'],row['character'],row['seed'])
            if row['status'] in ('victory','death') or k not in data:
                data[k] = row
    valid = [r for r in data.values() if r['status'] in ('victory','death')]
    archives = () if name=='a0' else release_path('TEACHER_POTION_AUDIT_DATA_COMBAT_PRIOR_FULLRUN', 'data/combat_prior/fullrun').glob('runs*.jsonl')
    old = {(r['character'],r['seed']):r for p in archives
           for r in rows(p) if r['arm']=='c1.0_lp4' and r['status'] in ('victory','death')}
    base = {(r['character'],r['seed']):r for r in valid if r['arm']=='base'}
    all_arms: dict[str, Any] = {}
    header = '| 臂 | 对数 | 胜局：基线→本臂 | 负转胜／胜转负 | McNemar p | 层数六数 | 层数差±SE | 首领药栏均值；空栏 | 稀有／事件药用于首领 |\n|---|---:|---:|---:|---:|---|---|---|---|'
    text = [('胜局与层数仅用该臂和基线共同完成的局；首领药栏和用药统计用该臂全部有效局。'
             '六数顺序：均值／最小／P25／中位数／P75／最大。'),
            '有未完成对局时，完成对的估计不代表固定样本结论。','',header]
    for a in ARMS:
        rs = [r for r in valid if r['arm']==a]
        matched = [r for r in rs if (r['character'],r['seed']) in base]
        if not rs:
            continue
        def pair(rr):
            bs = [base[r['character'],r['seed']] for r in rr]
            up = sum(r['won'] and not b['won'] for r,b in zip(rr,bs,strict=True))
            down = sum(b['won'] and not r['won'] for r,b in zip(rr,bs,strict=True))
            return {'base_wins':sum(b['won'] for b in bs),'wins':sum(r['won'] for r in rr),'win_diff':[up,down],
                    'p':mcnemar(up,down),'floor_pair':paired([r['floor']-b['floor'] for r,b in zip(rr,bs,strict=True)]),
                    'paired_floor':six([r['floor'] for r in rr]), 'paired_base_floor':six([r['floor'] for r in bs])}
        result: dict[str, Any] = arm_stats(rs) | pair(matched)
        result['pairs'] = len(matched)
        result['by_role'] = {c:arm_stats([r for r in matched if r['character']==c]) |
                              pair([r for r in matched if r['character']==c]) for c in ROLES}
        all_arms[a] = result
        delta = result['floor_pair']
        d = f'{delta[0]:+.2f}±{delta[1]:.2f}' if len(delta)>1 and delta[1] is not None else '—'
        b = result['boss_belt']
        boss = f"{b[0]:.2f}；{result['empty']}/{result['bosses']}" if b else '—'
        potion = f"{result['good_boss']}/{result['good']}" if result['good'] else '—'
        text.append(f"| {a} | {len(matched)} | {result['base_wins']}→{result['wins']} | {result['win_diff'][0]}／{result['win_diff'][1]} | {result['p']:.4g} | {num(result['paired_floor'])} | {d} | {boss} | {potion} |")
    inv = ['| 臂 | 药水 | 总占位（瓶×战斗） | 可追踪获得 | 可追踪平均占场 | 可识别满栏丢失 | 非喝药移除 |',
           '|---|---|---:|---:|---:|---:|---:|']
    for a,z in all_arms.items():
        for k,t in sorted(z['occupancy'].items()):
            m = t['fights_per_gain']
            q = f'{m:.2f}' if m is not None else '—'
            inv.append(f"| {a} | {info(k)[0]} | {t['occupied_fights']} | {t['gains']} | {q} | {t['overflow']} | {t['removed']} |")
        inv.append(f"| {a} | 未识别满栏丢失 | — | — | — | {z['untyped_overflow']} | — |")
    (OUT/f'{name}-inventory.md').write_text('\n'.join(inv)+'\n')
    au = audit_summary(valid)
    expected = len(ROLES)*20 if name=='a0' else len(ARMS)*60*len(ROLES)
    all_stats = {'expected':expected,'observed':len(data),'completed':len(valid),
                 'unreturned':max(0,expected-len(data)),
                 'binding_counts':dict(Counter(r.get('binding','未记录') for r in valid)),
                 'missing':[r for r in data.values() if r['status'] not in ('victory','death')],
                 'archived':len(old),'archived_win':sum(r['won'] for r in old.values()),
                 'archive_common':len(base.keys()&old.keys()),
                 'archive_equal':sum((base[k]['won'],base[k]['floor'])==(old[k]['won'],old[k]['floor']) for k in base.keys()&old.keys()),
                 'archive_mismatches':[{'character':k[0],'seed':k[1],
                                        'new':[base[k]['won'],base[k]['floor']],
                                        'archived':[old[k]['won'],old[k]['floor']]}
                                       for k in sorted(base.keys()&old.keys())
                                       if (base[k]['won'],base[k]['floor'])!=(old[k]['won'],old[k]['floor'])],
                 'arms':all_arms,'audit':au}
    (OUT/f'{name}-summary.json').write_text(json.dumps(all_stats,ensure_ascii=False,indent=2)+'\n')
    (OUT/f'{name}-runs.md').write_text('\n'.join(text)+'\n')
    text = ['| 药水／房型 | 稀有度 | 用药数 | 普通战占比 | 单瓶配对 | 省血 <5／5–<12／≥12 | 不用会死 | 少损六数 | 结束生命差六数 |',
            '|---|---|---:|---:|---:|---:|---:|---|---|']
    for k,z in au['use_stats'].items():
        ident0,sep,room = k.partition('/')
        title,rarity=info(ident0)
        room_cn = {'monster':'普通','elite':'精英','boss':'首领','event':'事件','all':'全体'}
        title = str(room_cn.get(title,title))+(f'／{room_cn.get(room,room)}' if sep else '')
        text.append(f"| {title} | {rarity if ident0 in DB else '—'} | {z['uses']} | {z['normal']}/{z['uses']} | {z['paired']} | {z['lt5']}／{z['5_to_12']}／{z['ge12']} | {z['dies_unless_drunk']} | {num(z['saved_loss'])} | {num(z['saved_end_hp'])} |")
    (OUT/f'{name}-uses.md').write_text('\n'.join(text)+'\n')
    write_cases(name,au['root_sample'])
    write_findings(name,all_stats)


def write_findings(name, stats):
    au = stats['audit']
    use = au['use_stats'].get('all', {})
    incomplete = ' 按完成时间截取的结果只作描述。' if stats['unreturned'] else ''
    md = [(f"已返回 {stats['observed']}/{stats['expected']} 局；有效 {stats['completed']} 局，"
           f"失败 {len(stats['missing'])} 局。{incomplete}"),
          f"详细基线：{au['runs']} 局、{au['n_fights']} 场。", '',
          '| 房型 | 战斗数 | 有主动用药的战斗 | 主动用药瓶数 |',
          '|---|---:|---:|---:|']
    rooms = {'monster':'普通','elite':'精英','boss':'首领','event':'事件'}
    for k, r in au['by_room'].items():
        md.append(f"| {rooms.get(k,k)} | {r['fights']} | {r['fights_with_active_use']} | {r['bottle_count']} |")
    if au['battle_damage_n']:
        md += ['', (f"实战累计伤害六数：{num(au['battle_loss'])}；零伤害 {au['battle_zero_damage']}/{au['battle_damage_n']} 场；"
                   f"阵亡 {au['battle_deaths']}/{au['n_fights']} 场。")]
    if use:
        md += ['', (f"单瓶配对 {use['paired']}/{use['uses']}：少损 <5／5–<12／≥12 HP 为 "
                    f"{use['lt5']}／{use['5_to_12']}／{use['ge12']}；"
                    f"禁瓶死而饮用胜 {use['dies_unless_drunk']}，禁瓶胜而饮用死 {use['dies_when_drunk']}，两边都死 {use['both_die']}。"),
               f"少损六数 {num(use['saved_loss'])}；结束生命差六数 {num(use['saved_end_hp'])}。",
               (f"从开局禁用主动喝药的战斗：{au['whole_fight_pairs']} 对，"
                f"两边均胜且伤害和结束生命差的绝对值均小于 5 HP：{au['whole_fight_little_effect']} 对。")]
    a = au['amber_summary']
    md += ['', '### 龙涎香',
           (f"已观察持有 {au['amber_held_runs']}/{au['runs']} 局；取得 {a['tracked_gains']} 瓶"
            f"（逐种取得覆盖 {a['runs_tracking_gains']} 局）；{a['runs_using']} 局共用 {a['uses']} 瓶。"),
           f"用前生命／实际回复／溢出六数：{num(a['hp_before'])}；{num(a['observed_heal'])}；{num(a['overheal'])}。",
           f"用前生命不超过上限 20%：{a['near_death']}/{a['uses']}；其中禁瓶死而饮用胜 {a['near_death_hold_dies_drink_wins']}。",
           (f"单瓶配对 {a['pairs']} 对，禁瓶死而饮用胜 {a['hold_dies_drink_wins']}；"
            f"少损和结束生命差六数分别为 {num(a['saved_loss'])}、{num(a['saved_end_hp'])}。"), '',
           '### 普通战稀有药根候选',
           f"共 {au['root_rare']} 例，固定排序抽取 {len(au['root_sample'])} 例；事件药另计 {au['root_event']} 例。"]
    gaps = au['gaps']
    if gaps:
        md.append(f"所选原始 Q 低于最佳非药 {sum(g['gap_nonpotion']<0 for g in gaps)}/{len(gaps)} 例；"
                  f"用药 Q 对最佳非药差值范围 {min(g['gap_nonpotion'] for g in gaps):+.6f}"
                  f" 至 {max(g['gap_nonpotion'] for g in gaps):+.6f}。")
    for flag, r in au['rollout_probe'].items():
        md.append(f"{'先执行一步非药' if flag=='True' else '直接开始推演'}：喝过任一瓶 {r['drank']}/{r['n']}，"
                  f"走到终局 {r['terminal']}/{r['n']}；其中终局保有任一瓶 {r['terminal_kept']}/{r['terminal']}。")
    (OUT/f'{name}-findings.md').write_text('\n'.join(md)+'\n')


def write_cases(name, cases):
    cards = {x['id']:x['name']['zhs'] for x in json.loads(Path('gamedb/v0.111.0/cards.json').read_text())}
    stats = []
    for n,c in enumerate(cases,1):
        rows0 = c['candidates']
        selected = next((x for x in rows0 if x['chosen']),None)
        q = selected['q'] if selected else None
        non = [x['q'] for x in rows0 if not x['potion'] and x['q'] is not None]
        comparison = q-max(non) if q is not None and non else None
        title,_ = info(c['potion'])
        stats.append(f"## {n}. {title}，{c['character']}／种子 {c['seed']}／第 {c['floor']} 层／回合 {c['turn']}；{c['hp']}/{c['max_hp']} HP")
        stats.append(f'所选减最高非药 Q：{comparison:+.6f}' if comparison is not None else '没有可比较的根分数')
        stats.extend(['','| 候选 | 访问 | Q | 选中 |','|---|---:|---:|---|'])
        for r in rows0:
            typ, *rest = run_key(r['action'])
            move = ('打 '+cards.get(r['card'],r['card'])+('+' if r['upgraded'] else '') if r['card'] else
                    '用 '+info(ident(r['potion']))[0] if r['potion'] else '结束回合' if typ=='end_turn' else typ)
            if rest:
                move += f'〔{rest[0]+1}〕'
                if rest[1] is not None:
                    move += f' → 敌{rest[1]+1}'
            val = f"{r['q']:.6f}" if r['q'] is not None else '—'
            stats.append(f"| {move} | {r['visits']} | {val} | {'是' if r['chosen'] else ''} |")
        stats.append('')
    (OUT/f'{name}-roots.md').write_text('\n'.join(stats)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('worker','batch','summary'))
    p.add_argument('--name',default='matrix')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--roles',nargs='+',choices=ROLES,default=ROLES)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--last',type=int,default=59)
    p.add_argument('--asc',type=int,choices=[0,10],default=10)
    p.add_argument('--workers',type=int,default=104)
    p.add_argument('--timeout',type=float,default=4800)
    p.add_argument('--no-audit',action='store_true')
    p.add_argument('--retry-from',help='只重跑指定批次 JSONL 中失败或达到步数上限的键')
    p.add_argument('--supplement',nargs='*',default=[])
    args = p.parse_args()
    if args.mode=='worker':
        print(json.dumps(run_one(*json.load(sys.stdin)),ensure_ascii=False,separators=(',',':')))
    elif args.mode=='batch':
        assert 1<=args.workers<=110
        batch(args)
    else:
        summarize(args.name,args.supplement)


if __name__=='__main__':
    main()
