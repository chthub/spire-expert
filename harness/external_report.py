"""把外部样本、同入场对照和两段原文生成到可审阅报告。"""

from release_config import path as release_path
import argparse
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

from harness.combat import Combat, enter
from harness.decision_report import ROLE, summarize, weighted_quant
from harness.external_eval import ENTRIES, ROOT, panel_rows, usage
from harness.run_combat import read_trace
from harness.tools import action
from scripts.combat_decision_trace import read_entries
from scripts.combat_turn_preview import Step, dumps, tool_arguments

R5 = release_path('EXTERNAL_REPORT_OUTPUTS_GAME_HARNESS_R5', 'outputs/combat-tools/r5')
ROOMS = {'monster':'普通','elite':'精英','boss':'首领'}


def traces(folder):
    return {p.stem:read_trace(p) for p in sorted(folder.glob('*.jsonl'))}


def series(values):
    if not values:
        return '—'
    return '/'.join(f'{weighted_quant([(v,1) for v in values],p):.2f}'.rstrip('0').rstrip('.')
                    for p in (0,.1,.25,.5,.75,.9,1))


def measure(rows):
    r = rows[-1]
    req = [x for x in rows if x['type']=='request']
    tokens = [sum(usage(x)[i] for x in req) for i in range(4)]
    legal = [x for x in req if x['stop'] not in {'下一项不合法','模型请求失败'}]
    calls = Counter(x['call'][0] for x in legal if x.get('call'))
    turns = list(Counter(x['segment'] for x in req).values())
    played = sum(k[0]=='play' for x in req for k in x.get('applied',()))
    requests = sum(bool(x.get('call') and x['call'][0]=='出牌') for x in req)
    return {'name':rows[0]['entry'],'seed':rows[0]['world_seed'],'role':rows[0]['character'],'room':rows[0]['room'],
            'result':r,'req':len(req),'legal':len(legal),'tokens':tokens,'turns':turns,'played':played,'play_calls':requests,
            'query':calls['查看'],'knowledge':calls['百科'],'seconds':r.get('wall_ns',0)/1e9,
            'err':sum(x['stop']=='模型请求失败' for x in req)}


def counts(group):
    c = Counter()
    for r in group:
        c['win'] += r['result']['outcome']=='win'
        c['loss'] += r['result']['outcome']=='loss'
        c['failed'] += r['result']['stop'] in {'接口失败','模型请求失败'}
    return c['win'],c['loss'],len(group)-c['win']-c['loss']-c['failed'],c['failed']


def by_room(arms):
    print('| 房型／角色 | 策略 | 胜／亡／未完（有效） | 接口失败 | 仅胜局敌方掉血 | 全部有效掉血 | 自伤／回血差额／净变化合计 | 零战损 |')
    print('| --- | --- | --- | ---: | --- | --- | --- | ---: |')
    for room, room_label in ROOMS.items():
        for role, label in [('', '合计'),*ROLE.items()]:
            for arm, data in arms.items():
                chosen=[r for r in data if r['room']==room and (not role or r['role']==role)]
                if not chosen:
                    continue
                valid=[r['result'] for r in chosen if r['result']['stop'] not in {'接口失败','模型请求失败'}]
                win,loss,other,failed=counts(chosen)
                damaged=[r.get('enemy_loss',0) for r in valid]
                fields=[room_label+'／'+label,arm,f'{win}／{loss}／{other}（{len(valid)}）',str(failed),
                        series([r.get('enemy_loss',0) for r in valid if r['outcome']=='win']),series(damaged),
                        '／'.join(str(sum(r.get(k,0) for r in valid)) for k in ('self_loss','positive_unlogged_delta','hp_change')),
                        f'{sum(not any(r.get(k,0) for k in ("enemy_loss","self_loss","unattributed_loss")) for r in valid)}/{len(valid)}']
                print('| '+' | '.join(fields)+' |')


def paired(observed, control):
    pairs=[(r['result'],control[k][-1]) for k,r in observed.items() if k in control and r['result']['stop']!='接口失败']
    def score(r):
        return ({'win':1,'loss':-1}.get(r['outcome'],0),-r.get('enemy_loss',0) if r['terminal'] else 0)
    changes=Counter((score(a)>score(b))-(score(a)<score(b)) for a,b in pairs)
    diffs=[a.get('enemy_loss',0)-b.get('enemy_loss',0) for a,b in pairs if a['terminal'] and a['outcome']==b['outcome']]
    up=sum(a['outcome']=='win' and b['outcome']!='win' for a,b in pairs)
    down=sum(b['outcome']=='win' and a['outcome']!='win' for a,b in pairs)
    p=min(1,2*sum(comb(up+down,i) for i in range(min(up,down)+1))/2**(up+down))
    print(f'- 配对 {len(pairs)} 场：按胜／未完／亡、同胜负时按敌方掉血，变好／持平／变差 {changes[1]}／{changes[0]}／{changes[-1]}。'
          f' 同终局同胜负 {len(diffs)} 场的掉血差（外部模型减对照）{series(diffs)}；'
          f'仅外部胜／仅对照胜 {up}／{down}，精确 McNemar p={p:.3g}。')


def point_table(root):
    path=root/'points'
    if not path.exists():
        return
    panel=panel_rows()
    model={}
    for p in path.glob('*.jsonl'):
        r=read_trace(p)[0]
        model[r['id'],r['menu'],r['rep']]=r
    base={(r['id'],r['menu'],r['rep']):r for r in read_trace(release_path('EXTERNAL_REPORT_OUTPUTS_GAME_HARNESS_POINTS_27B_JSONL', 'outputs/combat-tools/points/27b.jsonl'))
          if r['arm']=='27b-base'}
    buckets={'全部':panel,'差距显著':[p for p in panel if p['significant']],
             '近分组':[p for p in panel if len(p['band'])>1],'用药':[p for p in panel if p['potion']]}
    print('\n### 决策点 315 点\n')
    print('每点三次响应，无采样温度参数；MCTS、随机与前节同口径。27B 取种子 0–2。混合臂使用同一冻结近分组，'
          '单项直接取、空组回退 MCTS。非法回复计未命中，不计入血量和阵亡平均。\n')
    print('| 切片 | 选择者 | 有效／应答 | 最优命中率 | 平均多丢；分布 | 阵亡率 |\n| --- | --- | ---: | ---: | --- | ---: |')
    for name,group in buckets.items():
        for arm,source,near in [('MCTS','mcts',False),('随机','random',False),('27B 底座',base,False),
                                 ('高强度',model,False),('27B 近分混合',base,True),('高强度近分混合',model,True)]:
            if isinstance(source,str):
                r=summarize(group,source,'全候选','基线',{})
                death=f'{100*r["death"]:.2f}%'
                print(f'| {name} | {arm} | {r["valid"]}/{r["requests"]} | {100*r["hit"]:.1f}% | {r["regret"]:.2f}；'
                      f'{"/".join(f"{v:.2f}" for v in r["quantiles"])} | {death} |')
                continue
            # 三次评分分别复用决策报告的单次评分下标 5，并合并候选样本。
            expanded=[]
            answer={}
            for p in group:
                for rep in range(3):
                    q=p | {'id':p['id']+f'/{rep}'}
                    expanded.append(q)
                    for menu in ('full','near'):
                        if row:=source.get((p['id'],menu,rep)):
                            answer[q['id'],'27b-base',menu,5]=row
            r=summarize(expanded,'27b-base','混合' if near else '全候选','贪心',answer)
            death='—' if r['death'] is None else f'{100*r["death"]:.2f}%'
            gap='—' if r['regret'] is None else f'{r["regret"]:.2f}'
            print(f'| {name} | {arm} | {r["valid"]}/{r["requests"]} | {100*r["hit"]:.1f}% | {gap}；'
                  f'{"/".join("—" if v is None else f"{v:.2f}" for v in r["quantiles"])} | {death} |')


def block(text):
    print('\n````text\n'+text+'\n````')


def raw(rows):
    before=None
    for x in rows[1:-1]:
        if x['type']!='request':
            continue
        if before!=x['segment']:
            before=x['segment']
            print(f'\n**{x["round"]}**')
            block(x['messages'][1]['content'])
        wire=x.get('wire',{})
        print(f'\n请求 {x["number"]} · {x["stop"]}')
        text = x.get('assistant_text', wire.get('response_content')) or ''
        if text:
            block(text)
        for summary in x.get('reasoning_summary') or ():
            print('\n服务端推理摘要：')
            block(summary)
        block(dumps(wire.get('native_calls') or [])+'\n'+x.get('return',''))


def project_mcts(rows, entry):
    game=Combat(enter(entry,rows[0]['world_seed']),entry,legacy_turns=rows[0].get('version', 1) == 1)
    turns=defaultdict(list)
    for row in rows[1:-1]:
        if row['type']!='action':
            continue
        data=row['action']
        key=(data[0],tuple(data[1])) if data[0]=='choose' else tuple(data)
        b=game.board
        stub=Step(b,b,key,[],set(),game.segment,game.label(),game.label())
        name,args,items=tool_arguments([stub])
        # 对老师留存的原始动作做确定性重放；选项归并时用真实引擎动作。
        before=game.segment
        if key[0]=='choose':
            st=game.advance(key)
            from scripts.combat_turn_preview import batch_result

            result=batch_result(game.preview.public,b,name,items,lambda _,step=st:step,round_label=stub.round_label,
                                separate_turns=not game.legacy_turns).text()
        else:
            result,_,applied=action(game,name,items)
            if applied!=[key]:
                raise ValueError('老师动作不能回放')
        turns[before].append((name+'('+dumps(args)+')',result))
    return turns


def comparisons(high,mcts):
    highs=defaultdict(list)
    ranked=[]
    for k, rows in high.items():
        if k not in mcts or rows[-1]['stop']=='接口失败':
            continue
        for row in rows:
            if row['type']=='request':
                highs[k,row['segment']].append(row)
        losses=defaultdict(int)
        old_round=None
        segment=0
        for row in mcts[k]:
            if row['type']!='action':
                continue
            ledger=row['ledger']
            if ledger['round']!=old_round:
                segment+=1
                old_round=ledger['round']
            losses[segment]+=ledger.get('enemy_loss',0)
        for (battle,seg), req in highs.items():
            if battle!=k or seg not in losses or not req[-1]['stop'].startswith(('战斗结束','新回合开始')):
                continue
            n=sum(l.get('enemy_loss',0) for x in req for l in x.get('ledger',()))
            ranked.append((abs(n-losses[seg]),k,seg,n,losses[seg]))
    order=sorted(ranked,reverse=True)
    keys=[high[k][0]['entry'] for _,k,_,_,_ in order[:20]]
    entries=read_entries(ENTRIES,keys) if keys else {}
    print('\n### 与 MCTS 差异最大的 5 个完成回合\n')
    print('在双方有记录的同一回合按敌方掉血绝对差排序；两边各自真实牌号与回包原文，只展示行动事实。')
    n=0
    for diff,k,seg,left,right in order[:20]:
        try:
            teacher=project_mcts(mcts[k],entries[high[k][0]['entry']][0])
        except (ValueError,KeyError,RuntimeError,StopIteration):
            continue
        if seg not in teacher:
            continue
        n+=1
        print(f'\n#### `{k}` · 回合段 {seg}；敌方掉血 高强度 {left}／MCTS {right}（差 {diff}）')
        print('\n**高强度**')
        for req in highs[k,seg]:
            block(dumps(req.get('call'))+'\n'+req.get('return',''))
        print('\n**MCTS**')
        for call,text in teacher[seg]:
            block(call+'\n'+text)
        if n==5:
            break


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--examples',action='store_true')
    args=p.parse_args()
    root=args.root
    pilot=traces(root/'pilot')
    high=traces(root/'high')
    low=traces(root/'low')
    mcts=traces(R5/'reference/off/mcts')
    rnd=traces(R5/'reference/off/random')
    qwen=traces(R5/'off/27b-base')
    print('## gpt-6.2-sol 零训练\n')
    print('组合对照为既有 35 个 A10 入场 × 世界种子 913、914。高强度用官方 [Responses API]'
          '(https://developers.openai.com/api/reference/resources/responses/methods/create) 的 `reasoning.effort=high`。'
          '原生工具只发公开页、ASCII 函数名的工具定义、结构化调用与工具回包；中文参数不变。'
          '每回合最多 30 请求，27B 历史对照上限 12；非同预算。阵亡和接口失败分开。'
          ' `reasoning.summary=auto` 获取服务端摘要；当次无摘要时存空列表，不回填任何摘要或模型文字。')
    print(f'\n轨迹落盘：高强度 {len(high)}/70、低强度 {len(low)}/10、'
          f'决策点回答 {sum(1 for _ in (root/"points").glob("*.jsonl"))}/1272。'
          '按入场既定世界种子 901 的 30 次上限回归 131/131 与直接 MCTS 终局对照一致。')
    print('\n### 小样与 token 预算\n\n| 入场 | 请求 | 合法 | 输入／输出（含推理）／推理／缓存 token | 秒 | 结果 |\n| --- | ---: | ---: | --- | ---: | --- |')
    for rows in pilot.values():
        r=measure(rows)
        print(f'| {ROLE[r["role"]]} `{r["name"]}` | {r["req"]} | {r["legal"]}/{r["req"]} | '
              f'{"／".join(map(str,r["tokens"]))} | {r["seconds"]:.2f} | {r["result"]["outcome"] or r["result"]["stop"]} |')
    if (root/'forecast.json').is_file():
        plan=read_trace(root/'forecast.json')[0]
        print('\n预算门槛数据：`'+dumps(plan)+'`。战斗输入／输出按五场实测线性外推；决策点输入按 UTF-8 字节上限估算，输出用上限。')
    if high:
        print('\n### 房型与角色对照\n\n掉血为用户模型所受敌方造成的实际掉血，七数顺序最小/P10/P25/中位/P75/P90/最大；'
              '未完场实际观测到停止点，回血列是记账正差额。\n')
        by_room({name:[measure(rows) for k,rows in arm.items() if k in high] for name,arm in
                 [('高强度',high),('MCTS',mcts),('27B 底座',qwen),('随机',rnd)]})
        paired({k:measure(r) for k,r in high.items()},mcts)
        print('\n### 高强度实际调用\n')
        print('| 房型 | 合法／请求 | 每回合请求 | 张／出牌调用 | 查看／百科 | 入／出／推理／缓存 token | 场耗时秒 |\n| --- | ---: | --- | ---: | --- | --- | --- |')
        for room, title in ROOMS.items():
            group=[measure(x) for x in high.values() if x[0]['room']==room]
            if not group:
                continue
            n=sum(x['play_calls'] for x in group)
            print(f'| {title} | {sum(x["legal"] for x in group)}/{sum(x["req"] for x in group)} | '
                  f'{series([i for x in group for i in x["turns"]])} | {sum(x["played"] for x in group)/max(n,1):.2f} | '
                  f'{sum(x["query"] for x in group)}／{sum(x["knowledge"] for x in group)} | '
                  f'{"／".join(str(sum(x["tokens"][i] for x in group)) for i in range(4))} | {series([x["seconds"] for x in group])} |')
        errors=defaultdict(list)
        for key,rows in high.items():
            for x in rows:
                if x.get('stop')=='下一项不合法':
                    why=x.get('protocol_error') or next((v.partition('：')[2] for v in x['return'].splitlines() if v.startswith('停在: ')), '参数非法')
                    errors[why].append((key,x))
        for why,examples in sorted(errors.items(),key=lambda x:-len(x[1])):
            key,x=examples[0]
            print(f'\n- {why}：{len(examples)} 次。`{key}` 请求 {x["number"]}。')
            block(dumps(x.get('wire',{}).get('native_calls'))+'\n'+(x.get('wire',{}).get('response_content') or ''))
    if low:
        print('\n### 同场高／低强度\n\n| 强度 | 胜/亡/未完/接口失败 | 入／出／推理／缓存 token |\n| --- | --- | --- |')
        for label,vals in [('高',[high[k] for k in low if k in high]),('低',list(low.values()))]:
            g=[measure(x) for x in vals]
            print(f'| {label} | {"／".join(map(str,counts(g)))} | {"／".join(str(sum(x["tokens"][i] for x in g)) for i in range(4))} |')
    point_table(root)
    if args.examples:
        for outcome,title in [('win','首领胜'),('loss','首领负')]:
            candidates=[x for x in high.values() if x[0]['room']=='boss' and x[-1]['outcome']==outcome]
            print(f'\n### 完整对话：{title}\n')
            if not candidates:
                print('该类没有实测样本。')
                continue
            rows=min(candidates,key=len)
            print('`'+rows[0]['entry']+'`，system 和工具定义各列一次，下一回合重新发送，已发送历史不重复列出。')
            block(rows[1]['messages'][0]['content']+'\n'+dumps(rows[1]['tools']))
            raw(rows)
        if high:
            comparisons(high,mcts)


if __name__=='__main__':
    main()
