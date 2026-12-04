"""汇总同一入场的推理档位、离线表决与可核对的思考摘录。"""

from release_config import path as release_path
import argparse
import re
from collections import Counter, defaultdict
from itertools import groupby
from math import comb
from pathlib import Path
from statistics import mean

from harness.external_report import counts, measure, series, traces
from harness.run_combat import read_trace
from harness.thinking_eval import MODES, POINTS, ROOT
from harness.throughput_report import quant

ROOMS = {'monster':'普通','elite':'精英','boss':'首领'}
R5 = release_path('THINKING_REPORT_OUTPUTS_GAME_HARNESS_R5', 'outputs/combat-tools/r5')
EXTERNAL = release_path('THINKING_REPORT_OUTPUTS_GAME_HARNESS_EXTERNAL_HIGH', 'outputs/combat-tools/external/high')


def token(r):
    return ((r.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')


def mcnemar(a,b):
    counts_pair=Counter((a[k][-1]['outcome']=='win',b[k][-1]['outcome']=='win') for k in a.keys()&b.keys()
                        if all(x[k][-1]['stop'] not in {'模型请求失败','接口失败'} for x in (a,b)))
    improve, regress=counts_pair[True,False],counts_pair[False,True]
    n=improve+regress
    p=min(1,2*sum(comb(n,i) for i in range(min(improve,regress)+1))/2**n)
    return sum(counts_pair.values()),improve,regress,p


def vote(p,rows):
    counts_vote=Counter(a for a in rows if a is not None)
    # 并列用公开候选顺序，不看真实值。
    if not counts_vote:
        return None
    return max(p['order'],key=counts_vote.__getitem__)


def decision_stats(points, answer_lists):
    gaps,death=[],[]
    hits=0
    total=sum(len(x) for x in answer_lists.values())
    for p in points:
        for ix in answer_lists.get(p['id'],()):
            if ix is None:
                continue
            a=p['truth'][ix]
            gap=a['loss']-min(x['loss'] for x in p['truth'])
            gaps.append(gap)
            death.append(a['deaths']/a['n'])
            hits+=gap<1e-9
    return hits,total,len(gaps),mean(gaps) if gaps else None,mean(death) if death else None,series(gaps)


def points_table(root):
    panel=[r for r in read_trace(POINTS) if 'error' not in r]
    current={}
    completed=Counter()
    for mode in MODES:
        for f in (root/'points'/mode).glob('*.jsonl'):
            r=read_trace(f)[0]
            current[mode,r['id'],r['rep']]=r
            completed[mode]+=r.get('error') is None
    old={(r['id'],r['rep']):r['choice'] for r in read_trace(release_path('THINKING_REPORT_OUTPUTS_GAME_HARNESS_POINTS_27B_JSONL', 'outputs/combat-tools/points/27b.jsonl'))
         if r['arm']=='27b-base' and r['menu']=='full' and r['rep']<5 and 'error' not in r}
    print('\n### 决策点：单次推理与表决\n')
    print(f'四档新采样各计划 945 次；补采关闭思考用于九票。`{dict(completed)}` 为落盘且无接口错误的条数（off 含补票）。'
          '未落盘不计入分布，计划分母仍显示；九票只统计票齐的点，弃权不进入计票。\n')
    print('| 档位或表决 | 有效／已评分（计划） | 最优命中／已评分 | 平均多丢；分布 | 阵亡率（有效） |')
    print('| --- | ---: | ---: | --- | ---: |')
    for title,planned in [*((m,945) for m in MODES),*((f'关闭思考 {n} 票',315) for n in (1,3,5,9))]:
        data={}
        for p in panel:
            pid=p['id']
            if title in MODES:
                data[pid]=[r['choice'] for i in range(3) if (r:=current.get((title,pid,i))) and not r.get('error')]
            else:
                n=int(title.split()[1])
                first=range(min(n,5)); tail=range(5,n)
                if not all((pid,i) in old for i in first) or not all(
                        (r:=current.get(('off',pid,i))) and not r.get('error') for i in tail):
                    continue
                data[pid]=[vote(p,[old[pid,i] for i in first]+[current['off',pid,i]['choice'] for i in tail])]
        hit,n,valid,gap,dead,dist=decision_stats(panel,data)
        def val(x):
            return '—' if x is None else f'{x:.2f}'
        pct=f'{dead*100:.2f}%' if dead is not None else '—'
        print(f'| {title} | {valid}/{n}（{planned}） | {hit}/{n}'+(f'（{100*hit/n:.1f}%）' if n else '')+
              f' | {val(gap)}；{dist} | {pct} |')
    print('\n九票沿用原样本的前五个种子，再补同温度的 5–8 号种子。并列取可见候选顺序最靠前的，格式错误弃权。')
    print('\n| 档位 | 离线候选数 | 思考 token 七数 | 零思考／可计 | 截断／已响应 |')
    print('| --- | --- | --- | ---: | ---: |')
    for mode in MODES:
        for label,fn in (('2–3',lambda n: n<=3),('≥4',lambda n: n>=4)):
            r=[x for p in panel if fn(len(p['order'])) for i in range(3)
               if (x:=current.get((mode,p['id'],i))) is not None and 'error' not in x]
            known=[n for x in r if (n:=token(x)) is not None]
            print(f'| {mode} | {label} | {series(known)} | {known.count(0)}/{len(known)} | '
                  f'{sum(x.get("finish")=="length" for x in r)}/{len(r)} |')


def completed_rounds(rows):
    req=[r for r in rows if r['type']=='request']
    if not req:
        return 0
    return len({r['segment'] for r in req})-1+int(rows[-1]['stop']=='战斗结束')


def battle_tables(arms):
    print('统计同一批 35 入场 × 世界种子 913、914；计划每档 70 场。分母为房型计划数。掉血为玩家被敌方打掉的 HP，未完计到停止点；接口失败不算战绩。')
    print('\n| 房型 | 策略 | 胜／亡／未完 | 接口失败 | 已落盘／计划 | 敌方掉血七数 |')
    print('| --- | --- | --- | ---: | ---: | --- |')
    for room,title in ROOMS.items():
        n=30 if room=='monster' else 20
        for arm,source in arms.items():
            cohort=[r for r in source.values() if r[0]['room']==room]
            win,death,unfinished,error=counts([measure(r) for r in cohort])
            losses=[r[-1].get('enemy_loss',0) for r in cohort if r[-1]['stop'] not in {'接口失败','模型请求失败'}]
            print(f'| {title} | {arm} | {win}／{death}／{unfinished} | {error} | {len(cohort)}/{n} | {series(losses)} |')


def conclusions(arms):
    print('### 三个问题\n')
    print('1. **多想有没有用（按房型）**：以下只数已落盘的同入场配对。每格为仅开启胜／仅关闭胜（配对数）。')
    print('\n| 档位 | 普通 | 精英 | 首领 |\n| --- | --- | --- | --- |')
    for mode in MODES[1:]:
        cells=[]
        for room in ROOMS:
            a,b=({k:r for k,r in arms[m].items() if r[0]['room']==room} for m in (mode,'off'))
            n,i,j,_=mcnemar(a,b)
            cells.append(f'{i}／{j}（{n}）' if n else '待跑完')
        print(f'| {mode} | '+ ' | '.join(cells)+' |')
    print('\n2. **代价**：下表报告请求延迟 P50/P95 与每槽小时完成回合数，含思考输出与截断。')
    print('3. **会不会自己分配思考量**：按档位列零思考和开场攻击分层；这些是代理分层，不能把局面差异归因为模型主动选择。')


def request_tables(arms):
    print('\n### 延迟、吞吐与思考分配\n')
    print('思考量取服务报告、实际 token ID 或本地 tokenizer 重分词，缺失不算零。七数依次最小/P10/P25/P50/P75/P90/最大。'
          '每小时完成回合按各场实际耗时相加再换算单个并发槽位，包含同机客户端和服务等待时间；各档共用混合负载，不外推独占吞吐。')
    print('\n| 档位 | 合法／请求 | 截断／请求 | 每回合请求 | 出牌张数／调用 | 查看／百科 | 输出 token | 思考 token 七数 | 零思考／可计 | 延迟 P50/P95 秒 | 完成回合／槽·小时 |')
    print('| --- | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | --- | ---: |')
    by_room_arms={f'{mode}／{label}':{k:r for k,r in source.items() if r[0]['room']==room}
                  for mode,source in arms.items() for room,label in ROOMS.items()}
    slices={}
    for mode,source in (arms | by_room_arms).items():
        req=[r for rows in source.values() for r in rows if r['type']=='request']
        if not req:
            continue
        done=[measure(r) for r in source.values()]
        def sums(field, cohort=done):
            return sum(r[field] for r in cohort)
        turns=[x for r in done if isinstance(g:=r['turns'],list) for x in g]
        output=sum(g[1] for r in done if isinstance(g:=r['tokens'],list))
        lat=[x['ns']['model_io']/1e9 for x in req if x.get('ns',{}).get('model_io') is not None]
        known=[v for x in req if (v:=token(x)) is not None]
        rounds=sum(completed_rounds(x) for x in source.values())
        wall=sums('seconds')
        print(f'| {mode} | {sums("legal")}/{len(req)} | {sum(x.get("finish_reason")=="length" for x in req)}/{len(req)} | '
              f'{series(turns)} | {sums("played")/max(sums("play_calls"),1):.2f} | '
              f'{sums("query")}／{sums("knowledge")} | {output} | {series(known)} | '
              f'{known.count(0)}/{len(known)} | {quant(lat,.5) or 0:.2f}/{quant(lat,.95) or 0:.2f} | {rounds*3600/max(wall,1):.1f} |')
        errors=Counter()
        by_room=defaultdict(list)
        for rows in source.values():
            for x in rows:
                if x['type']!='request':
                    continue
                status=x['stop']
                if status=='下一项不合法':
                    key=x.get('protocol_error') or next((s.split('：',1)[-1] for s in x.get('return','').splitlines()
                                                         if s.startswith('停在: ')),'参数非法')
                    key=re.sub(r'第\d+项|\d+','N',key)
                    errors[key]+=1
                elif status=='模型请求失败':
                    errors[x.get('model_error') or status]+=1
                if (t:=token(x)) is not None:
                    label=ROOMS[rows[0]['room']]
                    by_room[label].append(t)
                    page=x.get('messages',[{},{}])[1].get('content','')
                    enemy=re.search(r'敌方攻击合计:\s*(\d+)',page)
                    if enemy:
                        by_room['开场攻击合计≥15' if int(enemy[1])>=15 else '开场攻击合计<15'].append(t)
        slices[mode]=(by_room if mode in arms else {},errors,
                      Counter(x.get('wire',{}).get('reasoning_count_source','服务／未记来源') for x in req))
    print('\n| 档位 | 请求切片 | 计数 | 思考 token 七数 | 零思考／可计 |\n| --- | --- | ---: | --- | ---: |')
    for mode,(groups,_,_) in slices.items():
        for label,g in groups.items():
            print(f'| {mode} | {label} | {len(g)} | {series(g)} | {g.count(0)}/{len(g)} |')
    print('\n开场攻击合计是事前可见难度代理，同一回合各请求沿用开场值；它不等于因果难度。')
    for mode,(_,errors,sources) in slices.items():
        print(f'- {mode}：计数来源 {dict(sources)}；非法调用与接口错误 {dict(errors)}。')


def examples(arms):
    """只比较开场逐字相同的回合，拒绝把较晚的不同手牌当成同一道题。"""
    picks=defaultdict(list)
    errors=Counter()
    seen=defaultdict(set)
    def turns(rows):
        requests=[r for r in rows if r['type']=='request']
        return [list(grp) for _,grp in groupby(requests,key=lambda x:x['segment'])]
    def done(rows):
        return bool(rows and rows[-1]['stop'].startswith(('新回合开始','战斗结束')))
    def invalid(x):
        return x['stop']=='下一项不合法'
    for mode in ('low','medium','xhigh'):
        for rounds in arms[mode].values():
            for r in rounds:
                if r['type']!='request' or not invalid(r) or not r.get('reasoning_summary'):
                    continue
                stop=next((line for line in r.get('return','').splitlines() if line.startswith('停在: ')),'')
                for word,kind in [('能量','能量不足'),('牌号','牌号不合法'),('目标','目标不合法或漏写'),
                                  ('选项','选项不合法'),('工具名称或参数','工具名或参数不符合定义')]:
                    if word in stop:
                        errors[kind]+=1
                        break
        for k in sorted(arms[mode].keys()&arms['off'].keys()):
            left,right=map(turns,(arms['off'][k],arms[mode][k]))
            for a,b in zip(left,right,strict=False):
                if a[0]['messages'][1]['content']!=b[0]['messages'][1]['content']:
                    continue
                thoughts=[(r,s) for r in b for s in (r.get('reasoning_summary') or []) if s]
                if not thoughts:
                    continue
                if any(map(invalid,a)) and not any(map(invalid,b)) and done(b):
                    title='开启后改为合法且结算'
                elif any(map(invalid,b)):
                    title='开启后仍有非法调用' if any(map(invalid,a)) else '开启后出现非法调用'
                else:
                    continue
                if title=='开启后出现非法调用':
                    continue
                mark=(k,b[0]['segment'])
                if mark in seen[title]:
                    continue
                seen[title].add(mark)
                selected=next(((r,s) for r,s in thoughts if invalid(r)),thoughts[0])
                picks[title].append((k,mode,a,b,selected))
    print('\n### 思考原文对照\n')
    print('「改对」只指同开场下关闭档出现非法调用、开启档未见非法且完成回合；「仍错」指两档均出现非法调用。'
          '只配对相同开场。前三类按有思考原文的请求最终收到的工具拒绝归类；没有工具拒绝的意图误读不计。')
    print('\n思考后调用的可归类错误（前 3 项）：'+('；'.join(f'{k} {n} 次' for k,n in errors.most_common(3)) or '暂无')+'。')
    for title in ('开启后改为合法且结算','开启后仍有非法调用'):
        g=picks[title]
        print(f'\n#### {title}：展示 {min(10,len(g))}/{len(g)} 个可配对回合')
        for k,mode,a,b,(req,text) in g[:10]:
            loss=sum(l.get('enemy_loss',0) for r in b for l in r.get('ledger',()))
            print(f'- `{k}` · `{mode}` · {b[0]["round"]}；摘录请求 {req["number"]}，'
                  f'发出 `{req.get("call")}`，停点「{req["stop"]}」；'
                  f'开启档回合末停点「{b[-1]["stop"]}」，敌方造成 {loss} 点掉血；'
                  f'关闭／开启非法调用 {sum(map(invalid,a))}／{sum(map(invalid,b))}。')
            excerpt='\n'.join(line.rstrip() for line in text[:420].splitlines())
            print('\n````text\n'+excerpt+'\n````')


def audit(root, arms):
    panel={p['id'] for p in read_trace(POINTS) if 'error' not in p}
    expected=set(traces(R5/'reference/off/mcts'))
    assert len(expected)==70 and len(panel)==315
    complete=True
    for mode,rows in arms.items():
        r={k for k,rows in rows.items() if rows[-1]['type']=='result' and rows[-1]['stop']!='模型请求失败'}
        want={(pid,i) for pid in panel for i in (range(3) if mode!='off' else (0,1,2,5,6,7,8))}
        found=set()
        for path in (root/'points'/mode).glob('*.jsonl'):
            point=read_trace(path)[0]
            if point.get('error') is None:
                found.add((point['id'],point['rep']))
        complete &= r==expected and found==want
        print(f'{mode}: 有效战斗 {len(r&expected)}/{len(expected)}，已响应单选 {len(found&want)}/{len(want)}')
    key=root/'server' / '.key'
    if key.exists():
        secret=key.read_bytes().strip()
        for f in root.rglob('*'):
            if secret and f.suffix in {'.jsonl','.partial','.stdout','.md'} and f.is_file() and secret in f.read_bytes():
                raise RuntimeError('产物密钥检查失败')
        print('产物密钥检查通过')
    return 0 if complete else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    arms={m:traces(args.root/'battles'/m) for m in MODES}
    if args.audit:
        raise SystemExit(audit(args.root,arms))
    against={'诚实 MCTS':traces(R5/'reference/off/mcts'),'gpt-6.2-sol':traces(EXTERNAL)}
    print('## 27B 的推理时加算力\n')
    coverage= '，'.join(f'{m} {len(arms[m])}/70' for m in MODES)
    print(f'战斗轨迹进度：{coverage}。中途快照优先收到耗时较短的场次，完整配对后再判断提升。'
          '模型卡与本机模板支持 `low`、`medium`、`xhigh`，关闭档用 `enable_thinking=false`。'
          '固定模型、中文原生工具、system、温度 0.2、top_p 0.95、30 次单回合上限；'
          '战斗上限 12,288 输出 token、单选上限 8,192。只改思考模板，思考原文仅入日志，不回传。')
    print('\nQwen 服务为 vLLM 0.25.1，BF16、双卡张量并行，3 个副本；每副本最多 32 场并行战斗、24 条单选同跑。'
          '实际推理量由模型决定，模板档位不是硬 token 预算。服务文档见 `runtime/qwen27b/ENDPOINT.md`。'
          '首轮客户端超时 420 秒；接口失败不算战绩，补跑放宽到 1,800 秒。')
    conclusions(arms)
    battle_tables(arms|against)
    for mode in MODES[1:]:
        n,a,b,pvalue=mcnemar(arms[mode],arms['off'])
        if n:
            print(f'\n- `{mode}` 对 `off`：{n} 个有效同入场同种子配对，仅开启胜／仅关闭胜 {a}／{b}，精确 McNemar p={pvalue:.3g}。')
    request_tables(arms | {'gpt-6.2-sol':against['gpt-6.2-sol']})
    print('\nMCTS 直接执行动作，没有模型请求、出牌批量调用或思考 token，因而不进入请求代价表。GPT 的服务及并发配置不同，延迟和吞吐仅供观察。')
    points_table(args.root)
    examples(arms)
    print('\n原始轨迹：`outputs/combat-tools/thinking/battles/`；离线回答：`outputs/combat-tools/thinking/points/`。'
          '思考原文保存在 `reasoning_summary`，其值为本地模型输出，不是外部服务摘要。浏览页沿用 `harness.trace_reader`。')


if __name__=='__main__':
    main()
