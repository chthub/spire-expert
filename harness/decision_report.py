"""用冻结的续打统计评分，全量与近分菜单分别计量。"""
import argparse
import csv
from pathlib import Path

from harness.decision_sample import key
from harness.run_combat import read_trace

ARMS = ('4b-base','4b-r5','27b-base','27b-r5')
NAMES = {'4b-base':'4B 底座','4b-r5':'4B 第五轮','27b-base':'27B 底座','27b-r5':'27B 第五轮',
         'mcts':'MCTS 实选','random':'均匀随机'}
ROLE = {'Ironclad':'铁甲战士','Silent':'静默猎手','Defect':'故障机器人','Regent':'储君','Necrobinder':'亡灵契约师'}


def distribution(point, picked, full=False):
    n = len(point['actions'])
    if picked is None:
        return []
    if picked == 'random':
        return [(i,1/n) for i in range(n)]
    if picked == 'mcts':
        weights=point['weights']
        return [(i,w/sum(weights)) for i,w in enumerate(weights) if w]
    if full and picked not in point['band']:
        raise ValueError('近分菜单答案越界')
    return [(picked,1)]


def weighted_quant(xs, p):
    ordered=sorted(xs)
    if not ordered:
        return None
    limit=p*sum(w for _,w in ordered)
    sofar=0
    for v,w in ordered:
        sofar+=w
        if sofar+1e-10>=limit:
            return v
    return ordered[-1][0]


def pick_for(point, arm, phase, replicate, results):
    if arm in {'mcts','random'}:
        return distribution(point,arm), True
    if phase=='混合':
        near=point['band']
        if not near:
            return distribution(point,'mcts'), True
        if len(near)==1:
            return distribution(point,near[0]), True
        menu='full' if len(near)==len(point['actions']) else 'near'
    else:
        menu='full'
    r=results.get((point['id'],arm,menu,replicate))
    if not r or 'error' in r:
        return [],False
    return distribution(point,r['choice'],full=menu=='near'),True


def summarize(points, arm, phase, sampling, results):
    reps=range(5) if sampling=='采样' and arm in ARMS else (5,)
    total=len(points)*len(reps)
    best=applied=dead=regret=0.
    response=0
    samples=[]
    delta=0.
    for p in points:
        vals=p['truth']
        optimal=min(a['loss'] for a in vals)
        control=sum(vals[i]['loss']*w for i,w in distribution(p,'mcts'))
        for rep in reps:
            dist, ok=pick_for(p,arm,phase,rep,results)
            response+=ok
            for i,w in dist:
                item=vals[i]
                gap=max(0,item['loss']-optimal)
                applied+=w
                best+=w*(gap<1e-9)
                dead+=w*item['deaths']/item['n']
                regret+=w*gap
                delta+=w*(item['loss']-control)
                samples.append((gap,w))
    return {'points':len(points),'requests':total,'responses':response,'valid':round(applied),
            'best':best,'hit':best/total if total else None,'regret':regret/applied if applied else None,
            'death':dead/applied if applied else None,'delta':delta/applied if applied else None,
            'quantiles':[weighted_quant(samples,p) for p in (0,.1,.25,.5,.75,.9,.95,1)]}


def fmt(x):
    return '—' if x is None else f'{x:.2f}'


def render(points, results, stream):
    def out(s=''):
        print(s,file=stream)
    out('## 决策点上的模型对 MCTS\n')
    out('纳入候选诊断 150 点、补测 145 点及主工作区 `log/战斗波动分解.md` 中搜索波动最大的 20 组，共 315 点；前两批保留去药状态，分叉批保留原药栏，9 点的候选含用药。分叉批按同世界、同动作前缀分组，使用已存搜索轨迹，不为每动作重抽搜索种子；每动作 1–4 条，具体见面板，不与 32 次受控续打混作同一置信区间。')
    out('\n模型只见 harness 回合页及随机重排的合法候选，不见历史实选、搜索分、续打结果或隐藏牌序。普通点输出下一张牌、结束回合等一次动作；选牌点输出当前选项号。四模型各点五次 `temperature=0.2`（种子 0–4）和一次 `temperature=0`（种子 5），与实战相同 `top_p=0.95`、关闭思考。只接受单个范围内整数，未实际执行模型回答。')
    out('\n原始公开页和编号映射、续打真值、模型原文及 `scores.csv` 位于 `outputs/combat-tools/points/`。复现入口依次为 `harness.decision_points`、`harness.decision_sample` 和 `harness.decision_report`；模型请求只传公开页和编号，不传同目录的评分字段。')
    out('\n损血沿用候选报告的入点到终局净损血，阵亡记入点生命全损；分叉取终局前生命。显著点按原报告的配对区间＋Bonferroni 校正、下界大于 2 血；分叉批不进入显著分组。近分带以已记录且有访问的原始根 Q 最高分减 0.02，分叉按共有前缀下搜索编号最小的历史根，并限制在有真实值的两个候选内。历史数据没有齐全的调整后 Q，因此是原始分近似，不等同原生选招。')
    out('\nMCTS 在前两批取历史实选，分叉批取符合共同前缀且选中这两个候选的搜索实选频率；随机为各候选均匀概率的精确期望。混合臂在近分菜单另问；单候选直接取它，无候选沿用历史 MCTS。10 个检查点含同工具引用的多张实例，按独立候选编号照列，模型不见实例号。')
    out('\n命中含并列最优，分母是预定比较数，非法格式及缺响应计未命中；损血、阵亡与配对差只计选得出编号的回答，按点等权、同点各次等权。MCTS、随机允许小数命中；阵亡率是所选候选的续打阵亡概率的平均，不是模型实际阵亡。配对差为模型所选净损血均值减同点 MCTS 净损血均值。损血分布依次为最小/P10/P25/P50/P75/P90/P95/最大。')
    buckets = [('全部',points),('显著差距',[p for p in points if p['significant']]),
               ('近分组至少两项',[p for p in points if len(p['band'])>=2]),('用药相关',[p for p in points if p['potion']])]
    buckets.extend((f'角色：{title}',[p for p in points if p['role']==role]) for role,title in ROLE.items())
    buckets.extend((f'类型：{kind}',[p for p in points if p['kind']==kind]) for kind in
                   ('选择画面','普通出牌','生成牌选牌','熵','手持生成牌'))
    buckets.extend((f'来源：{title}',[p for p in points if p['source']==s]) for s,title in
                   [('candidate','候选诊断'),('followup','候选补测'),('variance','波动分叉')])
    saved=[]
    for phase in ('全候选','混合'):
        out(f'\n### {phase}\n')
        out('| 切片 | 执行者 | 温度组 | 有效／应答 | 最优命中／应答 | 平均多丢｜分布（血） | 阵亡率（有效） | 对 MCTS 配对差（血） |')
        out('| --- | --- | --- | ---: | ---: | --- | ---: | ---: |')
        for title, group in buckets:
            for arm in ('mcts','random',*ARMS):
                if phase=='混合' and arm not in ARMS:
                    continue
                for samp in (('采样','贪心') if arm in ARMS else ('基线',)):
                    r=summarize(group,arm,phase,samp,results)
                    if not r['requests']:
                        continue
                    saved.append({'phase':phase,'bucket':title,'arm':arm,'sample':samp,**r})
                    spread='/'.join(fmt(x) for x in r['quantiles'])
                    best=f'{r["best"]:.2f}' if abs(r['best']-round(r['best']))>1e-9 else f'{r["best"]:.0f}'
                    death=f'{100*r["death"]:.2f}%' if r['death'] is not None else '—'
                    out(f'| {title}（{len(group)}） | {NAMES[arm]} | {samp} | {r["valid"]}/{r["requests"]} | '
                        f'{best}/{r["requests"]}（{100*r["hit"]:.1f}%） | {fmt(r["regret"])}；{spread} | '
                        f'{death}（{r["valid"]}） | {fmt(r["delta"])} |')
    return saved


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    points=[p for p in read_trace(args.root/'panel.jsonl') if 'error' not in p]
    result={}
    for family in ('4b','27b'):
        for r in read_trace(args.root/f'{family}.jsonl'):
            if key(r) not in result or 'error' not in r:
                result[key(r)]=r
    with (args.root/'report.md').open('w',encoding='utf-8') as f:
        rows=render(points,result,f)
    with (args.root/'scores.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
