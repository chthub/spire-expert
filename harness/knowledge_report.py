"""汇总第五轮知识训练的逐场战斗轨迹，保留各格实际分母。"""
import argparse
import csv
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from harness.compare_knowledge import ARMS, QUOTAS
from harness.run_combat import read_trace

NAMES = {'4b-base': '4B 底座', '4b-r5': '4B 第五轮', '27b-base': '27B 底座', '27b-r5': '27B 第五轮',
         'mcts': '诚实 MCTS', 'random': '均匀随机'}
CHARACTERS = {'Ironclad': '铁甲战士', 'Silent': '静默猎手', 'Defect': '故障机器人',
              'Regent': '储君', 'Necrobinder': '亡灵契约师'}
ROOMS = {'monster': '普通', 'elite': '精英', 'boss': '首领'}


def summarize(path):
    rows = read_trace(path)
    h, r = rows[0], rows[-1]
    req = [x for x in rows if x['type'] == 'request' and 'model_error' not in x]
    legal = [x for x in req if x['stop'] != '下一项不合法']
    calls = Counter(x['call'][0] for x in legal if x.get('call'))
    plays = [x for x in req if x.get('call') and x['call'][0] == '出牌']
    usage = Counter()
    for x in req:
        usage.update({k:v for k,v in (x['usage'] or {}).items() if type(v) is int})
    values = {'terminal': r['terminal'], 'victory': r['outcome'] == 'win', 'death': r['outcome'] == 'loss',
                  'zero': not any(r.get(k,0) for k in ('enemy_loss','self_loss','unattributed_loss')),
                  'enemy': r.get('enemy_loss',0), 'self_loss': r.get('self_loss',0), 'heal': r.get('positive_unlogged_delta',0),
                  'hp': r['hp_change'], 'elapsed': r['wall_ns']/1e9, 'requests': len(req), 'legal': len(legal),
                  'format': sum(x.get('call') is None for x in req), 'first_format': bool(req and req[0].get('call') is None),
                  'truncations': sum(x['finish_reason']=='length' for x in req),
                  'inspect': calls['查看'], 'encyclopedia': calls['百科'], 'played': sum(k[0]=='play' for x in plays for k in x['applied']),
                  'play_calls': len(plays), 'prompt': usage['prompt_tokens'], 'output': usage['completion_tokens']}
    base = {k:h[k] for k in ('arm','mode','entry','world_seed','character','room')}
    turns = list(Counter(x['segment'] for x in req).values())
    return base | values | {'stop': r['stop'], 'turns': turns}, req


def spread(xs):
    vals = sorted(xs)
    if not vals:
        return '—'
    def q(p):
        return vals[ceil(len(vals)*p)-1]
    return '/'.join(f'{v:.4g}' for v in (vals[0],q(.1),q(.25),median(vals),q(.75),q(.9),vals[-1]))


def totals(rows, *keys):
    out = [sum(r[k] for r in rows) for k in keys]
    return out[0] if len(out)==1 else out


def ratio(n, d):
    return f'{n}/{d}' if d else '—'


def error(x):
    if x['stop'] != '下一项不合法':
        return None, ''
    line = next((s.removeprefix('停在: ') for s in x.get('return','').splitlines() if s.startswith('停在: ')), '')
    if x['finish_reason'] == 'length':
        return '输出截断', line
    if x.get('call') is None:
        return '无单个完整工具调用', line
    for match, name in [('需要指定目标','漏写目标'), ('目标当前不合法','目标不合法'), ('指定目标时','目标参数格式'),
                         ('能量不足','能量不足'), ('辉星不足','辉星不足'), ('牌号','牌号不合法'),
                         ('当前须先选择','待选时调用其他动作'), ('选项号','选项号不存在'),
                         ('选择数量或组合','选择数量或组合不合法'), ('当前状态不允许','动作不可执行'),
                         ('参数不符合定义','工具名或参数不符'), ('瓶号','药水号不存在'), ('已打出','重复牌号')]:
        if match in line:
            return name, line
    return '其他非法动作', line


def render(data, errors):
    print('## 四个模型的真实战斗\n')
    print('纳入同一批 35 个进阶 10 入场，每角色普通 3、精英 2、首领 2；世界种子 913、914。每组计划 70 场。不含先前 20 场。未到终局的掉血等取停止时；未产出终局行的接口失败或未完成任务不记作败局。两种参照每步直接执行模拟器当前合法动作，不受模型回合调用上限；均匀随机包含当步可用的弃瓶与结束回合。\n')
    print('同一 system、六个中文工具定义、温度 0.2、top_p 0.95、最多输出 768 token、逐请求采样种子从 0 递增。MCTS `beliefdraw`、`c_puct=1.0,leaf_playouts=4`、每步 1,000 次、搜索种子 0。4B 为非思考版本；27B 的开启组 `reasoning_effort=low`。`off`／`on` 使用原生解析；`text` 从 Chat Completions 正文读 `<tool_call>`。27B 聊天接口在 `tool_choice=none` 下未暴露 XML，因此另测 `text-raw`：用服务端 `/tokenize` 应用同一模板，再经 `/v1/completions` 续写并解析原文。\n')
    print('基座为 `models/Qwen3-4B-Instruct-2507` 和 `models/Qwen3.8-27B`；LoRA 取 `outputs/sft/knowledge-r5-20261118/runs4b/full_s42/final` 和 `outputs/sft/knowledge-r5-20261118/runs27b/full/run/final`。第五轮使用的训练清单只列问答与实体文档，合计 145,009 行；未检出 `<tool_call>`、`tool_calls` 字段或 `tool` 角色。\n')
    print('### 总览\n\n| 协议 | 执行者 | 已记录／计划 | 终局 | 胜利 | 合法调用／响应 | 无完整调用／响应 | 首请求无完整调用 | 截断／响应 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |')
    cohorts = defaultdict(list)
    for r in data:
        cohorts[r['mode'],r['arm']].append(r)
    for (mode, arm), g in sorted(cohorts.items()):
        n=len(g)
        term,won,legal,total,bad,first,trunc=totals(g,'terminal','victory','legal','requests','format','first_format','truncations')
        print('| '+' | '.join(map(str,[mode,NAMES[arm],ratio(n,70),ratio(term,n),ratio(won,n),ratio(legal,total),
                                        ratio(bad,total),ratio(first,n) if total else '—',ratio(trunc,total)]))+' |')
    print('\n### 分角色、房型\n\n比例均为分子／本格实际样本数。敌方造成掉血、每回合调用数及场耗时为最小/P10/P25/中位/P75/P90/最大。回血列为逐动作未单列的正生命差额，可能含生命上限变化。出牌张数分母包括被拒绝的出牌请求。查询次数为合法调用。')
    for (mode,arm), g in sorted(cohorts.items()):
        print(f'\n#### {NAMES[arm]} · {mode}\n')
        print('| 角色／房型 | 终局 | 胜利 | 敌方掉血 | 自伤／回血差额／净变化合计 | 阵亡／零战损 | 合法调用 | 每回合调用数 | 每次出牌张数 | 查看／百科 | 输入／输出 token | 墙钟秒 |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |')
        for character, title in CHARACTERS.items():
            for room in QUOTAS:
                sub = [r for r in g if (r['character'],r['room']) == (character,room)]
                if not sub:
                    continue
                n=len(sub)
                term,won,death,zero,legal,req,played,plays=totals(sub,'terminal','victory','death','zero','legal','requests','played','play_calls')
                group = [title+'／'+ROOMS[room],ratio(term,n),ratio(won,n),spread([r['enemy'] for r in sub]),
                         '/'.join(map(str,totals(sub,'self_loss','heal','hp'))),f'{death}/{n}；{zero}/{n}',ratio(legal,req),
                         spread([i for r in sub for i in r['turns']]),f'{played/plays:.2f}（{played}/{plays}）' if plays else '—',
                         '/'.join(map(str,totals(sub,'inspect','encyclopedia'))) if req else '—',
                         '/'.join(map(str,totals(sub,'prompt','output'))) if req else '—',spread([r['elapsed'] for r in sub])]
                print('| '+' | '.join(group)+' |')
    print('\n### 知识训练前后配对\n\n先比较胜利／未终局／阵亡，其次仅在双方同胜负且均到终局时比较敌方掉血。差值＝LoRA 减底座，避免将较早中止计作战损改善。\n')
    print('| 组 | 配对数 | 变好／持平／变差 | 底座胜而 LoRA 未胜／反向 | 同胜负终局配对 | 掉血变少／持平／变多 | 差值分布 |\n| --- | ---: | ---: | ---: | ---: | ---: | --- |')

    def score(r):
        return int(r['victory'])-int(r['death']), -r['enemy'] if r['terminal'] else 0
    for mode in ('off','on','text','text-raw'):
        for prefix in ('4b','27b'):
            base = {(r['entry'],r['world_seed']):r for r in cohorts.get((mode,prefix+'-base'),[])}
            pairs = [(base[k],r) for r in cohorts.get((mode,prefix+'-r5'),[]) if (k:=(r['entry'],r['world_seed'])) in base]
            if not pairs:
                continue
            diffs = [b['enemy']-a['enemy'] for a,b in pairs if a['terminal'] and b['terminal'] and a['victory']==b['victory']]
            changes = Counter((score(b)>score(a))-(score(b)<score(a)) for a,b in pairs)
            print(f'| {prefix.upper()} {mode} | {len(pairs)} | {changes[1]}／{changes[0]}／{changes[-1]} | {sum(a["victory"] and not b["victory"] for a,b in pairs)}／{sum(b["victory"] and not a["victory"] for a,b in pairs)} | {len(diffs)} | {sum(d<0 for d in diffs)}／{diffs.count(0)}／{sum(d>0 for d in diffs)} | {spread(diffs)} |')
    print('\n### 各模型最常见的已观测错误\n\n以可由工具返回定位的错误分类，每条至多记一类。摘录是接口正文片段，原始调用结构及全文保存在轨迹中。')
    for (mode,arm), e in sorted(errors.items()):
        print(f'\n#### {NAMES[arm]} · {mode}\n')
        for name,n in Counter(t[0] for t in e).most_common(5):
            _,where,content,line=next(t for t in e if t[0]==name)
            print(f'- {name}：{n}/{len(e)} 条非法响应；`{where}`。返回：{line}')
            print(f'\n```text\n{content.replace("```", "")[0:220]}\n```\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args = p.parse_args()
    data, errors = [], defaultdict(list)
    for mode in ('off','on','text','text-raw'):
        for arm in ARMS:
            folder = (args.root/'reference' if arm in {'mcts','random'} else args.root) / mode / arm
            for f in sorted(folder.glob('*.jsonl')):
                row,req=summarize(f)
                if row['stop']=='模型请求失败':
                    continue
                data.append(row)
                for x in req:
                    label,line=error(x)
                    if label is None:
                        continue
                    wire=x.get('wire',{})
                    body=wire.get('response_content') or str(wire.get('native_calls',x.get('call')))
                    errors[mode,arm].append((label,f'{f.stem}#{x["number"]}',body,line))
    if not data:
        p.error('没有已完成的轨迹')
    with (args.root/'fights.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    render(data, errors)


if __name__=='__main__':
    main()
