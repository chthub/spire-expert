"""将已完成的测速窗口、服务计数器和分叉账本汇总为 Markdown。"""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def quant(values, frac):
    xs = sorted(values)
    return xs[max(0, ceil(len(xs)*frac)-1)] if xs else None


def avg(values):
    xs = list(values)
    return mean(xs) if xs else None


def fmt(value, ndigits=2):
    return '—' if value is None else f'{value:.{ndigits}f}'


def delta(meta, key):
    return sum(v.get(key, 0)-meta['start'].get(k, {}).get(key, 0) for k, v in meta['end'].items())


def srv_mean(meta, key):
    n = delta(meta, key+'_count')
    return delta(meta, key+'_sum')/n if n else None


def stats(folder):
    m = json.loads((folder/'meta.json').read_text())
    events = rows(folder/'events.jsonl')
    req = [r for r in events if r['type']=='request' and not r['error']]
    battle = [r for r in events if r['type']=='battle']
    terminal = [r for r in battle if r['terminal']]
    lat = [r['ns']['model_io']/1e9 for r in req]
    rounds = sum(r['stop'].startswith(('新回合开始','战斗结束')) for r in req)+sum(
        r['type']=='teacher_round' for r in events)
    secs = m['seconds']
    gpu = [x for sample in m['gpu'] for x in sample]
    queries = delta(m, 'prefix_cache_queries_total')
    hits = delta(m, 'prefix_cache_hits_total')
    queue = srv_mean(m, 'request_queue_time_seconds')
    delay = srv_mean(m, 'e2e_request_latency_seconds')
    compute = srv_mean(m, 'request_inference_time_seconds')
    if compute is None:
        pre, dec = (srv_mean(m, k) for k in ('request_prefill_time_seconds','request_decode_time_seconds'))
        if pre is not None and dec is not None:
            compute = pre+dec
    if compute is None and queue is not None and delay is not None:
        compute = delay-queue
    return m | {'label':folder.name,'req':len(req),'api_error':sum(r['type']=='request' and bool(r['error']) for r in events),
                'worker_error':sum(r['type']=='worker_error' for r in events),'rounds':rounds,'battle':len(battle),
                'terminal':len(terminal),'full':sum(r['full'] for r in battle), 'tps_in': sum(r['prompt'] for r in req)/secs,
                'tps_out':sum(r['output'] for r in req)/secs,'p50':quant(lat,.5),'p95':quant(lat,.95),
                'min_latency':quant(lat,0),'max_latency':quant(lat,1),'latency_mean':avg(lat),
                'gpu_mean':avg(x[1] for x in gpu),'gpu_peak':max((x[2] for x in gpu),default=None),
                'sim_ms':avg(r['ns']['simulator']/1e6 for r in req),'render_ms':avg(r['ns']['render']/1e6 for r in req),
                'glue_ms':avg(r['ns']['glue']/1e6 for r in req),'hits':hits,'queries':queries,
                'queue':queue,'compute':compute, 'server_e2e':delay,'stop_counts':dict(Counter(r['stop'] for r in battle)),
                'settled_wall': [r['wall'] for r in battle if r['full']], 'server_finishes':delta(m,'request_success_total')}


def workload(root, group):
    traces = [rows(f) for f in sorted((root/'off'/group).glob('*.jsonl'))]
    by_round, suffix, complete = [], [], []
    requests = 0
    tokens = Counter()
    for trace in traces:
        ending = trace[-1]
        turns = {}
        for r in trace[1:-1]:
            if r['type'] != 'request' or r.get('model_error'):
                continue
            u = r.get('usage') or {}
            entry = turns.setdefault(r['segment'], [0,0,0])
            add = [1,u.get('prompt_tokens',0),u.get('completion_tokens',0)]
            for i in range(3):
                entry[i] += add[i]
            tokens.update({'in': add[1],'out': add[2]})
            requests += 1
        if ending['terminal']:
            complete.append(ending)
            for j in range(len(turns)):
                suffix.append([sum(row[k] for row in list(turns.values())[j:]) for k in range(3)])
        by_round.extend(turns.values())
    return {'n':len(traces),'completed':len(complete),'rounds_per_battle':len(by_round)/len(traces),
            'req_per_round':requests/len(by_round),'input_per_round':tokens['in']/len(by_round),
            'output_per_round':tokens['out']/len(by_round),'rounds_per_terminal':avg(r['rounds'] for r in complete),
            'suffix':[avg(r[k] for r in suffix) for k in range(3)],'suffix_n':len(suffix)}


def write_report(records, knowledge, branches):
    print('## RL 采样吞吐\n')
    print('测的是固定入场的真实工具战斗；同一池 35 个 A10 入场 × 2 个世界种子。各档一段固定墙钟，窗口内完成的回合、战斗与请求计数，允许切到窗口前已起步的战斗；窗口末的在途请求不计。战斗「停止」含到终局或到预算；「终局」只含胜／负。计入回合从收到「新回合开始」或「战斗结束」时结算；耗尽请求预算的未完回合不计。\n')
    print('每个工人进程独占环境，客户端每组限制 24 个逻辑 CPU，服务每副本限制 12 个 CPU；同机其他任务仍在。统一原生工具协议、关闭思考、温度 0.2、top_p 0.95、输出上限 768 token；不记录传输密钥。并发是工人数，实际在途请求随每局的渲染和模拟波动。\n')
    print('### 实测\n\n| 档位 | 秒 | 回合/s | 停止/s | 终局/s | 请求/s | 入／出 token/s | 请求延迟 P50／P95 秒 | GPU 平均忙度／峰值 MiB | 客户端／服务 CPU 核当量 | 请求错误／工人错误 |\n| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |')
    for r in records:
        span = r['seconds']
        gpu = '—' if r['gpu_mean'] is None else f'{fmt(r["gpu_mean"],0)}%／{fmt(r["gpu_peak"],0)}'
        print(f'| `{r["label"]}` | {span} | {r["rounds"]/span:.3f} | {r["battle"]/span:.3f} | {r["terminal"]/span:.3f} | {r["req"]/span:.3f} | {r["tps_in"]:.0f}／{r["tps_out"]:.0f} | {fmt(r["p50"])}／{fmt(r["p95"])} | {gpu} | {r["client_cores"]:.2f}／{r["server_cores"]:.2f} | {r["api_error"]}／{r["worker_error"]} |')
    print('\n### 请求耗时与缓存\n\nGPU 忙度按卡与采样点平均，详见原始 `meta.json`。模型推理和排队是 vLLM 服务完成请求直方图的窗口差分均值；与客户端完结窗口边界不同，不能把各列直接相加。模拟器、渲染、执行胶水是每次已完成回复的客户端均值。`cold32` 每请求用唯一 `cache_salt`，保持引擎配置不变、隔离跨请求缓存；不测关闭缓存代码路径。命中是服务端统计的 token 比例，含稳定前缀和回合内对话复用。\n')
    print('| 档位 | 模型推理／排队秒 | 模拟器／渲染／胶水 ms | 服务端缓存命中 token | 客户端延迟最短／最长秒 |\n| --- | --- | --- | --- | --- |')
    for r in records:
        if not r['model']:
            continue
        print(f'| `{r["label"]}` | {fmt(r["compute"],3)}／{fmt(r["queue"],3)} | {fmt(r["sim_ms"],3)}／{fmt(r["render_ms"],3)}／{fmt(r["glue_ms"],3)} | {r["hits"]:.0f}/{r["queries"]:.0f} | {fmt(r["min_latency"],3)}／{fmt(r["max_latency"],3)} |')
    indexed = {r['label']:r for r in records}
    print('\n### 瓶颈核对\n')
    for label, warm, cold, lora in [('4B','4b-c32','4b-ccold32','4b-clora32'),
                                    ('27B 双卡','27b-b-warm32','27b-b-ccold32','27b-b-clora32')]:
        if warm not in indexed or cold not in indexed or lora not in indexed:
            continue
        b0, b1, b2 = (indexed[k] for k in (warm,cold,lora))
        rate = [r['req']/r['seconds'] for r in (b0,b1,b2)]
        ratio = rate[0]/rate[1] if rate[1] else None
        print(f'- {label} 同一服务 C32：缓存命中 {fmt(100*b0["hits"]/b0["queries"] if b0["queries"] else None,1)}% '
              f'（{b0["hits"]:.0f}/{b0["queries"]:.0f} token），隔离跨请求复用 {b1["hits"]:.0f}/{b1["queries"]:.0f}；'
              f'请求/s {rate[0]:.2f}／{rate[1]:.2f}（{fmt(ratio)} 倍）。LoRA 为 {rate[2]:.2f} 请求/s、'
              f'{b2["rounds"]/b2["seconds"]:.3f} 完成回合/s；底座为 {b0["rounds"]/b0["seconds"]:.3f} 完成回合/s。'
              'LoRA 的输出长度、有效动作与中止方式同时变化，这行测端到端负载，不单独估算 adapter 算子耗时。')
    for label,key in [('4B','4b-c128'),('27B 双卡','27b-b-c128'),('27B 四卡','27b-2rep-c128')]:
        if r := indexed.get(key):
            print(f'- {label} C128：服务推理／排队均值 {fmt(r["compute"])}／{fmt(r["queue"])} 秒，'
                  f'模拟器＋渲染＋胶水 {fmt(sum(r[k] or 0 for k in ("sim_ms","render_ms","glue_ms")))} ms/请求，'
                  f'客户端 {r["client_cores"]:.2f} 核当量。')
    print('\n### RL 时间预算\n\n每小时为持续满载 3600 秒的外推；不含训练、写全量轨迹、更新权重、机器争用变化与启动。终局数直接用窗口速率，回合数使用完成回合速率；报告时可用于有终局奖励的回合数还取决于保留和筛选。GPU6 实测时被占用；实测空闲项目卡为 6 张（0–4、7），7 张是 GPU6 空闲后的情景。多卡优先用实测多副本；其他行按同配方副本线性外推。\n')
    print('| 模型与配置 | 终局战斗/h | 全部停止/h | 完成回合/h | 1 万回合 h | 10 万回合 h | 100 万回合 h |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
    by = {r['label']:r for r in records}
    def best(pred):
        return max((r for k,r in by.items() if pred(k) and r['rounds']), key=lambda r:r['rounds']/r['seconds'], default=None)
    def estimate(title, r, copies):
        if r is None:
            return
        mult=3600*copies/r['seconds']
        turns=r['rounds']*mult
        print(f'| {title} `{r["label"]}` ×{copies:g} | {r["terminal"]*mult:.0f} | {r["battle"]*mult:.0f} | {turns:.0f} | {10000/turns:.2f} | {100000/turns:.2f} | {1000000/turns:.2f} |')
    a = best(lambda k:k.startswith('4b-c') and k[len('4b-c'):].isdigit())
    b = best(lambda k:k.startswith('27b-tp1-c'))
    tp2 = best(lambda k:k.startswith(('27b-c','27b-b-c')) and k.rsplit('-c',1)[-1].isdigit())
    multi = best(lambda k:k.startswith('27b-2rep-'))
    for title,r,n in [('4B 单卡',a,1),('4B 六卡',a,6),('4B 七卡',a,7),('27B 单卡',b,1),
                      ('27B 六卡单卡副本',b,6),('27B 七卡单卡副本',b,7),('27B 双卡',tp2,1),
                      ('27B 四卡实测',multi,1),('27B 六卡双卡副本',multi,1.5)]:
        estimate(title,r,n)
    if b is None and '27b-c32' in by:
        # 历史同并发、同请求集的单卡／双卡比，仅作无本轮单卡点时的估算。
        print('\n27B 单卡若未产出本轮窗口，使用 [历史同并发 32 的单卡／双卡比 0.342/0.553]'
              '(../runtime/qwen27b/ENDPOINT.md#单卡双卡同并发32对照) 校准 `27b-c32`。'
              '历史负载为 Rust 阅读，非战斗；这一折算仅用于预算范围。\n')
        print('| 27B 单卡估算 | 终局战斗/h | 全部停止/h | 完成回合/h | 1 万回合 h | 10 万回合 h | 100 万回合 h |'
              '\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
        for n in (1,6,7):
            estimate(f'27B {n} 卡，单卡负载换算',by['27b-c32'],n*.342/.553)
    if multi and b:
        combo={k:multi[k]/multi['seconds']*1.5+b[k]/b['seconds'] for k in ('terminal','battle','rounds')}
        turns=combo['rounds']*3600
        print(f'| 27B 七卡，三双卡＋一单卡 | {combo["terminal"]*3600:.0f} | {combo["battle"]*3600:.0f} | {turns:.0f} | {10000/turns:.2f} | {100000/turns:.2f} | {1000000/turns:.2f} |')
    print('\n按完整前测轨迹交叉核算：`每小时请求 ÷ 每回合请求 = 开场回合/h`，再除以每场平均开场回合得 `全部停止/h`。该口径包含最后一个未打完的回合，不能代替上表的完成回合或胜负结算。')
    for group, r in [('4b-base',a),('27b-base',b or tp2)]:
        if r and r['req']:
            k=knowledge[group]
            turns=r['req']*3600/r['seconds']/k['req_per_round']
            fights=turns/k['rounds_per_battle']
            terminal=fights*k['completed']/k['n']
            print(f'- {group} `{r["label"]}`：{turns:.0f} 开场回合/h、{fights:.0f} 全部停止/h；'
                  f'若仍有 {k["completed"]}/{k["n"]} 到终局，约 {terminal:.0f} 终局战斗/h。')
    teacher = best(lambda k:k.startswith('teacher-'))
    if teacher:
        print(f'\n同样 24 逻辑 CPU，最快 MCTS 档 `{teacher["label"]}`：{teacher["terminal"]*3600/teacher["seconds"]:.0f} 终局战斗/h，{teacher["rounds"]*3600/teacher["seconds"]:.0f} 回合/h；每步 1000 次，`beliefdraw`，旋钮与前节一致。')
    print('\n### 每个训练样本：同回合分四条续打\n\n以下一份样本指一个回合开场的 4 条续打。模型成本由该模型原生关闭思考组的终局轨迹估算：对所有可用开场等权统计剩余请求与 token，乘 4。分叉实测老师用种子 0–3；每模型抽 12 个真实回合开场，从回放验证过的同一模拟器局面克隆，每条续打到终局。模型估算只含成功到终局的来源战斗；失败重采样和取得锚点的开销另计。服务摊销秒为 `4 × 后续请求数 ÷ 高并发请求/s`，双卡服务的 GPU·秒需再乘 2。\n')
    print('| 底座 | 终局来源／入场 | 每场开场回合 | 每回合请求 | 每回合输入／输出 token | K=4 请求 | K=4 入／出 token | 模型摊销秒／样本 | 老师分叉到终局 | MCTS 核·秒／样本（均值；最小/P50/P95/最大） |\n| --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- |')
    for group, rate in [('4b-base',a),('27b-base',tp2 or b)]:
        k=knowledge[group]
        sample=[r for r in branches if r['group']==group]
        n=sum(len(r['branches']) for r in sample)
        c=sum(x['terminal'] for r in sample for x in r['branches'])
        t=[sum(x['cpu'] for x in r['branches']) for r in sample]
        suffix = k['suffix']
        amortized = suffix[0]*4*rate['seconds']/rate['req'] if rate and rate['req'] else None
        print(f'| {group} | {k["completed"]}/{k["n"]} | {k["rounds_per_battle"]:.2f} | {k["req_per_round"]:.2f} | {k["input_per_round"]:.0f}／{k["output_per_round"]:.0f} | {suffix[0]*4:.1f} | {suffix[1]*4:.0f}／{suffix[2]*4:.0f} | {fmt(amortized,2)} | {c}/{n} | {fmt(avg(t))}；{fmt(quant(t,0))}／{fmt(quant(t,.5))}／{fmt(quant(t,.95))}／{fmt(quant(t,1))} |')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    records=[stats(path.parent) for path in sorted(args.root.glob('*/meta.json'))]
    knowledge={g:workload(args.root.parent/'r5',g) for g in ('4b-base','27b-base')}
    branches=rows(args.root/'branches.jsonl')
    write_report(records,knowledge,branches)


if __name__=='__main__':
    main()
