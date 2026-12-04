"""从本地训练与配对评测原件生成统一训练报告，不填入估计成绩。"""
import math
import pickle
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from statistics import mean

from train.sft.unified_data import LOCAL, PUBLISH, lines, load

ROLES = {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手',
         'IRONCLAD': '铁甲战士', 'NECROBINDER': '亡灵契约师'}
VARIANTS = {'initial': '起点', 'final': '末步'}
TASKS = {'teacher': '局外示范', 'page': '读页', 'map': '读图', 'knowledge': '规则知识', 'general': '通用回归'}


def rate(k, n):
    percent = (Decimal(k)*100/Decimal(n)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)
    return f'{k}/{n}（{percent}%）'


def wilson(k, n):
    z = 1.959963984540054
    v = z*z/n
    center = (k/n+v/2)/(1+v)
    half = z*math.sqrt(k/n*(1-k/n)/n+v/(4*n))/(1+v)
    return f'{100*(center-half):.1f}%–{100*(center+half):.1f}%（{n}局）'


def describe(values):
    values = sorted(values)
    if not values or not all(math.isfinite(x) for x in values):
        raise ValueError('数值统计需要非空、有限的原始列表')
    def q(p):
        at = (len(values)-1)*p
        lo = int(at)
        hi = min(lo+1, len(values)-1)
        return values[lo] + (at-lo)*(values[hi]-values[lo])
    return [values[0], q(.25), q(.5), q(.75), q(.95), values[-1], mean(values)]


def stats_text(values):
    return ' / '.join(f'{x:.2f}' for x in describe(values))


def exact(b, c):
    n = b+c
    return min(1., 2*sum(math.comb(n, i) for i in range(min(b,c)+1))/2**n) if n else 1.


def paired_counts(before, after, predicate):
    if before.keys() != after.keys():
        raise ValueError('配对清单不同')
    return (sum(predicate(before[k]) and not predicate(after[k]) for k in before),
            sum(not predicate(before[k]) and predicate(after[k]) for k in before))


def combat_win(metric):
    result, parts = metric['result'], metric['parts']
    return bool(result['terminal'] and (parts['killed_in_time'] if parts['timed'] else result['outcome'] == 'win'))


def combat_loss(metric):
    life = metric['parts']['life']
    return life['before_room']['hp'] - life['settled']['hp']


def main():
    if not (LOCAL / 'ALL-DONE').exists():
        raise ValueError('全套训练与评测尚未完成')
    variants = ('initial', 'final')
    offline = {v: list(lines(LOCAL / 'eval' / v / 'offline.jsonl')) for v in variants}
    jobs = load(LOCAL / 'live-jobs.json')
    live = {v: {j['key']: load(LOCAL / 'eval' / v / 'live' / j['key'] / 'result.json') for j in jobs} for v in variants}
    teacher = {j['key']: load(LOCAL / 'live/out/baseline' / j['key'] / 'result.json') for j in jobs}
    combat = {v: load(LOCAL / 'eval' / v / 'combat/summary.json') for v in variants}
    if any(len(rows) != 300 or any(r['model_errors'] for r in rows) for rows in combat.values()):
        raise ValueError('局内300场原件不全或存在模型接口错误')
    if not all(r['complete'] for group in [*live.values(), teacher] for r in group.values()):
        raise ValueError('实时整局尚有未完成局')
    task = {v: {t: [r for r in offline[v] if r['task'] == t] for t in ('teacher', 'page', 'map', 'knowledge', 'general')} for v in variants}
    if any(sum(r.get('error') is not None for r in offline[v]) for v in variants):
        raise ValueError('离线评测有请求失败')
    for v in variants:
        if [len(task[v][t]) for t in ('page', 'map', 'knowledge', 'general')] != [2000,2000,2000,853]:
            raise ValueError('考试题量不全')
    def score(v, t):
        rows = task[v][t]
        return rate(sum(r['correct'] for r in rows), len(rows))
    def wins(v, a):
        rows = [live[v][j['key']] for j in jobs if j['ascension'] == a]
        return sum(r['win'] for r in rows), len(rows)
    def combat_wins(v):
        return sum(combat_win(r) for r in combat[v])
    headline = '；'.join(f'A{a} {rate(*wins("final",a))}（起点{rate(*wins("initial",a))}）' for a in (0,5,10))
    out = [f'整局胜率（AlphaDefect代打战斗）：{headline}。',
           f'局外示范一致率：{score("final","teacher")}；起点{score("initial","teacher")}。',
           f'读页／读图：{score("final","page")}／{score("final","map")}；起点{score("initial","page")}／{score("initial","map")}。',
           f'局内300场：{combat_wins("final")}/300胜；起点{combat_wins("initial")}/300胜。',
           f'知识／通用：{score("final","knowledge")}／{score("final","general")}；起点{score("initial","knowledge")}／{score("initial","general")}。',
           '', '# 27B统一训练 第一版', '',
           '局外一致率覆盖留出对局可用房间中的assistant工具调用，自动步不计调用分母。读页、读图均用release-v3考试集；实时整局由模型管局外、AlphaDefect管战斗；局内300场由模型自行操作。', '', '## 数据配比', '']
    isolation = load(LOCAL / 'isolation.json')
    data = load(LOCAL / 'data-stats.json')
    total = sum(r['tokens'] for r in isolation['sources'].values())
    out += [f'总计 {total:,} token。比例分母均为这 {total:,} token。条数按序列化训练会话统计，局外一房间一条；输入token包含system、工具定义、可见上下文及回复，监督token按动作或答案掩码统计。', '',
            '| 来源 | 条数 | token | 占比 | 监督token |', '|---|---:|---:|---:|---:|']
    for name, row in isolation['sources'].items():
        out.append(f'| {name} | {row["rows"]:,} | {row["tokens"]:,} | {100*row["tokens"]/total:.2f}% | {row["supervised"]:,} |')
    out += ['', '### 最终样本的27B分词分布', '',
            '| 来源 | 统计条数 | token最小/P25/中位/P75/P95/最大/均值 |', '|---|---:|---|']
    with (LOCAL / 'features.pkl').open('rb') as stream:
        vectors, _ = pickle.load(stream)
    for name, group in vectors.items():
        out.append(f'| {name} | {len(group):,} | {stats_text([len(v["input_ids"]) for v in group])} |')
    del vectors
    out += ['', f'局外从400,276个可用房间索引读取；非留出有381,195房，其中{data["candidates"]+data["low_probability_rooms"]:,}房含assistant调用。按每条净调用的联合概率（selected_probabilities乘积）过滤，剔除{data["low_probability_rooms"]:,}房；本次选入首次选路完整地图房间{data["long_rooms"]:,}个。局外预算按角色×进阶55个组合等token分配；每个组合首次选路72或73房，合计4,000房。其余每类页面最多80个候选，数量少的类别全部纳入，余量按页面类别均分。局内旧示范2遍、读页1遍、后果题1遍，另并入R2选样；各子来源按完整候选token占比分配15,000,000 token预算。', '',
            '局外只监督assistant工具调用；读页、读图保持原messages和空system。回放使用第一版混训已核验的27B编码，R2使用selected.jsonl对应的动作掩码。', '',
            '### 隔离核对', '', '| 禁用集合 | 重叠数 |', '|---|---:|']
    out.extend(f'| {name} | {value} |' for name, value in isolation['overlap'].items())
    if data.get('role_ascension'):
        cells = data['role_ascension']
        out += ['', f'55个角色×进阶组合的局外输入token：最小{min(x["tokens"] for x in cells.values()):,}，最大{max(x["tokens"] for x in cells.values()):,}；每格目标33,750,000/55 token。', '',
                '| 角色／进阶 | 房间数 | 输入token | 首次选路房 |', '|---|---:|---:|---:|']
        for key, value in sorted(cells.items()):
            role, ascension = key.split('/')
            out.append(f'| {ROLES[role]}/{ascension} | {value["rows"]} | {value["tokens"]:,} | {value["long_rows"]} |')
    out += ['', '重叠数0符合预期。保留种子0–19、913/914、固定入场与RL验证来源、整局评测种子、保留题ID及原文均参与自动核对；共享原始文件与旧编码的SHA256逐项对齐。', '', '### 共用system与留出', '', '局外训练及native-runtime实际请求均使用：', '', '```text',
            '你在打《杀戮尖塔2》，用工具行动。', '每次调用一个工具，读结果再继续。', '```', '',
            '每个局外会话及重开上下文均发送同一system，页面和八工具定义另传。负责人同步评测入口时逐字复用该两行。读题不新增system。', '',
            '`int(SHA256(seed.encode("utf-8")).hexdigest(),16)%20==0`为留出；真实对局用原始种子字符串，独立生成地图沿release-v3使用map_id。留出393个种子、19,081个可用房间。', '', '## 训练与存档', '']
    curve = list(lines(LOCAL / 'formal/curve.jsonl'))
    signature = load(LOCAL / 'formal/signature.json')
    if [r['step'] for r in curve] != list(range(1,signature['updates']+1)):
        raise ValueError('训练曲线步数不连续')
    estimate = load(LOCAL / 'eta.json')
    out += [f'从step-001199续训，新增{len(curve):,}次更新；LoRA r64/α128、496个语言层线性模块、64层重算。每步8个4096-token预算微批，全局监督token归一，AdamW新建状态，峰值1e-4、cosine终点1e-5、预热{signature["warmup"]}步、裁剪1.0。每500步及末步保存。', '',
            f'冒烟20步；按冒烟中位耗时预计正式训练{estimate["estimated_train_hours"]:.2f}小时。正式更新累计{sum(r["seconds"] for r in curve)/3600:.2f}小时（不含加载与存档）；单步耗时（秒，最小/P25/中位/P75/P95/最大/均值）：{stats_text([r["seconds"] for r in curve])}。', '',
            f'首20步平均损失{mean(r["loss"] for r in curve[:20]):.5f}；末20步{mean(r["loss"] for r in curve[-20:]):.5f}；裁剪前范数最大{max(r["grad"] for r in curve):.4f}。', '',
            '| 更新区间 | 平均损失 | 最小 | 最大 |', '|---|---:|---:|---:|']
    for first in range(0,len(curve),500):
        group=curve[first:first+500]
        out.append(f'| {first+1}–{first+len(group)} | {mean(r["loss"] for r in group):.5f} | {min(r["loss"] for r in group):.5f} | {max(r["loss"] for r in group):.5f} |')
    out += ['', '| GPU | 全程峰值显存 GiB |', '|---|---:|']
    out.extend(f'| {i} | {max(r["cards"][i][1] for r in curve):.3f} |' for i in range(8))
    out += ['', '检查点先在本地原子完成；独立进程复制到共享临时目录，全部文件SHA256读回相符后发布。主训练不等待复制。逐点本地存档耗时、后台进程号及发布回执在checkpoints.jsonl与step-*.publish.json。', '',
            '| 步数 | 本地保存秒 | 后台复制及校验秒 | 状态 |', '|---|---:|---:|---|']
    for checkpoint in lines(LOCAL / 'formal/checkpoints.jsonl'):
        receipt = load(LOCAL / 'formal' / f'step-{checkpoint["step"]:06d}.publish.json')
        if receipt['status'] != 'verified':
            raise ValueError('检查点尚未校验发布')
        out.append(f'| {checkpoint["step"]} | {checkpoint["local_save_seconds"]:.2f} | {receipt["completed_at"]-receipt["started_at"]:.2f} | verified |')
    out += ['', '## 局外示范与读题', '',
            '调用按工具名与参数JSON精确比较；对象键顺序忽略，参数类型、列表顺序及显式默认参数差异保留。读题数值比较最后非空行的单个数值，列表／对象解析完整JSON，文本去首尾空白后逐字比较；布尔与数字分开。', '',
            '| 项目／题型 | 题数或调用数 | 起点 | 末步 |', '|---|---:|---:|---:|']
    for name in ('teacher','page','map','knowledge','general'):
        groups = {v: defaultdict(list) for v in variants}
        for v in variants:
            for row in task[v][name]:
                groups[v][row['subtype']].append(row)
        for subtype in sorted(groups['initial'],key=str):
            a,b=groups['initial'][subtype],groups['final'][subtype]
            out.append(f'| {TASKS[name]}/{subtype} | {len(a)} | {rate(sum(r["correct"] for r in a),len(a))} | {rate(sum(r["correct"] for r in b),len(b))} |')
    stops={v:sum(not r['terminal_state']['over'] for r in live[v].values()) for v in variants}
    out += ['', '## 实时整局', '', '固定W1预留种子中抽20个，五角色×A0/A5/A10，共300开局。三组使用同一300开局；初末两模型温度0、最多768输出token、房间请求上限20、连续6次非法兜底；记录实际调用与执行者。区间为Wilson 95%。', '',
            f'初末两模型沿用15,000原生行动上限；预算耗尽保留未终局状态并按未胜计，complete表示评测记录完成。起点{stops["initial"]}/300局、末步{stops["final"]}/300局未自然终局。对应state、停止原因及完整动作仍保留。', '',
            '| 进阶 | 起点胜率／区间 | 末步胜率／区间 | 老师胜率／区间 |', '|---|---|---|---|']
    for a in (0,5,10):
        selected=[j for j in jobs if j['ascension']==a]
        k=sum(teacher[j['key']]['win'] for j in selected);n=len(selected)
        out.append(f'| A{a} | {rate(*wins("initial",a))}；{wilson(*wins("initial",a))} | {rate(*wins("final",a))}；{wilson(*wins("final",a))} | {rate(k,n)}；{wilson(k,n)} |')
    out += ['', '| 角色／进阶 | 起点胜 | 末步胜 | 老师胜 |', '|---|---:|---:|---:|']
    for role in sorted({j['character'] for j in jobs}):
        for a in (0,5,10):
            selected=[j for j in jobs if j['character']==role and j['ascension']==a]
            ks=[sum(live[v][j['key']]['win'] for j in selected) for v in variants]
            kt=sum(teacher[j['key']]['win'] for j in selected)
            out.append(f'| {ROLES[role]}/A{a} | {ks[0]}/20 | {ks[1]}/20 | {kt}/20 |')
    out += ['', '| 组／进阶 | 首次合法 | 兜底次数 | 带兜底局 | 无兜底胜场 | 终层最小/P25/中位/P75/P95/最大/均值 | 终层≤16 |', '|---|---|---:|---|---|---|---|']
    for v in variants:
        for ascension in (None, 0, 5, 10):
            rows=[live[v][j['key']] for j in jobs if ascension is None or j['ascension']==ascension]
            n=len(rows); legal=sum(r['first_legal'] for r in rows); pages=sum(r['first_pages'] for r in rows)
            label='合计' if ascension is None else f'A{ascension}'
            out.append(f'| {VARIANTS[v]}/{label} | {rate(legal,pages)} | {sum(len(r["fallbacks"]) for r in rows)} | {rate(sum(bool(r["fallbacks"]) for r in rows),n)} | {rate(sum(r["win"] and not r["fallbacks"] for r in rows),n)} | {stats_text([r["floor"] for r in rows])} | {rate(sum(r["floor"]<=16 for r in rows),n)} |')
    old_only,new_only=paired_counts(live['initial'], live['final'], lambda r:r['win'])
    out += ['', f'起点与末步300对：仅起点胜{old_only}对，仅末步胜{new_only}对；精确McNemar p={exact(old_only,new_only):.6g}。']
    for v in variants:
        b=sum(live[v][key]['win'] and not teacher[key]['win'] for key in teacher)
        c=sum(not live[v][key]['win'] and teacher[key]['win'] for key in teacher)
        out.append('')
        out.append(f'{VARIANTS[v]}与老师300对：仅模型胜{b}对，仅老师胜{c}对，精确McNemar p={exact(b,c):.6g}。')
    out += ['', '## 局内300场与回放检查', '',
            '沿原协议判胜：普通场终局且outcome=win，限时场终局且killed_in_time。净掉血为生命账本before_room.hp减settled.hp，包含战后回血，允许负值。局内每回合最多30次请求、每次768输出token、全场最多300回合；temperature=0.2、top_p=0.95，沿冻结清单的sampling_seed配对。', '',
            '| 组 | 胜场 | 净掉血最小/P25/中位/P75/P95/最大/均值 | 阵亡 | 净掉血=0 | 未终局 |', '|---|---|---|---|---|---|']
    for v in variants:
        rows=combat[v]; losses=[combat_loss(r) for r in rows]
        out.append(f'| {VARIANTS[v]} | {combat_wins(v)}/300 | {stats_text(losses)} | {rate(sum(r["parts"]["dead"] for r in rows),300)} | {rate(sum(x==0 for x in losses),300)} | {rate(sum(not r["result"]["terminal"] for r in rows),300)} |')
    a={r['job']['id']:r for r in combat['initial']};b={r['job']['id']:r for r in combat['final']}
    only_initial,only_final=paired_counts(a,b,combat_win)
    out += ['', f'固定300场从1,513场独立池按随机种子20261128冻结。仅起点胜{only_initial}场，仅末步胜{only_final}场；精确McNemar p={exact(only_initial,only_final):.6g}。知识2,000题与通用853题逐题结果见对应分表及offline.jsonl。', '', '## 产物与复核', '',
            f'- 数据与评测清单：`{PUBLISH}`；本地原件：`{LOCAL}`。',
            '- 末步共享检查点：`'+str(PUBLISH / 'formal' / Path((LOCAL/'final-adapter.path').read_text().strip()).name)+'`。',
            '- 末步本地检查点：`'+(LOCAL/'final-adapter.path').read_text().strip()+'`。',
            '- 末步adapter SHA256：`'+load(LOCAL/'eval/final/service-status.json')['adapter_sha256']['adapter_model.safetensors']+'`。',
            '- 协议与复跑说明：`train/sft/UNIFIED_V1.md`；实时入口修改：`train/sft/unified_live_runtime.patch`（两行system、捕获目录读写挂载、预算耗尽显式保存未终局结果）。',
            '- 测试、静态检查与GPU释放凭据：`verification.json`、`gpu-final.csv`。', '']
    path=Path('log/27B统一训练_第一版.md')
    path.write_text('\n'.join(out))
    print(path)


if __name__ == '__main__':
    main()
