"""从源整局复位，复验随机回合的工具返回并生成实测数据卡。"""

from release_config import path as release_path
import argparse
import ast
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from datagen.combat_tools.build import replay
from datagen.combat_tools.collect import ASCENSIONS, CHARACTERS, init_worker, rows
from datagen.combat_tools.examples import clone
from datagen.combat_tools.v1 import PROMPT, TOOLS, fingerprint
from datagen.combat_tools.v1_review import cap_three
from harness.policies import parse_text
from harness.tools import dispatch
from scripts.combat_turn_preview import INVALID, NEW_TURN, ROOMS, TERMINAL
from train.sft.combat_tools_train import BASE, features, render, stat

TOKENIZERS = (BASE, release_path('V1_AUDIT_MODELS_QWEN3_8_27B', 'models/Qwen3.8-27B'))
ROLE_NAMES = dict(zip(CHARACTERS, ('铁甲战士', '静默猎手', '故障机器人', '储君', '亡灵契约师'), strict=True))


def calls(row):
    messages = row['messages']
    if len(messages) != 2 + 2 * row['calls'] or messages[0] != {'role': 'system', 'content': PROMPT} or row['tools'] != TOOLS:
        raise ValueError(f'{row["id"]} 对话协议不一致')
    for i in range(2, len(messages), 2):
        assistant, reply = messages[i:i+2]
        (tool,) = assistant['tool_calls']
        fn = tool['function']
        if (assistant['role'] != 'assistant' or assistant.get('content') or reply['role'] != 'tool'
                or reply['tool_call_id'] != tool['id']):
            raise ValueError(f'{row["id"]} 不是一问一答的工具消息')
        yield i, fn['name'], json.loads(fn['arguments']), reply['content']


def verify_dialogue(game, row):
    initial = game.segment
    opening = game.board.page.text(game.label(), opening=True)
    if {'role': 'user', 'content': opening} != row['messages'][1]:
        raise ValueError(f'{row["id"]} 开场页逐字节不符')
    checked = clone(game)
    n = 0
    truth = []
    seen = set()
    for n, (i, name, args, expected) in enumerate(calls(row), 1):
        if checked.terminal or checked.segment != initial:
            raise ValueError(f'{row["id"]} 第{n}次调用跨回合')
        actual, stop, applied = dispatch(checked, name, args)
        if (actual.encode() != expected.encode() or stop != row['stops'][n-1]
                or sum(key[0] == 'play' for key in applied) != row['cards'][n-1]):
            raise ValueError(f'{row["id"]} 第{n}次调用的返回、停点或实际张数不一致')
        if stop == INVALID:
            if applied:
                raise ValueError(f'{row["id"]} 注入的非法调用改变了状态')
            # 有效前缀也只留作纠错上下文。
            truth.clear()
        else:
            truth.append(i)
        if stop == '查询':
            key = (name, json.dumps(args, sort_keys=True))
            if key in seen:
                raise ValueError(f'{row["id"]} 重复查询')
            seen.add(key)
    end = row['stops'][-1]
    at_boundary = end.startswith(TERMINAL) if checked.terminal else checked.segment != initial and end == NEW_TURN
    if not at_boundary or truth != row['supervise']:
        raise ValueError(f'{row["id"]} 回合未完成或掩码范围不符')
    return n


def verify_run(job):
    path, samples = job
    fingerprint(path)
    checked = {}
    for _, game, row in replay(path, refresh=True):
        if 'opening' in row and (sample := samples.get((game.row['fight'], row['segment']))) is not None:
            checked[sample['id']] = verify_dialogue(game, sample)
    if len(checked) != len(samples):
        raise ValueError(f'{path} 未找到所有抽样回合')
    return checked


def sample_records(iterable, n, seed):
    rng = random.Random(seed)
    reservoir = []
    for i, row in enumerate(iterable):
        if i < n:
            reservoir.append(row)
        elif (pick := rng.randrange(i+1)) < n:
            reservoir[pick] = row
    return reservoir


def audit_replay(raw, dataset, workers, n=500, extra_raw=()):
    selected = sample_records(rows(dataset / 'train.jsonl'), n, 50001)
    if len(selected) != n:
        raise ValueError(f'回放抽样要求 {n} 段，实际 {len(selected)}')
    groups = defaultdict(dict)
    for row in selected:
        run, fight, segment = row['id'].split('/')
        path = next(root / f'{run}.jsonl' for root in (raw, *extra_raw) if (root / f'{run}.jsonl').is_file())
        groups[path][int(fight), int(segment)] = row
    actual = {}
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_worker) as pool:
        for checked in pool.map(verify_run, groups.items()):
            actual.update(checked)
    if len(actual) != n:
        raise ValueError(f'只复验了 {len(actual)} 段对话')
    return {'dialogs': len(actual), 'calls': sum(actual.values()), 'ids': sorted(actual),
            'kinds': dict(Counter(r['kind'] for r in selected))}


_TOK = ()
_OLD_PROMPT = ''
_OLD_TOOLS = []


def init_tokenizers():
    from transformers import AutoTokenizer

    global _TOK, _OLD_PROMPT, _OLD_TOOLS
    _TOK = tuple(AutoTokenizer.from_pretrained(p, local_files_only=True) for p in TOKENIZERS)
    source = subprocess.check_output(['git', 'show', 'b216b0c:scripts/combat_turn_preview.py'], text=True)
    from scripts.combat_turn_preview import NUMBER, TARGET, tool_def

    constants = {t.id: node.value for node in ast.parse(source).body if isinstance(node, ast.Assign)
                 for t in node.targets if isinstance(t, ast.Name)}
    _OLD_PROMPT = ast.literal_eval(constants['SYSTEM'])
    _OLD_TOOLS = eval(compile(ast.Expression(constants['TOOLS']), '<定稿工具定义>', 'eval'),
                      {'tool_def': tool_def, 'TARGET': TARGET, 'NUMBER': NUMBER, '__builtins__': {}})
    _OLD_PROMPT = _OLD_PROMPT.replace('最多调用12次', '最多调用30次')


def choice_page(text):
    lines = text.splitlines()
    at = next((i for i, line in enumerate(lines) if line.startswith('选择: ')), None)
    if at is None:
        return None
    begin = next(i for i, line in enumerate(lines) if re.match(r'^第\d+回合', line))
    return '\n'.join(lines[begin:])


def old_choice_page(text):
    page = choice_page(text)
    marker = '；本次用上方手牌编号选择'
    if not page or not page.endswith(marker):
        return page
    hand = re.search(r'(?m)^手牌:\n((?:\d+\. .*\n)+)', page)
    return page.removesuffix(marker) + '\n' + hand[1].rstrip('\n') if hand else page


def state_blocks(text):
    lines = text.splitlines()
    begin = next((i for i, line in enumerate(lines) if re.match(r'^第\d+回合', line)), len(lines))
    enemies = tuple(line for line in lines[begin:] if re.match(r'^敌\d+ ', line))
    hand = next((i for i, line in enumerate(lines[begin:], begin) if line.startswith('手牌:')), len(lines))
    end = hand + 1
    while end < len(lines) and re.match(r'^\d+\. ', lines[end]):
        end += 1
    return enemies, tuple(lines[hand:end])


def token_breakdown(tok, row):
    def size(text):
        return len(tok.encode(text, add_special_tokens=False))

    msgs = row['messages']

    def system(msg, tools):
        text = render(tok, [msg, {'role': 'user', 'content': '局面'}], tools, False)
        return size(text.split('<|im_start|>user', 1)[0])

    totals = {'系统及工具': system(msgs[0], row['tools']), '旧系统及工具': system(msgs[0] | {'content': _OLD_PROMPT}, _OLD_TOOLS),
              '开场正文': size(msgs[1]['content'])}
    previous = state_blocks(msgs[1]['content'])
    returns, before, after = [], [], []
    savings = Counter()
    for payload in (m['content'] for m in msgs if m['role'] == 'tool'):
        returns.append(size(payload))
        current = state_blocks(payload)
        for label, old, new in zip(('敌人行', '手牌块'), previous, current, strict=True):
            if new and old == new:
                savings[label] += max(0, size('\n'.join(new)) - size(label + '同上'))
        if current[1]:
            previous = current
        if page := choice_page(payload):
            after.append(size(page))
    before.extend(size(page) for text in row.get('original_choice_returns', ()) if (page := old_choice_page(text)))
    return totals | {'返回正文合计': sum(returns), '每次返回': returns, '旧选择页': before,
                     '选择页': after, **{f'可省{key}': savings[key] for key in ('敌人行', '手牌块')}}


def token_stats(row):
    results = []
    expected = [call[1:3] for call in calls(row) if call[0] in row['supervise']]
    for tok in _TOK:
        f = features(tok, row)
        target = tok.decode([i for i, mask in zip(f['input_ids'], f['completion_mask'], strict=True) if mask],
                            clean_up_tokenization_spaces=False)
        chunks = target.split('<|im_end|>')
        if chunks[-1] or [parse_text(chunk, row['tools']) for chunk in chunks[:-1]] != expected:
            raise ValueError(f'{row["id"]} {tok.name_or_path} 掩码包含非工具文本或调用格式不符')
        results.append((len(f['input_ids']), sum(f['completion_mask']), token_breakdown(tok, row)))
    return results


def examples_coverage(row):
    coverage = set(row['tags'])
    if any(k in row['messages'][1]['content'] for k in ('面向左', '面向右', '充能球 ', '辉星:')):
        coverage.add('夹击／充能球／辉星')
    return coverage


def measure(dataset, workers):
    count, subtypes, tags, stops, requested, actual = (Counter() for _ in range(6))
    strata, play_calls = Counter(), Counter()
    examples, seen = {}, Counter()
    rng = random.Random(2205)
    lengths = {str(path): [[], [], defaultdict(list)] for path in TOKENIZERS}
    play_checks = Counter()
    signatures = []
    rounds, calls_total = 0, 0

    def observe():
        nonlocal rounds, calls_total
        for row in rows(dataset / 'train.jsonl'):
            c = list(calls(row))
            n = sum(name == '出牌' and row['cards'][(i - 2) // 2] > 0 for i, name, _, _ in c)
            play_calls[n] += 1
            one_session = len(c) == 1 and c[0][1] == '出牌' and n == 1
            count.update({'一次出牌调用完成整段': int(one_session), '未出牌': int(n == 0), '有出牌': int(n > 0)})
            count[row['kind']] += 1
            play_checks.update(row.get('checks', {}))
            count['重渲染后三张牌数值有变的段'] += bool(row['checks'].get('修订三牌页面'))
            payloads = [v for _, _, _, v in c]
            opening = row['messages'][1]['content']
            fields = {'能量': '能量: ', '额外回合': '（额外）', '药水': '药水（', '敌方顺序': '敌方顺序: ',
                      '本回合命中': '本回合命中: ', '牌获格挡': '牌获格挡', '未挡受击': '未挡受击', '灵魂': '灵魂: '}
            for field, marker in fields.items():
                count[f'含字段·{field}'] += int(any(marker in page for page in [opening, *payloads]))
            for j, (_, name, args, _) in enumerate(c):
                if row['stops'][j] == INVALID:
                    continue
                if name == '结束回合':
                    prior = c[j-1][1] if j else '回合开场'
                    play_checks[f'单独结束·上一调用={prior}'] += 1
                if name == '出牌' and args.get('结束回合') and '结束回合' not in c[j][3].split('停在:', 1)[0]:
                    play_checks['附带结束标志但遇停点未执行'] += 1
            count['非纠错有未执行'] += int(row['kind'] != 'correction' and any('\n未执行: ' in v for v in payloads))
            count['百科无匹配重查'] += int(sum(name == '百科' for _, name, _, _ in c) > 1)
            count['开场有非零出牌等计数'] += int(any(re.search(r'(?:出牌|攻击|技能|能力|消耗|牌获格挡|命中)\d*[1-9]\d*', line)
                                                    for line in row['messages'][1]['content'].splitlines() if line.startswith('本回合: ')))
            count['已合并手牌选择页'] += sum('本次用上方手牌编号选择' in v for v in payloads)
            count['新选择重复结果'] += sum(choice_duplicates(v) for v in payloads)
            if row['kind'] == 'correction':
                subtypes[row['subtype']] += 1
            tags.update(row['tags'])
            if row.get('signature'):
                labels = set(row['tags']) | {f'房型：{ROOMS[row["room"]]}'}
                if '计划路线: ' in opening:
                    labels.add('计划路线')
                if row['kind'] == 'correction':
                    labels.add('纠错：' + row['subtype'])
                if row['checks'].get('引擎额外回合开场'):
                    labels.add('额外回合开场')
                signatures.append((row['signature'], row['id'], labels))
            stops.update(row['stops'])
            strata[row['character'], row['ascension'], row['room']] += 1
            count['计划路线'] += int('\n计划路线: ' in row['messages'][1]['content'])
            count['金币'] += int('\n金币: ' in row['messages'][1]['content'])
            choices = {tag + '样例' for tag in examples_coverage(row)} | {'任意'}
            if re.search(r'\n计划路线: .+→\[', row['messages'][1]['content']):
                choices.add('路线样例')
                count['计划含历史与当前房间'] += 1
            for tag in sorted(choices):
                key = row['character'], tag
                seen[key] += 1
                if not rng.randrange(seen[key]):
                    examples[key] = row
            for j, (_, name, args, _) in enumerate(c):
                if name == '出牌' and row['stops'][j] != INVALID:
                    requested[len(args['序列'])] += 1
                    actual[row['cards'][j]] += 1
            rounds += 1
            calls_total += len(c)
            yield row

    def fold(values):
        for (total, masked, detail), (tx, am, stats) in zip(values, lengths.values(), strict=True):
            tx.append(total)
            am.append(masked)
            for k, value in detail.items():
                stats[k].extend(value if isinstance(value, list) else [value])

    # 逐文件流式提交，避免进程池一次复制所有对话。
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=init_tokenizers) as pool:
        batch = []
        for row in observe():
            batch.append(row)
            if len(batch) >= 256:
                for values in pool.map(token_stats, batch, chunksize=8):
                    fold(values)
                batch.clear()
        for values in pool.map(token_stats, batch, chunksize=8):
            fold(values)
    token_summary = {k: {'all': stat(xs), 'supervised': stat(ys),
                         'parts': {label: {'n': len(vals), 'quantiles': stat(vals), 'sum': sum(vals)}
                                   for label, vals in parts.items()}}
                     for k, (xs, ys, parts) in lengths.items()}
    selected = {}
    for tag in ('路线', '选择屏', '纠错', '夹击／充能球／辉星', '停点截断续接', '查询示范'):
        options = [c for c in CHARACTERS if c not in selected and (c, tag + '样例') in examples]
        if options:
            ch = rng.choice(options)
            selected[ch] = examples[ch, tag + '样例']
    for ch in CHARACTERS:
        if ch not in selected and (ch, '任意') in examples:
            selected[ch] = examples[ch, '任意']
    if len(selected) != 5 or not {'选择屏', '纠错', '夹击／充能球／辉星'} <= set.union(*(examples_coverage(r) for r in selected.values())):
        raise ValueError('完整对话样例缺少要求的角色或类别')
    report = {'rounds': rounds, 'calls': calls_total, 'counts': count, 'errors': subtypes, 'tags': tags, 'stops': stops,
              'strata': [{'character': c, 'ascension': a, 'room': r, 'rounds': n} for (c, a, r), n in sorted(strata.items())],
              'requested': requested, 'actual': actual, 'play_calls_by_turn': play_calls, 'tokens': token_summary,
              'checks': play_checks, 'dedup': cap_three(signatures)}
    return report, selected


def choice_duplicates(text):
    return len(re.findall(r'(?m)^\d+\. 选择 .*?：(消耗，消耗|弃掉，弃掉|加入手牌，\d+张.+?加入你的手牌)', text))


def original_duplicates(sources, roots):
    count = 0
    for name in sources['runs']:
        path = next(root / name for root in roots if (root / name).is_file())
        count += sum(choice_duplicates(r['return']) for r in rows(path) if r['type'] == 'call' and r['call'][0] == '选择')
    return count


def card(dataset, output, sources, report, selected, verified, snapshot):
    total = report['rounds']
    n = len(sources['runs'])
    status = '验收快照' if snapshot else '全量数据'
    lines = ['# 局内工具用法数据 v1', '',
             f'{status}：**{total:,} 回合，{n} 局，{report["calls"]:,} 次工具调用**。数据：`{dataset}/train.jsonl`。', '',
             '- v0.111.0，隔离引擎 `f79571bdc1e03746`。保留数据来自正常涅奥开局，冠军 PPO 走局外，诚实 MCTS 走局内；普通／精英每步 1,000 次，事件战同普通战，首领 4,000 次；`c_puct=1.0, leaf_playouts=4`。',
             '- 排除种子 0–19、世界种子 913／914、全部 131 个冻结入场的来源整局（包含指定的 35 个入场）。去重与隔离清单见 `sources.json`。',
             '- 每回合一条对话，最多 30 次工具调用。抽到新牌和待选择在本段继续；若待选已发生在下一回合，页头显示实际回合号，仍在上一段完成选择；收到“新回合开始”才另开。不包含知识问答、打法解释或战损评分。',
             '- 结束回合可并入同一批出牌时使用布尔标志；没有可并入的出牌批时用单独调用（例如已到停点、继续用药／选择或整段未出牌）。样本不修改老师保留能量或提前结束回合的取舍。',
             '- 查询只在最新页面出现且缺描述的相关名词时插入，每段至多一次。语料没有「无匹配 → 相近条目 → 再查」样本。丢弃药水仅统计老师原轨迹的真实动作。',
             '- 双模型均使用各自原生 Qwen 工具模板。只监督标记的助手工具调用（含消息结束符）；纠错样本把错误调用及此前上下文全部遮罩，仅监督其后的合法调用。', '',
             '## 角色 × 进阶 × 房型', '', '| 角色 | 进阶 | 普通 | 精英 | 首领 | 事件 | 合计 |', '|---|---:|---:|---:|---:|---:|---:|']
    matrix = {(r['character'], r['ascension'], r['room']): r['rounds'] for r in report['strata']}
    for ch, zh in ROLE_NAMES.items():
        for a in ASCENSIONS:
            values = [matrix.get((ch, a, r), 0) for r in ('monster', 'elite', 'boss', 'event')]
            lines.append(f'| {zh} | A{a} | ' + ' | '.join(map(str, [*values, sum(values)])) + ' |')
    lines.extend(('', '## 样本类型', '', f'分母均为 {total:,} 段。事件特征可重叠。', '',
                  '| 类型或特征 | 段数 | 占比 |', '|---|---:|---:|'))
    for tag, number in sorted(report['tags'].items() | report['errors'].items()):
        lines.append(f'| {tag} | {number:,} | {number/total:.2%} |')
    lines.extend(('', f'开场页金币行：{report["counts"]["金币"]:,}/{total:,}；计划路线行：{report["counts"]["计划路线"]:,}/{total:,}，其中含已走房间与方括号当前房间：{report["counts"]["计划含历史与当前房间"]:,}/{total:,}。',
                  '', '## 出牌与长度', '', '| 项目 | 最小 | P25 | 中位 | P75 | P95 | 最大 |', '|---|---:|---:|---:|---:|---:|---:|'))
    stats = {name: stat(list(report[key].elements())) for name, key in [('实际打出的张数／出牌调用', 'actual'),
                                                                      ('提交张数／出牌调用', 'requested')]}
    for model, values in report['tokens'].items():
        stats[Path(model).name + ' 完整对话 token'] = values['all']
        stats[Path(model).name + ' 监督 token'] = values['supervised']
    for name, values in stats.items():
        lines.append(f'| {name} | ' + ' | '.join(str(x) for x in values.values()) + ' |')
    lines.extend(('', '## 全库可读性核对', '', f'对话计数：`{dict(report["counts"])}`。', '',
                  f'动作级核对：`{dict(report["checks"])}`。', '',
                  '按实际执行动作核对目标；停点之后的假设项不进入实际动作计数。牌面数值按可绑定到同一牌、同一目标的卡牌直属首击／首段格挡比较；随机、无法配对、额外触发、失血上限等不作强行归因。', '',
                  '| 分词器 | 组件 | 数量 | 中位 | 合计 |', '|---|---|---:|---:|---:|'))
    for model, values in report['tokens'].items():
        for label, part in values['parts'].items():
            lines.append(f'| {Path(model).name} | {label} | {part["n"]:,} | {part["quantiles"].get("0.5", "—")} | {part["sum"]:,} |')
    lines.extend(('', '正文单独分词，包含模板边界的完整对话长度另列。省略测算仅计算前后完全相同的行组替换为“同上”的估算，未改变实际数据。'))
    checks = report['checks']
    lines.extend(('', '## 回合标记', '', (f'引擎额外回合计数：{checks["引擎额外回合开场"]:,} 个开场；带“（额外）”的开场 '
                  f'{checks["开场额外回合"]:,}，所有开场及原动作返回合计 {checks["带额外标志页"]:,}/{checks["回合标题页"]:,} 页。'
                  f'普通页误标 {checks["普通页误标额外"]:,}，额外开场漏标 {checks["真实额外开场漏标"]:,}，'
                  f'回合号不符 {checks["回合号不符"]:,}，开场待选择新增后缀 {checks["开场待选择有后缀"]:,}。'), '',
                  ('四个复核实例见[引擎核对](局内回合页引擎核对.md)：痛殴+、击掌、光子切割+ 的确定首击由遮蔽试打实算；'
                  '全库状态页从原始动作重新渲染。剩余差异分类见动作核对。')))
    residual = {k: v for k, v in checks.items() if '·' in k and k.startswith(('伤害', '格挡')) and '序列中途' not in k}
    lines.extend(('', (f'排除可确认的序列中途变化后，差异 {sum(residual.values()):,}/{checks["可比牌面数值"]:,} 个可配对值：`{residual}`。'
                  f'三张牌的原始牌面与现渲染有变：{report["counts"]["重渲染后三张牌数值有变的段"]:,}/{total:,} 段。')))
    dedup = report['dedup']
    if n_seen := dedup['rows']:
        kept = dedup['retained']
        signatures = dedup['signatures']
        repeated = signatures - dedup['sizes'].get(1, 0)
        lines.extend(('', '## 每签名最多三段：只测算', '',
                      (f'签名取开场手牌名称多重集（保留升级）、在场敌人名称多重集及老师实际执行的动作序列（含目标、用药和选牌）。'
                      f'{n_seen:,} 段有 {signatures:,} 个签名，其中 {repeated:,} 个重复签名；簇大小分布：`{dedup["sizes"]}`。'), '',
                      f'同签名最多三段，优先留有罕见标签的样本，尽量覆盖不同标签；会剩 **{kept:,}/{n_seen:,}（{kept/n_seen:.2%}）**。原数据未删减。', '',
                      '| 样本特征（可重叠） | 测算前 | 测算后 |', '|---|---:|---:|'))
        for label, value in sorted(dedup['before'].items()):
            remain = dedup['after'][label]
            lines.append(f'| {label} | {value:,}/{n_seen:,}（{value/n_seen:.2%}） | {remain:,}/{kept:,}（{remain/kept:.2%}） |')
    one = report['counts']['一次出牌调用完成整段']
    one_play, played = report['play_calls_by_turn'][1], report['counts']['有出牌']
    lines.extend(('', f'排除注入的非法调用，实际出牌张数直方图（张数: 调用次数）：`{dict(sorted(report["actual"].items()))}`。',
                  f'整段只用一次调用且该调用为出牌：**{one:,}/{total:,}（{one/total:.2%}）**。在有出牌的回合里，全部牌由同一次调用打出（可另有药水、选择等）：**{one_play:,}/{played:,}（{one_play/played:.2%}）**。',
                  '', '## 逐字节自检', '',
                  f'固定随机种子 50001 对数据均匀抽样。从正常整局复位，经局外动作和原战斗调用抵达抽样回合。逐条调度样本自身的工具参数并对比 UTF-8 字节：**{verified["dialogs"]}/{verified["dialogs"]} 段，{verified["calls"]} 次调用通过**。抽样类型：`{verified["kinds"]}`。全体对话另核对两套原生模板的监督范围与工具参数往返。',
                  '', '## 五段完整对话', '', '按角色独立随机抽取，满足选择屏、纠错与夹击／充能球／辉星覆盖。以下是 4B 原生 Qwen 模板的完整渲染原文。', ''))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    for ch, row in selected.items():
        lines.extend((f'### {ROLE_NAMES[ch]} · A{row["ascension"]} · {ROOMS[row["room"]]} · `{row["id"]}`', '',
                      '特征：' + '、'.join(row['tags']) + '。', '', '```text',
                      render(tok, row['messages'], row['tools'], False).removesuffix('\n'), '```', ''))
    report_path = output.with_suffix('.partial')
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    report_path.replace(output)


def append_question_card(path, summary):
    lines = ['', '## 读回合页题', '', '训练与留出按角色和世界种子整局隔离，每个公开页最多两题。', '',
             '| 题型 | 训练 | 留出 |', '|---|---:|---:|']
    for title, info in summary['counts']['train'].items():
        lines.append(f'| {title} | {info["n"]:,} | {summary["counts"]["holdout"][title]["n"]:,} |')
    for title, examples in summary['examples'].items():
        lines += ['', f'### {title}（两条留出原文）', '']
        for pair in examples:
            lines += ['```text', *[f'{m["role"]}:\n{m["content"]}' for m in pair], '```', '']
    original = path.read_text(encoding='utf-8').split('\n## 读回合页题\n', 1)[0]
    temp = path.with_suffix('.partial')
    temp.write_text(original.rstrip() + '\n' + '\n'.join(lines), encoding='utf-8')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw', type=Path)
    p.add_argument('dataset', type=Path)
    p.add_argument('card', type=Path)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--snapshot', action='store_true')
    p.add_argument('--extra-raw', type=Path, action='append', default=[])
    args = p.parse_args()
    verified = audit_replay(args.raw, args.dataset, args.workers, extra_raw=args.extra_raw)
    print(f'逐字节通过 {verified["dialogs"]} 段／{verified["calls"]} 次调用', flush=True)
    report, selected = measure(args.dataset, args.workers)
    sources = json.loads((args.dataset / 'sources.json').read_text())
    report['counts']['旧选择重复结果'] = original_duplicates(sources, (args.raw, *args.extra_raw))
    if not args.snapshot:
        required = {'使用药水', '选择屏', '已给稀有牌描述，直接行动', '抽到新牌后续接', '新回合另开', '停点截断续接'}
        if (not required <= report['tags'].keys() or len(report['errors']) != 4
                or report['checks']['目标违规'] or not report['counts']['计划含历史与当前房间']
                or any(report['checks'][k] for k in ('普通页误标额外', '真实额外开场漏标', '回合号不符', '开场待选择有后缀'))
                or report['dedup']['rows'] != report['rounds']):
            raise ValueError('全量数据未覆盖所有用法')
    card(args.dataset, args.card, sources, report, selected, verified, args.snapshot)
    report['replay'] = verified
    (args.dataset / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{report["rounds"]} 段完成分词和数据卡：{args.card}', flush=True)


if __name__ == '__main__':
    main()
