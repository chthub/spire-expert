"""抽取局内页面的结构词并生成新增读页题审阅稿；不写训练题库。"""
import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from datagen.combat_tools.build import digest
from datagen.combat_tools.collect import rows

HEADER = re.compile(r'^([\u4e00-\u9fa5]+)(?=[:（ ])')
FIELDS = re.compile(r'(出牌|攻击|技能|能力|消耗|牌获格挡|未挡受击|抽牌|受伤|已打魂缚牌)(?=\d+|[|\n]|$)')
CARD_MARK = re.compile(r'^\d+\. .+?（([^）]+)）')
INTENT = re.compile(r'\|意图: ([^|]+)')
INTENT_FORM = re.compile(r'^(攻击|濒死一击|防御|强化|强力负面效果|负面效果|施加负面效果|状态牌|塞入状态牌|召唤|睡眠|沉睡|逃跑|未知|眩晕|治疗|复活|无意图)')
FORMS = {'掉N血': r'掉\d+血', '获得N格挡': r'获得\d+格挡', '获得N层X': r'获得\d+层', '失去N层X': r'失去\d+层',
         '阵亡': '阵亡', '代受N': r'代受\d+', '触发X：': r'触发 .+?：', '计数a→b': r'计数-?\d+→-?\d+', '金币a→b': r'金币-?\d+→-?\d+',
         '你转向': '你转向', '抽到': '抽到 ', '加入牌堆': r'加入你的(?:手牌|抽牌堆|弃牌堆|消耗堆)', '回复N生命': r'回复\d+生命',
         '丢弃药水': r'丢弃\d+号药水', '使用药水': r'使用\d+号药水'}
PAGES = {'含预算回合': '批次剩余资源', '能量': '批次剩余资源', '辉星': '批次剩余资源', '敌方攻击合计': '结束回合掉血',
         '格挡': '指定目标结算', '不可打出': '当前可打性', '当前不可打出': '当前可打性', '辉星费': '当前可打性',
         'N费': '当前可打性', 'X费': '当前可打性', '手牌': '重列后的牌号', '面向': '夹击朝向', '背后': '夹击朝向', '正面': '夹击朝向',
         '抽牌堆': '牌堆计数与抽牌', '弃牌堆': '牌堆计数与抽牌', '已知置顶': '牌堆计数与抽牌', '已知置底': '牌堆计数与抽牌',
         '上回合': '敌方上回合与意图', '意图': '敌方上回合与意图', '掉N血': '指定目标结算'}
DEMO = {'选择': '选择屏', '未执行': '停点截断续接', '下一项不合法': '纠错', '药水': '药水示范', '开场': '每回合开场'}
NEW = {
    '公开计数': {'本回合', '本场计数', '出牌', '攻击', '技能', '能力', '消耗', '牌获格挡', '未挡受击', '抽牌'},
    '充能球参数': {'充能球', '被动', '激发'},
    '手牌去向标记': {'保留', '虚无', '永恒'},
    '状态数值': {'状态名后数字', '图标N', '倒计时'},
    '行动顺序与意图': {'敌方顺序', '敌N', '意图', '攻击a×n=b', '友N'},
    '药水与金币': {'药水', '金币', '金币a→b'},
    '工具返回结算': {'结果', '敌方行动', '停在', '未执行', '回合开始', '获得N层X', '掉N血', '计数a→b'},
    '路线定位': {'计划路线', '当前房间方括号', '路线箭头'},
}


def extract(text):
    bag = Counter()
    for line in text.splitlines():
        if line.startswith('v0.'):
            relics = line.rsplit('|', 1)[-1]
            bag['遗物行'] += 1
            bag['遗物名_计数'] += len(re.findall(r'_\d+(?=,|$)', relics))
        if m := HEADER.match(line):
            bag[m[1]] += 1
        if line.startswith(('玩家:', '敌', '友')) and '|' in line:
            cells = line.split('|')
            bag['状态名后数字'] += len(re.findall(r'[\u4e00-\u9fa5][-−]?\d+(?=、|（图标|$)', cells[2])) if len(cells) > 2 else 0
            bag['面向'] += len(re.findall(r'面向[左右]', line))
            for word in ('背后', '正面', '上回合'):
                bag[word] += line.count(word)
            if re.match(r'^友\d+ ', line):
                bag['友N'] += 1
            if re.match(r'^敌\d+ ', line):
                bag['敌N'] += 1
            bag['图标N'] += len(re.findall(r'图标-?\d+', line))
        if line.startswith(('本回合:', '本场计数:')):
            bag.update(FIELDS.findall(line))
        if line.startswith('充能球 '):
            bag['被动'] += line.count('被动')
            bag['激发'] += line.count('激发')
        if line.startswith('计划路线:'):
            bag['当前房间方括号'] += line.count('[')
            bag['路线箭头'] += line.count('→')
        if m := CARD_MARK.match(line):
            for token in m[1].split('·'):
                mark = re.sub(r'^\d+费$', 'N费', token)
                mark = re.sub(r'^\d+辉星$', '辉星费', mark)
                if mark in {'N费', 'X费', '辉星费', '保留', '虚无', '消耗', '永恒', '不可打出', '固有', '自弃', '重放', '魂缚', '狡诈'}:
                    bag[mark] += 1
            bag['当前不可打出'] += line.count('当前不可打出')
        if m := INTENT.search(line):
            bag['意图'] += 1
            for part in m[1].split(' + '):
                form = INTENT_FORM.match(part)
                # 意图栏的标签属于结构；招式名已在“上回合”栏，忽略正文。
                bag['意图·' + (form[1] if form else re.sub(r'\d+', 'N', part).split('（', 1)[0])] += 1
                if '×' in part and '=' in part:
                    bag['攻击a×n=b'] += 1
        if line.startswith('停在: '):
            value = line.split(': ', 1)[1].split('：', 1)[0]
            bag['下一项不合法' if re.match(r'^第\d+项不合法', value) else value] += 1
        for key, pattern in FORMS.items():
            bag[key] += len(re.findall(pattern, line))
        bag['辉星'] += len(re.findall(r'辉星(?=:)', line))
    return +bag


def candidates(text, row):
    if (m := re.search(r'^本回合: .*?攻击(\d+).*?技能(\d+)', text, re.MULTILINE)) and (int(m[1]) + int(m[2])):
        yield '公开计数', '本回合攻击／技能已各打几张？', f'{m[1]}/{m[2]}'
    if m := re.search(r'^充能球 (\d+)/(\d+).*?: 1\.([^（,]+)（被动(\d+)／激发(\d+)）', text, re.MULTILINE):
        yield '充能球参数', '最先激发哪个球、激发值多少、还有几个空位？', f'{m[3]}/{m[5]}/{int(m[2])-int(m[1])}'
    retained = [m[1] for m in re.finditer(r'^(\d+)\. .+?（[^）]*保留[^）]*）', text.partition('\n选择:')[0], re.MULTILINE)]
    ethereal = [m[1] for m in re.finditer(r'^(\d+)\. .+?（[^）]*虚无[^）]*）', text.partition('\n选择:')[0], re.MULTILINE)]
    if retained or ethereal:
        yield '手牌去向标记', '本页哪些手牌标有保留／虚无？', f'{"、".join(retained) or "无"}/{"、".join(ethereal) or "无"}'
    for m in re.finditer(r'^(敌\d+) .+?\|[^|]*\|([^|]+)\|', text, re.MULTILINE):
        if status := re.search(r'(易伤|虚弱|中毒)(\d+)', m[2]):
            yield '状态数值', f'{m[1]}的{status[1]}是多少？', status[2]
    if m := re.search(r'^敌方顺序: (敌\d+)(?:→|$)', text, re.MULTILINE):
        if a := re.search(rf'^{m[1]} .+?\|意图: 攻击 (\d+)×(\d+)=\d+', text, re.MULTILINE):
            yield '行动顺序与意图', '先行动的是谁？每击多少、共几击？', f'{m[1]}/{a[1]}/{a[2]}'
        else:
            yield '行动顺序与意图', '敌方行动顺序中排第一个的是谁？', m[1]
    if (p := re.search(r'^药水（(\d+)/(\d+)）:', text, re.MULTILINE)) and (g := re.search(r'^金币: (\d+)', text, re.MULTILINE)):
        yield '药水与金币', '药栏已占／还空几格，金币多少？', f'{p[1]}/{int(p[2])-int(p[1])}/{g[1]}'
    if row and row['call'][0] == '出牌' and '\n未执行:' in text:
        submitted = len(row['call'][1]['序列'])
        done = sum(k[0] == 'play' for k in row['applied'])
        yield '工具返回结算', f'本次提交{ submitted }张，实际出几张、从第几项未执行、停点？', f'{done}/{done+1}/{row["stop"]}'
    elif row and row['call'][0] == '出牌' and row['applied']:
        done = sum(k[0] == 'play' for k in row['applied'])
        yield '工具返回结算', '结果中实际出几张牌？停在什么停点？', f'{done}/{row["stop"]}'
    # 跳过包含分支或未知房的后续项。
    if (m := re.search(r'^计划路线: (.*?)\[([^\]]+)\]→([^\n→]+)', text, re.MULTILINE)) and not re.search(r'[/{}?]', m[1] + m[3]):
        yield '路线定位', '本幕已离开几个房间？下一房间？', f'{m[1].count("→")}/{m[3]}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('roots', nargs='+', type=Path)
    p.add_argument('--published', type=Path, help='用定稿语料统计注入示范中独有的词')
    a = p.parse_args()
    paths = sorted(f for root in a.roots for f in root.glob('*.jsonl'))
    total, examples, seen = Counter(), defaultdict(dict), Counter()
    rng = random.Random(194)
    count = 0

    def visit(text, ident, row, holdout):
        nonlocal count
        count += 1
        total.update(extract(text))
        for family, q, ans in candidates(text, row):
            seen[family] += 1
            if not holdout:
                continue
            pool = examples[family]
            if len(pool) < 8 or rng.randrange(seen[family]) < 8:
                pool[ans] = (ident, text, q)
                if len(pool) > 8:
                    del pool[rng.choice(list(pool))]

    for path in paths:
        seq = iter(rows(path))
        header = next(seq)
        holdout = digest(f'{header["character"]}/{header["seed"]}') % 10 == 0
        fight = -1
        for r in seq:
            if r['type'] == 'fight':
                fight = r['fight']
            if r['type'] != 'call':
                continue
            ident = f'{path.stem}/{fight}/{r["segment"]}/{r["number"]}'
            if 'opening' in r:
                visit(r['opening'], f'{ident}/开场', None, holdout)
            visit(r['return'], f'{ident}/返回', r, holdout)
    published = 0
    published_words = Counter()
    if a.published:
        for r in rows(a.published):
            for m in r['messages']:
                if m['role'] in {'user', 'tool'}:
                    published += 1
                    published_words.update(extract(m['content']))
        for key in published_words:
            total.setdefault(key, 0)
    lines = ['# 局内回合页结构词覆盖', '', (f'扫描 {len(paths):,} 个已完成整局文件、{count:,} 张开场／工具返回，'
             f'{len(total):,} 个结构词或句式。另单列成品中 {published:,} 张页面的频数。'
             '同一页的重复出现逐次计数；不统计牌、敌人、状态实体名称。'), '',
             '| 词或句式 | 原始频数 | 成品频数 | 当前训练来源 | 当前留出 | 待审阅题型 |', '|---|---:|---:|---|---|---|']
    for word, n in sorted(total.items()):
        qa = PAGES.get(word)
        lesson = qa or DEMO.get(word) or '🔴 缺'
        extra = '／'.join(k for k, vocabulary in NEW.items() if word in vocabulary) or '—'
        lines.append(f'| {word.replace("|", "｜")} | {n:,} | {published_words[word]:,} | {lesson} | {qa or "🔴 缺"} | {extra} |')
    for family in NEW:
        lines += ['', f'## {family}', '', f'本口径能生成 {seen[family]:,} 个实例。只从整局留出侧抽审阅样例；待审批，未加入训练。', '']
        for ans, (ident, text, q) in list(examples[family].items())[:3]:
            lines.extend((f'- `{ident}`　{q} → **{ans}**', '', '<details><summary>页面原文</summary>', '',
                          '```text', text, '```', '</details>', ''))
    lines += ['', '量产要求：按词统计训练覆盖，每词至少 200 条；少于 200 按可用上限；每个留出样本记录可判分的词，不以词在正文碰巧出现算覆盖。当前只交样例；红项尚未有正式留出。', '']
    temp = a.output.with_suffix('.partial')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    temp.replace(a.output)
    print(f'{len(paths)} 局 / {count} 页 / {len(total)} 结构词；题型 {dict(seen)}', flush=True)


if __name__ == '__main__':
    main()
