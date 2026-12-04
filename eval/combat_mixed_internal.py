"""从 GPT 实战重建查词频次；只给模型开放问句，按本地百科事实判分。"""

from release_config import path as release_path
import argparse
import importlib.util
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from datagen.combat_tools.collect import rows, write_line
from train.sft.combat_mixed_data import ROOT

WT = release_path('COMBAT_MIXED_INTERNAL_LOCAL_STS2_WT', 'local/sts2_wt')
ENC = WT / 'encyclopedia'
TRACE = WT / 'combat-tools/outputs/combat-tools/external'
BATCHES = ('high', 'high-before-summary', 'low', 'pilot', 'pilot-before-summary', 'pilot-chat-diagnostic',
           'pilot-tls-diagnostic', 'pilot-v2', 'pincer-v2')


def ranking(trace, fixture, report):
    total, batches = Counter(), {}
    for batch in BATCHES:
        counts, n = Counter(), 0
        for path in sorted((trace / batch).rglob('*.jsonl')):
            stream = rows(path)
            if next(stream).get('model') != 'gpt-6.2-sol':
                continue
            n += 1
            for row in stream:
                call = row.get('call')
                if row['type'] == 'request' and call and call[0] == '百科':
                    counts[(call[1].get('关键词') or '').strip()] += 1
        batches[batch] = [n, sum(counts.values()), len(counts)]
        total.update(counts)
    # 与报告的批次计数及合并前 50 核对；夹具另含本地模型，不能直接合计。
    for batch, counts in batches.items():
        if not re.search(rf'^\| {batch} \| {counts[0]} \| {counts[1]} \| {counts[2]} \|$', report, re.MULTILINE):
            raise ValueError(f'查词批次与报告不一致：{batch}')
    order = sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))
    head = re.findall(r'^\| \d+ \| (.+?)（(\d+)） \|', report[report.index('合并和分批前50'):], re.MULTILINE)
    if len(head) != 50 or [(w, int(n)) for w, n in head] != order[:50]:
        raise ValueError('合并前 50 与报告不一致')
    if not set(fixture['queries']) & set(total):
        raise ValueError('词表夹具与 GPT 轨迹不相交')
    return [x for x in order if x[0] and x[0] != '空值'][:200], batches


def lookup_module():
    spec = importlib.util.spec_from_file_location('_mixed_encyclopedia_ro', ENC / 'sim/combat_encyclopedia.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.encyclopedia


# 先固定高频且易混条目的关键事实，括号内给保留目标与数值的同义写法。
CURATED = {
    '灾厄': [['敌方回合结束', '敌人回合结束'], ['生命不高于灾厄层数', '生命小于等于灾厄层数', '血量≤灾厄层数', '灾厄层数达到敌人当前生命'], ['立即死亡', '直接死亡', '立即击杀', '直接击杀']],
    '奥斯提': [['代替你承受未被格挡的攻击伤害', '替你承受未被格挡的攻击伤害', '替你承受未格挡的攻击伤害'], ['当前及最大生命', '当前生命和最大生命', '当前与最大生命'], ['增加等量', '增加召唤量', '增加等同召唤量', '增加相当于召唤数值']],
    '同族神官': [['同族信徒'], ['神官死亡', '神官死后', '神官被击败'], ['信徒都会离场', '信徒会离场', '信徒也会离场', '信徒一同离场', '信徒也会死亡']],
    '召唤': [['召唤其他单位', '叫来其他单位', '召唤其他敌人', '召来其他单位', '召唤额外敌人', '召唤一名或多名敌人', '召唤帮手']],
    '历石': [['第7回合结束'], ['对所有敌人造成52点伤害', '对全体敌人造成52点伤害', '所有敌人受到52点伤害']],
    '双截棍': [['打出10张攻击牌', '每使用10张攻击牌'], ['获得1点能量', '获得1能量', '得到1点能量']],
    '中毒': [['持有者回合开始', '目标回合开始', '自身回合开始', '中毒者回合开始'], ['失去等同层数的生命', '失去等同于中毒层数的生命', '失去等量生命', '失去等同于中毒层数的生命值'], ['减少1层', '减1层', '层数下降1', '失去1层']],
    '百年积木': [['每场战斗中第一次损失生命', '每场战斗第一次失去生命', '每场战斗首次失去生命', '每场战斗中首次失去生命', '每场战斗首次掉血'], ['抽3张牌', '抽取3张牌']],
    '舵盘': [['第3回合开始'], ['获得18点格挡', '得到18点格挡', '给予你18点格挡']],
    '烟雾弥漫': [['每回合你只能打出1张技能牌', '你每回合只能打出1张技能牌', '每回合最多打出1张技能牌', '限制你每回合至多打出1张技能牌']],
    '遭到包围': [['夹击', '处于两侧'], ['背后的敌人对你造成的伤害提高50%', '背后敌人对你造成额外50%伤害', '背后攻击对你多造成50%的伤害', '背后的敌人对你造成的伤害增加50%']],
    '活雾': [['膨胀召唤气态炸弹', '膨胀时召唤气态炸弹', '以膨胀召唤气态炸弹'], ['炸弹会在它自己的下1次行动中爆炸', '炸弹会在自己下1次行动时爆炸', '气态炸弹首次行动时爆炸', '炸弹在首次行动时自爆']],
}


def chinese_number(match):
    digits = '零一二三四五六七八九'
    total = current = 0
    for c in match[0].replace('两', '二'):
        if c in digits:
            current = digits.index(c)
        else:
            total += (current or 1) * {'十': 10, '百': 100, '千': 1000}[c]
            current = 0
    return str(total + current)


def normal(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'[零一二两三四五六七八九十百千]+(?=[点层张次个名费倍金回]|回合)', chinese_number, text)
    text = re.sub(r'(?<=\d)点(?=伤害|格挡|能量|生命)', '', text)
    for old, new in (('血量', '生命'), ('生命值', '生命'), ('全体敌人', '所有敌人'), ('敌方全部单位', '所有敌人'),
                     ('回合结束时', '回合结束'), ('回复', '恢复'), ('获取', '获得'), ('抽取', '抽')):
        text = text.replace(old, new)
    return ''.join(c for c in text if not c.isspace() and (c in '%-+./' or not unicodedata.category(c).startswith('P')))


def primary_facts(term, card, description, details):
    if term in CURATED:
        return CURATED[term]
    if card == '敌人':
        anchor = next((s.split('：', 1)[1] for s in details if s.startswith('被动机制：')), '')
        description = anchor or next((s.split('：', 1)[1] for s in details if s.startswith('行动规律：')), description)
    if card == '卡牌':
        _, sep, effect = description.partition('；')
        if sep:
            description = effect
    description = description.split('可查敌人名或已知招式名看具体效果。')[0]
    return [[x.strip()] for x in re.split('[。；]', description) if len(normal(x)) >= 3]


def grade(text, required):
    if not required:
        return None, []
    sentences = [normal(x) for x in re.split(r'[。！!？?；;\n]', text)]
    # 逐句核对，避免跨句把另一个目标或数值拼成正确事实。
    bits = []
    for alternatives in required:
        found = False
        for ref in alternatives:
            key = normal(ref)
            pattern = re.escape(key)
            if key[0].isdigit():
                pattern = r'(?<![\d.-])' + pattern
            if key[-1].isdigit():
                pattern += r'(?![\d.])'
            if any(not reply[max(0, match.start()-2):match.start()].endswith(('不', '不会', '不能', '并非', '不是', '无需'))
                   for reply in sentences for match in re.finditer(pattern, reply)):
                found = True
                break
        bits.append(found)
    return all(bits), bits


def build(output):
    fixture = json.loads((ENC / 'tests/fixtures/encyclopedia_queries.json').read_text())
    ranked, batches = ranking(TRACE, fixture, (ENC / 'log/局内百科补全.md').read_text())
    lookup = lookup_module()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix('.partial').open('w') as f:
        for rank, (term, count) in enumerate(ranked, 1):
            reference = []
            variants = []
            for block in re.split(r'\n(?=[^\s])', lookup(term)):
                line, *details = block.splitlines()
                if line.count('|') != 2:
                    continue
                name, category, body = line.split('|')
                if not reference or name == reference[0]['name']:
                    reference.append({'name': name, 'category': category, 'text': block})
                    facts = primary_facts(term, category, body, [s.strip() for s in details])
                    if facts:
                        variants.append(facts)
            # 无完整匹配的查词仍占一题，保留模型回答等待人工复核；不计为正确或错误。
            for v in variants:
                assert all(normal(x) for group in v for x in group)
            write_line(f, {'id': f'内化/{rank:03}', 'term': term, 'count': count, 'reference': reference, 'rubrics': variants,
                               'in_fixture': term in fixture['queries']})
    output.with_suffix('.partial').replace(output)
    print(json.dumps(batches, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'internal.jsonl')
    build(p.parse_args().output)
