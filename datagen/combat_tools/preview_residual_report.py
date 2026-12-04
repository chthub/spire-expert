"""汇总已逐项重放的牌面数值差，基线与改动分开记。"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from datagen.combat_tools.collect import rows

FIXED_PREFIX = {'COMPILE_DRIVER', 'DAGGER_THROW', 'FTL', 'POMMEL_STRIKE'}


def classify(r):
    if r['current'] is None and r['pos']:
        return '序列中途：该项不再有可配对的牌面值'
    card = r['card']
    if card == 'SWEEPING_GAZE':
        return '预览错误：随机回退误用玩家估值（已改奥斯提单目标／多目标不出估值）'
    if card == 'MISERY':
        return '归因：单体首击和复制负面效果触发的额外伤害混入（已限主目标预览）'
    if card == 'OMNISLICE':
        return '预览错误：跨主目标试打的溅射值覆盖主击（已限主目标预览）'
    if r['random_preview'] and card in FIXED_PREFIX:
        return '预览错误：确定首击因随机后缀被回退（已改为保留首击）'
    if r['random_preview']:
        if r['current'] == r['observed'][0] * 2 or r['observed'][0] == r['current'] * 2:
            return '随机回退：估值与首条结算相差两倍；倍增来源待逐项确认'
        return '随机回退：对比了未验证的牌面估值与真实抽样结果'
    return '未确认'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    seq = rows(args.input)
    corpus = next(seq)
    old, reasons, cards = Counter(), Counter(), defaultdict(Counter)
    for r in seq:
        old[r['reason']] += 1
        if r['reason'].startswith('待核对'):
            reason = classify(r)
            reasons[reason] += 1
            cards[r['name']][reason] += 1
    checked = sum(reasons.values())
    totals = [('全量冻结来源', f'{corpus["runs"]:,} 局／{corpus["stats"]["可比牌面数值"]:,} 个可配对数值'),
              ('原口径待核对', str(checked))]
    lines = ['# 牌面数值残差：路线截批全量', '', '覆盖隔离额外回合标记前的冻结训练来源，牌名合并同名异角色卡。', '',
             '| 指标 | 数值 |', '|---|---:|', *(f'| {k} | {v} |' for k, v in totals), '',
             '## 基线分类', '', '| 旧口径 | 数量 |', '|---|---:|', *(f'| {k} | {n} |' for k, n in old.most_common()), '',
             '## 待核对项重新分类', '', '| 原因 | 数量 |', '|---|---:|', *(f'| {k} | {n} |' for k, n in reasons.most_common()), '',
             '| 牌名 | 数量 | 原因 |', '|---|---:|---|']
    for name, cnt in sorted(cards.items(), key=lambda kv: (-kv[1].total(), kv[0]))[:20]:
        lines.append(f'| {name} | {cnt.total()} | ' + '；'.join(f'{k} ×{n}' for k, n in cnt.most_common()) + ' |')
    lines.extend(('', '基线来自原缓存计数，并逐回合核对达到相同计数；改动未回写第一阶段。随机回退的大类来自公开预览状态，倍增来源未逐项假定。',
                  '明细：`outputs/combat-tools/v1/preview-residuals.jsonl`。表中的修订不等同于修订后的全量重计。'))
    args.output.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
