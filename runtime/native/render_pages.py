"""从公开 frame 直接填充现有 Page 布局；缺失正文明确记录，不恢复隐藏状态。"""

from release_config import path as release_path

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMBAT = release_path('RENDER_PAGES_LOCAL_COMBAT_27B', 'local/training-27b')
sys.path.insert(0, str(COMBAT))


def cost_text(features, obs_format):
    energy = 'X' if features[1] == 1 else str(round(features[0]))
    text = f'费用{energy}'
    if obs_format >= 20 and (features[1] == 2 or features[2] >= 0):
        stars = 'X' if features[1] == 2 else str(round(features[2]))
        text += f'|辉星费用{stars}'
    return text


def intent_text(encoded):
    damage, hits, flags = encoded
    labels = ('攻击类', '增益', '减益／塞牌', '防御', '治疗／召唤', '眩晕／睡眠／逃跑', '其他')
    parts = [labels[i] for i, present in enumerate(flags) if present]
    if flags[0] and hits > 0:
        parts[0] = f'攻击{damage:g}×{hits:g}'
    return ' + '.join(parts) or '无'


def main():
    from scripts.combat_turn_preview import Page

    vocab = (ROOT / 'upstream/game-v0.111.0/engine/catalog/vocab.txt').read_text().splitlines()
    names = {}
    for category, filename in (
        ('CARD', 'cards'), ('RELIC', 'relics'), ('POTION', 'potions'),
        ('POWER', 'powers'), ('ORB', 'orbs'), ('MONSTER', 'monsters'),
        ('ENCHANTMENT', 'enchantments'), ('AFFLICTION', 'afflictions'),
        ('CHARACTER', 'characters'),
    ):
        data = json.loads((ROOT / f'out/game/res/localization/zhs/{filename}.json').read_text())
        for key, value in data.items():
            if key.endswith(('.title', '.name')):
                names[category + '.' + key.rsplit('.', 1)[0]] = value
    # 原生分节敌人共用本地化名；临时力量状态采用来源卡名。
    for segment in ('FRONT', 'MIDDLE', 'BACK'):
        names[f'MONSTER.DECIMILLIPEDE_SEGMENT_{segment}'] = names['MONSTER.DECIMILLIPEDE_SEGMENT']
    names['POWER.DARK_SHACKLES_POWER'] = names['CARD.DARK_SHACKLES']
    names['STAT:STARS'] = '辉星'
    missing_names = collections.Counter()
    version = json.loads((ROOT / 'out/game-version.json').read_text())['version']
    role_names = {'DEFECT': '故障机器人', 'REGENT': '储君', 'SILENT': '静默猎手'}

    def name(vid):
        key = vocab[int(vid)]
        if key not in names:
            missing_names[key] += 1
            return f'未接名称（编号{vid}）'
        return names[key]

    def card(ti, tf):
        title = name(ti[1]) + ('+' + str(round(tf[3])) if tf[3] else '')
        if ti[4]:
            title += f'|附魔: {name(ti[4])}×{round(tf[13])}'
        return title

    target = ROOT / 'out/pages'
    target.mkdir(exist_ok=True)
    audit = {}
    for trace in sorted((ROOT / 'out/traces').glob('*.jsonl')):
        counts = collections.Counter()
        rendered = failed = combat = 0
        previous_combat = False
        battle_key = None
        start_hp = 0
        with (target / (trace.stem + '.txt')).open('w') as output, trace.open() as source:
            for line in source:
                row = json.loads(line)
                counts[row['decision']] += 1
                if not row['in_combat']:
                    previous_combat = False
                    continue
                combat += 1
                o, c = row['observation'], row['compact']
                hp, maxhp = c['pl']['hp'], c['pl']['m']
                current_key = (c['g'][0], c['g'][1], o['header'][12])
                if not previous_combat or current_key != battle_key:
                    start_hp = o['extra'].get('combat', {}).get('hp', hp)
                battle_key = current_key
                previous_combat = True
                global_feats = next(f for t, f in zip(o['tok_ints'], o['tok_feats']) if t[0] == 1)
                fields = {
                    '生命': f'{hp}/{maxhp}|格挡{c["pl"]["b"]}',
                    '能量': f'{c["g"][5]}/{c["g"][6]}|辉星{round(global_feats[8])}',
                    '金币': str(c['g'][4]),
                    '药水': f'（{len(c["pot"])}/{round(global_feats[11])}）: '
                    + ('、'.join(f'{slot + 1}.{name(vid)}' for vid, slot in c['pot']) or '无'),
                    '充能球': f'（{len(c.get("orb", []))}/{c.get("os", 0)}槽）: '
                    + '、'.join(f'{name(vid)}|被动{passive}|激发{evoke}' for vid, passive, evoke in c.get('orb', [])),
                    '遗物': '、'.join(name(vid) + (f'×{count}' if count >= 0 else '') for vid, count in c['rel']),
                }
                hand = []
                piles = {k: collections.Counter() for k in ('抽牌（无序）', '弃牌', '消耗')}
                pins = []
                for ti, tf in zip(o['tok_ints'], o['tok_feats']):
                    if ti[0] != 4:
                        continue
                    title = card(ti, tf)
                    if ti[2] == 3:
                        hand.append(f'{title}|{cost_text(tf, o["header"][0])}|伤害{tf[16]:g}|格挡{tf[17]:g} [动态正文待接]')
                    elif ti[2] in (4, 5, 6):
                        piles[{4: '抽牌（无序）', 5: '弃牌', 6: '消耗'}[ti[2]]][title] += 1
                    elif ti[2] in (16, 17, 18):
                        pins.append(title)
                if pins:
                    fields['已知置顶'] = '、'.join(pins)
                raw_enemy_feats = [f for t, f in zip(o['tok_ints'], o['tok_feats']) if t[0] == 2 and t[2] == 2]
                fields['敌方攻击合计'] = f'{sum(f[8] for f in raw_enemy_feats):g}'
                enemies = {
                    index: f'{name(e["n"])}|生命{e["hp"]}/{e["m"]}|格挡{e["b"]}|状态:'
                    + '、'.join(f'{name(vid)}×{amount}' for vid, amount in e['p'])
                    + '|意图: ' + intent_text(e['it'])
                    + (f'|攻击总量{raw_enemy_feats[index - 1][8]:g}' if e['it'][2][0] else '')
                    for index, e in enumerate(c['en'], 1)
                }
                fields['玩家状态'] = '、'.join(f'{name(vid)}×{amount}' for vid, amount in c['pl']['p'])
                fields['现在结束回合的后果列'] = str(c['pl'].get('et', []))
                action_names = {1: '结束回合', 2: '出牌', 3: '用药', 4: '弃瓶', 5: '选牌', 6: '确认'}
                options = ['候选下标从0起；后果列保留原值，字段定义见原始格式文档。']
                for index, (ci, cf) in enumerate(zip(o['cand_ints'], o['cand_feats'])):
                    objects = [name(o['tok_ints'][ref][1]) for ref in ci[1:3] if ref >= 0]
                    options.append(f'候选{index} {action_names.get(ci[0], "其他选择")} '
                                   + '→'.join(objects) + f'|后果列4–11: {cf[4:12]}')
                page = Page(
                    head=f'{version}|{role_names[trace.stem]}|进阶10|第{c["g"][0] + 1}幕第{c["g"][1]}层',
                    fields=fields, enemies=enemies, hand=hand, piles=piles,
                    hp_lost=max(0, start_hp - hp),
                    last_moves={index: '未接入' for index in enemies},
                    options=tuple(options),
                )
                try:
                    text = page.text(f'第{c["g"][7]}回合', opening=True)
                except (ValueError, KeyError) as error:
                    failed += 1
                    output.write(f'步骤{row["step"]}渲染失败: {error}\n')
                else:
                    rendered += 1
                    output.write(f'\n--- 决策{row["step"]} ---\n{text}\n')
        audit[trace.stem] = {
            'decisions': dict(counts), 'combat_decisions': combat, 'layout_rendered': rendered,
            'failed': failed, 'complete_pages': 0,
            'missing': ['动态卡牌正文与部分派生牌面', '动作工具参数及稳定实例引用', '回合开始与历史触发记录', '意图被编码合并后的细分类别', '附魔效果的动态说明'],
        }
    audit['missing_names'] = dict(missing_names)
    (ROOT / 'out/render-audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
