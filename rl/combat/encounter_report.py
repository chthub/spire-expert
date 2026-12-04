"""渲染遭遇分层表，原测量写手运行期间独立维护本节。"""
import argparse
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from rl.combat.encounters import ABSTRACT, EVENTS, UNLISTED, database
from rl.combat.event_report import render_events
from rl.combat.report import (
    ROLE,
    damage,
    data,
    entry_of,
    five,
    load,
    model_groups,
    outcome,
)
from rl.combat.rl_pool_report import (
    get_pools,
    map_catalog,
    status_lines,
    train_coverage,
    validation_report,
)

MARK = '## 8. 按遭遇分层的 RL 入场池'
END = '<!-- 遭遇分层报告结束 -->'
WHY = {
    ABSTRACT: '抽象基类，无可实例化的敌人与事件选项；三种设置才是实际战斗',
    'FAKEMERCHANTEVENTENCOUNTER': '事件战；普通采集按未完成事件名单排除',
    UNLISTED: '普通强战配置；当前二幕只列地道虫的弱战，地图不生成地道组合',
    'THEARCHITECTEVENTENCOUNTER': '结局事件的遭遇定义；常规结局选项推进至通关，不进入这场战斗',
    'PUNCHOFFEVENTENCOUNTER': '事件战；普通采集按未完成事件名单排除，同名普通战另计',
    'MYSTERIOUSKNIGHTEVENTENCOUNTER': '事件战；已入池，须选择保留钥匙并开打；自然样本为零不等于不可达',
}


def encounter_groups(root, inv):
    teacher = {(entry_of(x)['key'], x['job']['world_seed']): x for x in data(root / 'mcts') if outcome(x) != 'incomplete'}
    full = model_groups(data(root / 'model'))[1]
    key_by_ref = {(Path(e['source']).stem, e['fight']): e['encounter'] for e in inv}
    results = defaultdict(list)
    for (key, world, temp), group in full.items():
        t = teacher.get((key, world))
        if temp != .2 or t is None:
            continue
        entry = entry_of(t)
        enc = key_by_ref.get((Path(entry['source']).stem, entry['fight']))
        if not enc:
            continue
        best = min(group, key=lambda x: (damage(x), outcome(x) != 'win', x['job']['rep']))
        results[enc].append((mean(map(damage, group))-damage(t), damage(best)-damage(t),
                             sum(outcome(x) == 'win' for x in group), int(outcome(best) == 'win'), int(outcome(t) == 'win')))
    return results


def role_counts(counts):
    return '／'.join(str(counts[r]) for r in ROLE)


def render(root):
    base = root / 'encounters'
    db = database()
    inv_record = load(base / 'inventory.json', {'entries': [], 'uncached': []})
    inv = inv_record['entries']
    fixtures = load(base / 'fixtures.json', [])
    original = [x for x in inv if x['kind'] == '原采集']
    actual, orig = defaultdict(Counter), defaultdict(Counter)
    for records, target in ((inv, actual), (original, orig)):
        for x in records:
            target[x['encounter']][x['character']] += 1
    zero = [t['name'] for k, t in db.items() if not orig[k]]
    lines = [MARK, '', '90 条为覆盖审计分母。训练池可纳入 SFT 的真实入场；验证池永久留出，仅从 80 个地图遭遇抽真实入场。技术夹具不进两池。', '',
             *map_catalog(db), f'原采集 {len(original):,} 场，覆盖 {90-len(zero)}/90 条；原采集无记录：' + '、'.join(zero) + '。',
             '', f'「全部已采」统计已完成且成功回放的整局，共 {len(inv):,} 场；尚无回放索引的整局 {len(inv_record["uncached"])} 份。以下五角色顺序：铁甲战士／静默猎手／故障机器人／储君／亡灵契约师。',
             '', '### 8.1 数据库分类和已有次数', '',
             '| 遭遇 | 所属幕 | 类别 | 原采集 | 全部已采 | 五角色（全部已采） |', '|---|---|---|---:|---:|---|']
    for k, t in db.items():
        lines.append(f'| {t["name"]} | {t["act"]} | {t["category"]} | {orig[k].total()} | {actual[k].total()} | {role_counts(actual[k])} |')
    lines += ['', '分类依据（游戏源码只读核对）：', '',
              '- `gamedb/v0.111.0/encounters.json:1`：数据库记录房型、弱战标志、幕；事件型在地图表外，虽常用普通房型标记，单独列出。',
              '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Acts/Underdocks.cs:66`、`Overgrowth.cs:71`、`Hive.cs:71`、`Glory.cs:67`：四套地图遭遇清单。',
              '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Encounters/BattlewornDummyEventEncounter.cs:5`；`MegaCrit.Sts2.Core.Models.Events/BattlewornDummy.cs:54`：一条抽象基类，事件三个选项分别进入三个实体变体。',
              '- `sim/env.py:34`：默认排除商人？？？与拳击构装体的事件来源。',
              '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Acts/Hive.cs:94`；`MegaCrit.Sts2.Core.Models.Encounters/TunnelerNormal.cs:8`：二幕有地道虫弱战，地道组合定义不在地图池。',
              '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Events/TheArchitect.cs:54,328,349`：登记了建筑师遭遇，结局选项实际送达通关。',
              '- `third_party/windows_game/src/source/MegaCrit.Sts2.Core.Models.Events/FakeMerchant.cs:101,164`、`PunchOff.cs:36,138`、`TheLanternKey.cs:24,41,54`：商人战从二幕起且要抛出特定药水；拳击战属暗港事件；神秘骑士由保留钥匙后进入。', '',
              '| 原采集未见的遭遇 | 来历 |', '|---|---|']
    for k, why in WHY.items():
        lines.append(f'| {db[k]["name"]} | {why} |')
    lines += ['', '### 8.2 RL 训练池与验证池', '']
    train, val = get_pools(root)
    train_coverage(lines, train, val, db)
    validation_report(lines, root, val, db)
    lines += ['', '### 8.3 指定遭遇开战', '',
              '在同一幕、尽量同房型且贴近实际入场楼层的真实对局上测试。常规战用引擎重建指定敌群，保留整局主牌组和附魔、遗物和药水，并检查开场生命和药栏；开场手牌、触发与遗物计数不视为精确移植。事件用合法选项实开战，并核验目标遭遇。', '',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/lib.rs:4716`、`sts2-wire/src/scenario.rs:280`：按遭遇 ID、牌组、生命、遗物、药水构建带开场手牌和意图的战斗。',
              '- `third_party/spire-mentor/sts2-rs/crates/sts2-py/src/run_manager.rs:1244,1326`：分别把构建战斗装回整局、把整局停在指定事件的第一页。', '',
              '| 类别或例外 | 两次构造均通过／尝试 | 失败原因 |', '|---|---:|---|']
    tests = defaultdict(list)
    for r in fixtures:
        k = r['encounter']
        if k in {'FAKEMERCHANTEVENTENCOUNTER', 'MYSTERIOUSKNIGHTEVENTENCOUNTER', 'PUNCHOFFEVENTENCOUNTER'}:
            continue  # 三场的事件链验证在下表单列。
        t = db[k]
        tests[t['name'] if k in EVENTS or k == UNLISTED else t['category']].append(r)
    for name, xs in tests.items():
        fails = Counter(x['failure'] for x in xs if not x['ok'])
        # 不把 API 返回的内部英文标识当作显示名称。
        labels = '；'.join(f'{k}（{v}）' for k, v in fails.items()) or '—'
        lines.append(f'| {name} | {sum(x["ok"] for x in xs)}/{len(xs)} | {labels} |')
    lines += ['', '技术夹具不占真实配额。历战假人抽象基类无可构造战斗；仅测试三个实体变体。', '',
              *render_events(root, inv), '### 8.4 原 300 池按遭遇的配对差', '']
    scored = (root / 'model' / 'batch.json').exists() and (root / 'mcts' / 'batch.json').exists()
    if scored:
        pairs = encounter_groups(root, inv)
        lines += ['温度 0.2，按模型 K=8 均值减老师的平均战损差降序。配对单元为入场×世界；低于 4 个配对单元标「小样本」。', '',
                  '| 遭遇 | 配对单元 | 均值差 | 组均值差五数 | 最低战损差五数 | 模型胜／8K | 最低战损轨迹胜／K | 老师胜／K |', '|---|---:|---:|---|---|---:|---:|---:|']
        for k, xs in sorted(pairs.items(), key=lambda p: -mean(x[0] for x in p[1])):
            a, b, m, best, t = zip(*xs, strict=True)
            n = len(xs)
            tag = '（小样本）' if n < 4 else ''
            lines.append(f'| {db[k]["name"]} | {n}{tag} | {mean(a):+.2f} | {five(a)} | {five(b)} | {sum(m)}/{8*n} | {sum(best)}/{n} | {sum(t)}/{n} |')
    else:
        lines += ['主批仍在运行；陪跑进程在两侧批次落盘后从已有轨迹生成本表，不重跑测量。']
    lines += ['', '### 8.5 批次与产物', '']
    for task in ('collect', 'directed', 'freeze', 'fixtures', 'report'):
        p = base / f'{task}.pid'
        if p.exists():
            lines.append(f'- `{task}`：PID {p.read_text().strip()}，`outputs/combat-rl/probe/encounters/{task}.log`。')
    lines.extend(status_lines(root, 'outputs/combat-rl/probe/encounters/rl-split'))
    lines += ['', '两池清单在 `outputs/combat-rl/probe/encounters/rl-split/`：`train-v1.json`、`validation-v1.json`；逐场基线在 `mcts/`。技术夹具见上一层的 `fixtures.json`。', '', END, '']
    return '\n'.join(lines)


def merge(text, section):
    if MARK in text and END in text:
        start = text.index(MARK)
        end = text.index(END, start) + len(END)
        return text[:start] + section.rstrip() + text[end:]
    anchor = '## 运行与续跑'
    if anchor in text:
        return text.replace(anchor, section + '\n' + anchor, 1)
    return text.rstrip() + '\n\n' + section


def update_report(path, section):
    temp = path.with_name(f'.encounter-report-{os.getpid()}.tmp')
    original = path.read_text()
    result = merge(original, section)
    if original == result:
        return
    temp.write_text(result)
    if original == path.read_text():
        temp.replace(path)
    else:
        temp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('report', type=Path)
    p.add_argument('--watch', action='store_true')
    args = p.parse_args()
    base = args.root / 'encounters'
    signature = None
    section = ''
    while True:
        latest = tuple((p.stat().st_mtime_ns if p.exists() else 0) for p in (
            base / 'inventory.json', base / 'pool-v1.json', base / 'selected-real.json', base / 'fixtures.json',
            base / 'collect.done.json', args.root / 'model' / 'batch.json', args.root / 'mcts' / 'batch.json',
            base / 'directed.done.json', base / 'rl-split' / 'train-v1.json', base / 'rl-split' / 'train-candidates.json',
            base / 'rl-split' / 'validation-v1.json', base / 'rl-split' / 'mcts' / 'batch.json',
            base / 'rl-split' / 'mcts' / 'metrics', base / 'rl-split' / 'directed-3900.done.json'))
        events = base / 'event-pool'
        latest += tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in (
            events / 'mechanics.json', events / 'knight-visits.json', events / 'page-audit.json',
            events / 'train-v1.json', events / 'validation-v1.json', events / 'mcts', events / 'model'))
        if signature != latest:
            section = render(args.root)
            partial = base / f'.section-8-{os.getpid()}.tmp'
            partial.write_text(section)
            partial.replace(base / 'section-8.md')
            signature = latest
        update_report(args.report, section)
        if not args.watch or (all(latest[i] for i in (4, 5, 6, 7, 8, 10, 11, 13)) and (args.root / 'sources.done').exists()):
            break
        time.sleep(15)


if __name__ == '__main__':
    main()
