"""事件机制、真实入场小池和限时成绩明细。"""
from collections import Counter

from rl.combat.encounters import database
from rl.combat.event_pool import DUMMIES, KNIGHT, MERCHANT, PUNCH
from rl.combat.report import ROLE, five, load, pct


def render_events(root, inventory):
    base = root / 'encounters' / 'event-pool'
    mech = load(base / 'mechanics.json', [])
    visits = load(base / 'knight-visits.json', {})
    audit = load(base / 'page-audit.json', [])
    entries = {s: load(base / f'{s}-v1.json', {'entries': []})['entries'] for s in ('train', 'validation')}
    special = (MERCHANT, PUNCH, KNIGHT)
    probes = {k: pct(sum(r['entered'] for r in mech if r['target'] == k), sum(r['target'] == k for r in mech)) for k in special}
    docs = 'third_party/windows_game/src/source/MegaCrit.Sts2.Core.'
    lines = ['### 特殊战斗：机制复核与事件小池', '',
             '| 项目 | 游戏事实及只读出处 | 模拟器结果 |', '|---|---|---|']
    lines.append(f'| 地道组合 | `{docs}Models.Encounters/TunnelerNormal.cs:16–32`：地道虫与啃咬机各一。`{docs}Models.Acts/Hive.cs:71–94`：仅登记地道虫弱战；全事件开战调用未引用地道组合。在当前普通地图／事件中无自然触发条件。 | 仅技术夹具可构造；不入真实池。 |')
    lines.append(f'| 历战假人 | `{docs}Models.Events/BattlewornDummy.cs:37–66,70–116`：三档战斗及成功奖励；`{docs}Models.Monsters/BattleFriendV1.cs:15–35`、`BattleFriendV2.cs:15–35`、`BattleFriendV3.cs:15–35`：单人生命 75／150／300，均不攻击。`{docs}Models.Powers/BattlewornDummyTimeLimitPower.cs:19–34`：敌方回合末倒计时，第 3 次仍未击杀就逃离；事件记挑战失败、无档位奖励，无此机制造成的玩家伤害。 | 三档成功奖励分别为随机药水、随机升级最多两张可升级牌、随机遗物。引擎可把逃离记作战斗胜利，挑战成绩另计。 |')
    lines.append(f'| 商人？？？ | `{docs}Models.Events/FakeMerchant.cs:101–124,147–164`：二幕起、仅单人、有至少 100 金币或持污浊药水才可遇；普通购物不触发战斗。在此事件投药才打。`{docs}Models.Encounters/FakeMerchantEventEncounter.cs:21–27`：战斗固定金币奖励 300，另有地毯和未售遗物。 | 预置污浊药水后，仅执行事件合法投掷选项，未替换敌人：{probes[MERCHANT]}。`sim/env.py:34–45` 默认排除该事件；预置药品的技术样本不入池。 |')
    lines.append(f'| 拳击构装体（事件） | `{docs}Models.Events/PunchOff.cs:42–53,107–139`：总楼层至少 6；「顺走」拿随机遗物，加诅咒「受伤」（不是状态牌「伤口」）；「我能打两个」再按「战斗」，额外遗物和药水。`{docs}Models.Encounters/PunchOffEventEncounter.cs:13–24`：两只拳击构装体。 | 执行战斗分支 {probes[PUNCH]} 进入战斗。`sim/env.py:34–45` 默认排除；`third_party/spire-mentor/sts2-rs/crates/sts2-content/src/events/shared.rs:2006`：当前模拟器发奖后离开，未实现战斗页。 |')
    lines.append(f'| 建筑师 | `{docs}Models.Events/TheArchitect.cs:54,328–355`：保留遭遇定义，当前选项推进至结局／通关。 | 不列为可打战斗，仅留在 90 条审计分母。 |')
    knight = f'核验 {visits.get("sources", 0)} 份整局，见到 {visits.get("counts", {}).get("return_key", 0)} 次交还钥匙'
    lines.append(f'| 神秘骑士 | `{docs}Models.Events/TheLanternKey.cs:22–54`：二幕巢穴「灯火钥匙」，交还不打得 100 金币；留下再选战斗，胜利额外获得任务牌。`{docs}Models.Encounters/KnightsElite.cs:37–43`、`{docs}Models.Monsters/MysteriousKnight.cs:8–15`：事件对手继承三幕骑士团伙第一位连枷骑士，单人版开场额外 6 力量、6 覆甲。 | 事件路径技术验证 {probes[KNIGHT]}。{knight}；原采集策略在这些可见访问都选交还，事件不在默认排除名单。 |')
    lines += ['', '#### 历战假人的限时击杀', '',
              '敌方掉血不用于比较木桩成绩：木桩不攻击，玩家仍可能因自己的牌或诅咒自伤。逐场记录 `killed_in_time`、`rounds_used`、`timed_out` 和引擎结局；分母为可判定真实测量场，接口失败另记。', '',
              '| 档 | 原采集／全部已采 | 诚实 MCTS 限时击杀 | Stable-B-final 限时击杀 | MCTS／4B 击杀回合五数 |',
              '|---|---:|---:|---:|---|']
    results = {s: [load(p) for p in (base / s).glob('*.json')] for s in ('mcts', 'model')}
    for i, k in enumerate(DUMMIES, 1):
        matches = [x for x in inventory if x['encounter'] == k]
        ms = [[r for r in results[s] if r.get('scoring') == 2 and r['encounter'] == k and not r.get('io_error')]
              for s in ('mcts', 'model')]
        wins = [[r for r in rs if r['killed_in_time']] for rs in ms]
        scores = [pct(len(w), len(rs)) for w, rs in zip(wins, ms, strict=True)]
        rounds = [five(r['rounds_used'] for r in w) for w in wins]
        lines.append(f'| 第{i}档 | {sum(x["kind"] == "原采集" for x in matches)}/{len(matches)} | {scores[0]} | {scores[1]} | {rounds[0]}；{rounds[1]} |')
    visible = [all(r['declared_numeric']) for r in audit]
    if visible:
        lines += ['', f'回合页在 {sum(visible)}/{len(visible)} 档公开显示倒计时 3→2→1；`scripts/combat_turn_preview.py:430–448` 生成「倒计时」一行。',
                  '超时的回合页和工具返回显示「限时已到，敌人离开，未击杀」，轨迹 `outcome=timeout`。模拟器内部仍用胜利转入事件结算并压掉档位奖励（`sts2-core/src/run_manager.rs:6032–6047`）。',
                  '事件池 `timed-kill-v1.json` 单列木桩任务；评测先比是否限时击杀，再比较成功样本的用时。RL 奖励只读相同两项：失败为 0，成功为 1／所用回合数。']
    lines += ['', '#### 单列真实事件入场', '',
              '自然轨迹的事件战直接重放；神秘骑士重放整局到已经自然进入的「灯火钥匙」页，再改选开战。验证只取固定验证池已留出的整局，和训练来源整局无重叠。技术夹具中的事件页强制放置和预置药水不计入。', '',
              '| 事件遭遇 | 训练 | 验证 | 训练五角色 | 验证五角色 |', '|---|---:|---:|---|---|']
    names = database()
    for k in (*DUMMIES, 'DENSEVEGETATIONEVENTENCOUNTER', KNIGHT, MERCHANT, PUNCH):
        cs = [Counter(e['character'] for e in entries[s] if e['encounter'] == k) for s in entries]
        by_role = ['／'.join(str(c[r]) for r in ROLE) for c in cs]
        lines.append(f'| {names[k]["name"]} | {cs[0].total()} | {cs[1].total()} | {by_role[0]} | {by_role[1]} |')
    lines += ['', f'合计：训练 {len(entries["train"])}、验证 {len(entries["validation"])}。商人？？？无自然来源入场；拳击事件模拟器不进战。事件池与技术验收数据在 `outputs/combat-rl/probe/encounters/event-pool/`。', '',
              '事件及百科事实逐条对照见[事件战斗知识缺口](事件战斗知识缺口.md)。', '']
    return lines
