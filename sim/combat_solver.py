"""整场战斗求解器（上帝视角，仅供诊断与上限评估）。

NOSL 声明：本模块直接在原生 `CombatState` 的复制上推演，使用状态里真实的抽牌顺序与随机数状态，
属于上帝视角。它只能用于战斗上限诊断、反事实评估与工程验证；不得进入任何模型输入、训练标签
或正式评测路径。是否用它给战略决策打标签由用户另行决定。

算法对照 CombatSolver（github.com/Torch1230/CombatSolver，MIT）的 `CombatBeamSolver`：
- 按回合层展开：同一回合内按出牌深度逐层展开，每层保留 Beam 宽度个节点；所有“结束回合／跨回合”子节点
  收进回合末集合，回合末再按 Beam 宽度保留，作为下一回合的前沿；无固定回合数或洗牌次数上限。
- 节点评分（中途排序）与最终路线比较（字典序）照搬 CombatSolver 的分量与优先级，见
  `docs/整场战斗求解器设计.md` 的对照表。
- 状态合并：同一完整状态（含随机数游标与牌堆顺序）只保留非支配标签；同回合内容相同的牌只展开一张。
- 循环检测：跨回合无进展超过 max(16, 2×牌库轮转回合数) 剪掉；回合层节点预算按剩余保留层数分配。
- 默认不用药水；药水模式（`evaluate_potions`）在无药基线之上逐瓶评估省下的生命。
- 遇到引擎拒绝的动作或异常时抛 `SolverUnsupported`，不把未推完的模拟当胜利。

只读取原生状态的复制（`copy.copy`），不经 `state_to_dict`→`state_from_dict` 重建。
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import sts2_rs

_rs: Any = sts2_rs  # 绑定模块无完整类型存根

Action = dict[str, Any]

# ---- CombatSolver 权重（src/Search/SolverWeights.cs） ----
DEATH_PENALTY = -1_000_000_000_000.0
VICTORY_BONUS = 10_000_000_000.0
W_HP = 30_000.0
W_ENEMY_HP = -10_000.0
W_ACTION = -1.0
W_CLUTTER = -8_000.0
W_VULN_MULT = 5_000.0
W_VULN_OFF_TARGET = 1_000.0
VULN_WINDOW_CAP = 24
CURRENT_ENERGY_CAP = 6
CURRENT_ENERGY_VALUE = 60_000.0
PERSISTENT_BUFF_CAP_BOSS, PERSISTENT_BUFF_VALUE_BOSS = 32, 50_000.0
PERSISTENT_BUFF_CAP, PERSISTENT_BUFF_VALUE = 4, 150_000.0
ENEMY_STRENGTH_SUPPRESSION_CAP = 16
ENEMY_WEAK_TURNS_CAP = 16
STRENGTH_HORIZON, STRENGTH_HORIZON_BOSS = 4, 8
WEAK_HP_SAVED, WEAK_HP_SAVED_BOSS = 1, 2
DEATH_SAVE_PREMIUM_PERCENT = 900
SETUP_VALUE_HORIZON_TURNS = 16
MIN_TURN_LAYER_NODES = 500
NO_VICTORY_ESCALATION_FACTOR = 2
MAX_NO_VICTORY_ESCALATIONS = 2
MAX_ESCALATED_BEAM = 512
MAX_WIDEN_BEAM = 2048
# 药水机会成本（PotionValuationRegistry.cs / SolverWeights.PotionMinimumHpSaved）
POTION_MIN_HP_SAVED = 9
POTION_ELEVATED_HP_SAVED = (POTION_MIN_HP_SAVED * 3 + 1) // 2
POTION_HIGH_HP_SAVED = POTION_MIN_HP_SAVED * 2
POTION_HIGH = frozenset({"GLOWWATER_POTION", "SWIFT_POTION", "GAMBLERS_BREW", "DUPLICATOR", "OROBIC_ACID",
                         "POT_OF_GHOULS"})
POTION_ELEVATED = frozenset({"DISTILLED_CHAOS", "CLARITY", "RADIANT_TINCTURE", "CURE_ALL", "LIQUID_MEMORIES",
                             "BOTTLED_POTENTIAL", "TOUCH_OF_INSANITY"})
POTION_TOKEN = frozenset({"POTION_SHAPED_ROCK"})
# 战后治疗遗物（ActEndingBossPolicy.PostCombatRelicHealProfile；数值取 gamedb v0.111.0）
UNCONDITIONAL_POST_HEAL = {"BURNING_BLOOD": 6, "BLACK_BLOOD": 12}
DEATH_SAVE_POTIONS = frozenset({"FAIRY_IN_A_BOTTLE"})
DEATH_SAVE_RELICS = frozenset({"LIZARD_TAIL"})
STAT_BUFFS = frozenset({"STRENGTH", "DEXTERITY", "FOCUS"})
DELAYED_DAMAGE_VALUE = 10_000.0
FUTURE_RESOURCE_VALUE = 10_000.0
# 下回合资源（CombatBeamSolver.StateEvaluation futureResourceValue 的权重）
FUTURE_RESOURCES = {"ENERGY_NEXT_TURN": 16, "DRAW_CARDS_NEXT_TURN": 8, "STAR_NEXT_TURN": 8, "RETAIN_HAND": 4}
# 一次性或本回合即失效的增益，不算持续成长
TRANSIENT_BUFFS = frozenset({"VIGOR", "BLOCK_NEXT_TURN", "ENERGY_NEXT_TURN", "DRAW_CARDS_NEXT_TURN",
                             "STAR_NEXT_TURN", "RETAIN_HAND", "SUMMON_NEXT_TURN", "BUFFER", "INTANGIBLE"})


def _load_buff_powers() -> frozenset[str]:
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "gamedb/v0.111.0/powers.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else list(data.values())
    return frozenset(p["id"] for p in items if p.get("type") == "Buff") - TRANSIENT_BUFFS - STAT_BUFFS


PERSISTENT_BUFFS = _load_buff_powers()

END_TURN: Action = {"action": "end_turn"}


class SolverUnsupported(RuntimeError):
    """引擎拒绝动作或抛出异常：求解器停在不支持的边界，不给出结果。"""


@dataclass(frozen=True)
class Budget:
    """搜索预算；字段与 CombatSolver 的 SolverSearchProfile 一一对应。"""

    beam_width: int = 60
    max_expanded: int = 120_000
    max_card_branches: int = 32
    max_pile_choice_branches: int = 18
    max_hand_choice_branches: int = 24
    time_limit_s: float = 120.0
    portfolio: bool = True
    escalation: bool = True
    # 每个战术状态（牌堆无序、去随机数游标的内容键）在一次保留中最多占几个席位（OrderedPileVariantsPerTacticalState）
    ordered_variants: int = 24
    # 扩展项：用剩余预算按 Beam ×2 继续重搜（CombatSolver 没有此步，默认关闭）
    widen: bool = False


PRESETS: dict[str, Budget] = {
    "low": Budget(45, 60_000, 24, 12, 16, 60.0),
    "medium": Budget(60, 120_000, 32, 18, 24, 120.0),
    "high": Budget(90, 250_000, 48, 28, 36, 180.0),
    "very_high": Budget(135, 500_000, 72, 42, 54, 300.0),
}


@dataclass(frozen=True)
class FightContext:
    """根冻结的战斗环境：首领回血政策与战后治疗遗物（CombatRootSnapshot 的对应项）。"""

    relief: str = "none"  # none | act_clear | run_ending
    is_boss: bool = False
    post_combat_heal: int = 0


@dataclass
class RouteStep:
    turn: int
    action: Action
    run_action: Action
    label: str
    hp_after: int
    hash_after: int


@dataclass
class SolveResult:
    route: list[RouteStep]
    won: bool
    complete: bool
    only_death: bool
    initial_hp: int
    initial_max_hp: int
    final_hp: int
    final_max_hp: int
    hp_loss: int
    battle_hp_lost: int
    strategic_deficit: int
    ended_turn: int | None
    potions_used: list[str]
    death_saves: int
    stats: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        data = asdict(self)
        data["route"] = [asdict(step) for step in self.route]
        return data


def potion_strategic_cost(potion_id: str) -> int:
    """CombatSolver 的药水战略成本（省下这么多生命才值得喝）。"""
    if potion_id in POTION_TOKEN:
        return 0
    if potion_id in POTION_HIGH:
        return POTION_HIGH_HP_SAVED
    if potion_id in POTION_ELEVATED:
        return POTION_ELEVATED_HP_SAVED
    return POTION_MIN_HP_SAVED


def relief_scale(relief: str) -> int | None:
    """回复生命的折算倍数（RawHpRequiredForPersistentValue）；None 表示终局后不再有价值。"""
    return {"none": 1, "act_clear": 5, "run_ending": None}[relief]


def persistent_value(recovered: int, relief: str) -> int:
    scale = relief_scale(relief)
    if recovered <= 0 or scale is None:
        return 0
    return recovered // scale


def strategic_deficit(cum_lost: int, max_hp_deficit: int, recovered: int, relief: str,
                      death_save_restored: int = 0) -> int:
    """ActEndingBossPolicy.StrategicHpDeficit。"""
    premium = max(0, death_save_restored) * DEATH_SAVE_PREMIUM_PERCENT // 100
    return cum_lost + max_hp_deficit - persistent_value(recovered - death_save_restored, relief) + premium


def to_run_action(action: Action) -> Action:
    """战斗动作 → RunManager 动作；选择统一走原子 selection 接口。"""
    kind = action["action"]
    if kind == "play":
        return {"action": "play_card", "hand_idx": action["card_index"], "target_index": action.get("target_index")}
    if kind in ("drink_potion", "potion"):
        return {"action": "drink_potion", "potion_slot": action["slot"], "target_index": action.get("target_index")}
    if kind == "choose":
        selection = action.get("selection")
        if selection is None:
            selection = [action["index"]]
        # 单选／跳过与 CombatState.apply 同为增量语义（多选牌逐张累积），多张一次给出时走原子接口。
        if len(selection) <= 1:
            return {"action": "combat_resolve_choice", "option": selection[0] if selection else None}
        return {"action": "combat_resolve_choice_selection", "selection": list(selection)}
    if kind == "end_turn":
        return {"action": "end_turn"}
    raise SolverUnsupported(f"求解器不支持的战斗动作: {action}")


def _apply(cs: Any, action: Action) -> str:
    """引擎推进一步；测试可替换此函数模拟不支持的语义。"""
    return cs.apply_step(action)


def _card_key(card: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in card.items() if k != "stable_idx"}, sort_keys=True)


def _amount(powers: Iterable[dict[str, Any]], power_id: str) -> int:
    for power in powers:
        if power.get("id", power.get("name")) == power_id:
            return int(power.get("amount", 0))
    return 0


@dataclass
class _Obs:
    hp: int
    max_hp: int
    block: int
    energy: int
    round: int
    pending: bool
    enemy_hp: int
    enemy_block: int
    alive: int
    vuln: int
    focus_vuln: int
    enemy_weak: int
    enemy_strength: int
    buff: int
    delayed: int
    future: int
    clutter: int
    deck_size: int
    over: bool
    player_dead: bool


# 瀑布巨兽死后进入蒸汽喷发阶段，引擎把生命设成 999,999,999 的哨兵值
STEAM_ERUPTION_SENTINEL_HP = 100_000_000
# 实验体后续形态生命（普通／进阶 8 起），见 `sts2_core::monsters::test_subject`
TEST_SUBJECT_FORMS = {100: (200, 300), 111: (212, 313)}
TEST_SUBJECT_SECOND_FORMS = {200: 300, 212: 313}


def _pending_enemy_hp(enemy_rows: list[tuple[Any, ...]]) -> int:
    """CombatSolver `EffectiveEnemyHp` 的另外两项：实验体剩余形态的生命、复活中敌人的生命。

    - 实验体（带适应能力时还会复活）：第一形态再计第二、三形态生命，第二形态再计第三形态生命；
      死后等待复活的尸体同样计入。
    - 复活中的敌人：生命为 0 但带幻象能力的计最大生命；残杀千足虫的一段死亡后，只要还有带接续能力的
      其他段存活，计其接续数值（复活时的生命）。
    """
    extra = 0
    reattach_alive = [_amount(p, "REATTACH") > 0 and alive for _hp, _b, alive, p, kind, _m in enemy_rows
                      if str(kind).startswith("DecimillipedeSegment")]
    for index, (hp, _block, is_alive, powers, kind, max_hp) in enumerate(enemy_rows):
        if kind == "TestSubject" and _amount(powers, "ADAPTABLE") > 0:
            if max_hp in TEST_SUBJECT_FORMS:
                extra += sum(TEST_SUBJECT_FORMS[max_hp])
            elif max_hp in TEST_SUBJECT_SECOND_FORMS:
                extra += TEST_SUBJECT_SECOND_FORMS[max_hp]
            continue
        if is_alive or hp > 0:
            continue
        if _amount(powers, "ILLUSION") > 0:
            extra += max(0, max_hp)
        elif str(kind).startswith("DecimillipedeSegment") and _amount(powers, "REATTACH") > 0:
            segments = [i for i, row in enumerate(enemy_rows) if str(row[4]).startswith("DecimillipedeSegment")]
            others = [reattach_alive[segments.index(i)] for i in segments if i != index]
            if any(others):
                extra += _amount(powers, "REATTACH")
    return extra


def _observe(cs: Any) -> _Obs:
    over = bool(cs.terminal_value()[0])
    st = cs.get_state()
    if "player" in st and "enemies" in st:
        player, enemies, rnd, pending = st["player"], st["enemies"], st["round"], False
        hand = st.get("hand", [])
        clutter = sum(1 for c in hand if c.get("type") in ("Status", "Curse"))
        deck_size = len(hand) + st.get("draw_pile_count", 0) + st.get("discard_pile_count", 0)
        enemy_rows = [(e["hp"], e["block"], bool(e["is_alive"]), e.get("powers", []), e.get("id", ""),
                       int(e.get("max_hp", 0))) for e in enemies]
    else:
        d = _rs.state_to_dict(cs)
        player, rnd, pending = d["player"], d["round"], cs.pending_choice() is not None
        deck = d.get("deck", {})
        piles = [deck.get("hand", []), deck.get("draw_pile", []), deck.get("discard_pile", [])]
        clutter = sum(1 for pile in piles for c in pile if c.get("kind") in ("status", "curse"))
        deck_size = sum(len(p) for p in piles)
        enemy_rows = [(e["hp"], e["block"], not e.get("is_dead") and not e.get("is_escaped") and e["hp"] > 0,
                       e.get("powers", []), e.get("kind", ""), int(e.get("max_hp", 0))) for e in d["encounter"]]
    enemy_hp = enemy_block = alive = vuln = enemy_weak = enemy_strength = delayed = 0
    focus_vuln = 0
    focus_hp = None
    for hp, block, is_alive, powers, _kind, _max_hp in enemy_rows:
        if hp >= STEAM_ERUPTION_SENTINEL_HP:
            # 瀑布巨兽蒸汽喷发阶段：生命是哨兵值，有效生命计 0（CombatSolver EffectiveEnemyHp）
            continue
        if not is_alive:
            continue
        alive += 1
        enemy_hp += max(0, hp)
        enemy_block += max(0, block)
        v = _amount(powers, "VULNERABLE")
        vuln += v
        enemy_weak += _amount(powers, "WEAK")
        enemy_strength += _amount(powers, "STRENGTH")
        doom = min(max(0, hp), max(0, _amount(powers, "DOOM")))
        doom_progress = min(hp, doom * doom // hp) if hp > 0 else 0
        delayed += max(0, _amount(powers, "POISON")) + max(0, _amount(powers, "DEMISE")) + doom_progress
        # ThreatFocus 近似：剩余生命最低的存活敌人为集火目标。
        if focus_hp is None or hp < focus_hp:
            focus_hp, focus_vuln = hp, v
    enemy_hp += _pending_enemy_hp(enemy_rows)
    ppowers = player.get("powers", [])
    buff = sum(max(0, _amount(ppowers, p)) for p in STAT_BUFFS)
    buff += 2 * sum(1 for p in ppowers if p.get("id", p.get("name")) in PERSISTENT_BUFFS and p.get("amount", 0) > 0)
    future = sum(weight * max(0, _amount(ppowers, pid)) for pid, weight in FUTURE_RESOURCES.items())
    delayed += max(0, _amount(ppowers, "SLEIGHT_OF_FLESH"))
    hp = int(player["hp"])
    return _Obs(hp=hp, max_hp=int(player["max_hp"]), block=int(player.get("block", 0)),
                energy=int(player.get("energy", 0)), round=int(rnd), pending=pending, enemy_hp=enemy_hp,
                enemy_block=enemy_block, alive=alive, vuln=vuln, focus_vuln=focus_vuln, enemy_weak=enemy_weak,
                enemy_strength=enemy_strength, buff=buff, delayed=delayed, future=future, clutter=clutter, deck_size=deck_size, over=over,
                player_dead=hp <= 0)


_EMPTY_OBS = _Obs(hp=0, max_hp=0, block=0, energy=0, round=0, pending=False, enemy_hp=0, enemy_block=0, alive=0,
                  vuln=0, focus_vuln=0, enemy_weak=0, enemy_strength=0, buff=0, delayed=0, future=0, clutter=0,
                  deck_size=0, over=False, player_dead=False)


class _Node:
    __slots__ = (
        "action",
        "best_alive",
        "best_buff",
        "best_enemy_hp",
        "cs",
        "cum_lost",
        "dead",
        "death_save_restored",
        "death_saves",
        "explicit_potions",
        "key",
        "label",
        "n_actions",
        "no_progress",
        "obs",
        "parent",
        "potion_cost",
        "potion_ids",
        "proj_hp",
        "recovered",
        "score",
        "terminal",
        "tkey",
        "turn",
        "won",
    )

    def __init__(self) -> None:
        self.parent: _Node | None = None
        self.action: Action | None = None
        self.label = ""
        self.potion_ids: tuple[str, ...] = ()
        self.cs: Any = None
        self.obs: _Obs = _EMPTY_OBS
        self.turn = self.n_actions = self.explicit_potions = self.potion_cost = 0
        self.cum_lost = self.recovered = self.proj_hp = self.death_saves = self.death_save_restored = 0
        self.best_enemy_hp = self.best_alive = self.best_buff = self.no_progress = 0
        self.key = self.tkey = 0
        self.score = 0.0
        self.won = self.dead = self.terminal = False

    @property
    def survives(self) -> bool:
        return not self.dead and self.proj_hp > 0


@dataclass
class _Member:
    width: int
    mode: str = "normal"  # normal | band | base


class _Search:
    """一次求解（可含多成员组合与无胜升级），共用节点与时间账本。"""

    def __init__(self, root_cs: Any, budget: Budget, context: FightContext, allow_potions: bool | Iterable[int],
                 max_potion_uses: int | None, deadline: float) -> None:
        if root_cs.terminal_value()[0]:
            raise SolverUnsupported("根状态已经结束")
        if getattr(root_cs, "coop_joint_acting", None) is not None:
            raise SolverUnsupported("不支持联机战斗")
        self.budget = budget
        self.context = context
        if allow_potions is True:
            self.potion_slots: frozenset[int] | None = None
            self.potions_enabled = True
        elif allow_potions is False:
            self.potion_slots, self.potions_enabled = frozenset(), False
        else:
            self.potion_slots, self.potions_enabled = frozenset(allow_potions), True
        self.max_potion_uses = max_potion_uses
        self.deadline = deadline
        self.expanded = 0
        self.transitions = 0
        self.stand_pat_cache: dict[int, int] = {}
        d = _rs.state_to_dict(root_cs)
        player = d["player"]
        self.track_death_saves = bool(
            DEATH_SAVE_POTIONS & {p for p in player.get("potions", []) if p}
            or DEATH_SAVE_RELICS & {r.get("id") for r in player.get("relics", [])})
        root = _Node()
        root.cs = copy.copy(root_cs)
        root.obs = _observe(root.cs)
        self.initial_hp = root.obs.hp
        self.initial_max_hp = root.obs.max_hp
        self.root_round = root.obs.round
        root.turn = root.obs.round
        root.n_actions = 0
        root.explicit_potions = 0
        root.potion_cost = 0
        root.cum_lost = 0
        root.recovered = 0
        root.death_saves = 0
        root.death_save_restored = 0
        root.won = False
        root.dead = root.obs.player_dead
        root.terminal = False
        root.key = root.cs.ordered_hash()
        root.tkey = root.cs.observation_hash()
        root.best_enemy_hp = root.obs.enemy_hp
        root.best_alive = root.obs.alive
        root.best_buff = root.obs.buff
        root.no_progress = 0
        root.proj_hp = self._stand_pat(root)
        root.score = self._score(root)
        self.root = root
        self.initial_buff = root.obs.buff
        self.initial_enemy_strength = root.obs.enemy_strength
        self.initial_enemy_weak = root.obs.enemy_weak
        self.transpositions: dict[int, list[tuple[int, int, int, int, float]]] = {}
        self.boss_features = context.is_boss

    # ---- 评估 ----
    def _stand_pat(self, node: _Node) -> int:
        """原地结束回合后的生命（CombatSolver 的 ProjectHpAfterThreat，这里用引擎精确推演）。"""
        obs = node.obs
        if node.terminal or obs.over or obs.pending:
            return obs.hp
        cached = self.stand_pat_cache.get(node.key)
        if cached is not None:
            return cached
        probe = copy.copy(node.cs)
        try:
            result = _apply(probe, END_TURN)
        except Exception as exc:
            raise SolverUnsupported(f"原地结束回合推演失败: {exc!r}") from exc
        if result in ("invalid_target", "illegal_play"):
            raise SolverUnsupported(f"结束回合被引擎拒绝: {result}")
        after = _observe(probe)
        hp = 0 if result == "combat_lost" or after.player_dead else after.hp
        self.stand_pat_cache[node.key] = hp
        return hp

    def _score(self, node: _Node) -> float:
        """CombatSolver SimulationSnapshot.Score 的对应分量。"""
        obs = node.obs
        score = DEATH_PENALTY if node.dead or node.proj_hp <= 0 else node.proj_hp * W_HP
        score += (obs.max_hp - self.initial_max_hp) * W_HP
        score -= node.cum_lost * W_HP
        restored = node.death_save_restored
        score -= (restored + restored * DEATH_SAVE_PREMIUM_PERCENT // 100) * W_HP
        if node.won:
            score += VICTORY_BONUS
        score += obs.enemy_hp * W_ENEMY_HP
        score += obs.clutter * W_CLUTTER
        window = min(VULN_WINDOW_CAP, 12)
        score += obs.focus_vuln * window * W_VULN_MULT
        score += max(0, obs.vuln - obs.focus_vuln) * window * W_VULN_OFF_TARGET
        score += node.n_actions * W_ACTION
        return score

    def _rank(self, node: _Node, mode: str) -> float:
        """BeamRankScore：基础分加当前能量、持续增益、敌方削弱等中途附加分。"""
        if mode == "base":
            return node.score
        obs = node.obs
        boss = self.boss_features
        buff_cap = PERSISTENT_BUFF_CAP_BOSS if boss else PERSISTENT_BUFF_CAP
        buff_value = PERSISTENT_BUFF_VALUE_BOSS if boss else PERSISTENT_BUFF_VALUE
        horizon = STRENGTH_HORIZON_BOSS if boss else STRENGTH_HORIZON
        weak_saved = WEAK_HP_SAVED_BOSS if boss else WEAK_HP_SAVED
        suppression = max(0, self.initial_enemy_strength - obs.enemy_strength)
        return (node.score
                + min(CURRENT_ENERGY_CAP, obs.energy) * CURRENT_ENERGY_VALUE
                + min(buff_cap, max(0, obs.buff - self.initial_buff)) * buff_value
                + obs.delayed * DELAYED_DAMAGE_VALUE
                + (obs.future * FUTURE_RESOURCE_VALUE if boss else 0.0)
                + min(ENEMY_STRENGTH_SUPPRESSION_CAP, suppression) * horizon * W_HP
                + min(ENEMY_WEAK_TURNS_CAP, max(0, obs.enemy_weak - self.initial_enemy_weak)) * weak_saved * W_HP)

    def deficit(self, node: _Node) -> int:
        # 引擎在胜利的最后一步内已结算战后治疗遗物（燃烧之血等），其回复已计入 recovered，
        # 与 CombatSolver 把 RankedPostCombatRelicHeal 加进回复量等价，这里不再重复加。
        return strategic_deficit(node.cum_lost, max(0, self.initial_max_hp - node.obs.max_hp),
                                 node.recovered, self.context.relief, node.death_save_restored)

    def final_key(self, node: _Node) -> tuple[Any, ...]:
        """CompareFinalCandidates 的字典序（小者优）。"""
        won = node.won
        ended = ((node.parent.turn if node.parent is not None else node.turn) if won else math.inf)
        health_cost = self.initial_hp - node.obs.hp + self.initial_max_hp - node.obs.max_hp
        return (not won, False if won else not node.survives, node.death_saves, self.deficit(node), ended,
                health_cost, node.explicit_potions, node.obs.enemy_hp, -node.score, node.n_actions)

    # ---- 展开 ----
    def _child(self, parent: _Node, action: Action, label: str) -> _Node | None:
        cs = copy.copy(parent.cs)
        try:
            result = _apply(cs, action)
        except Exception as exc:
            raise SolverUnsupported(f"动作 {action} 推演失败: {exc!r}") from exc
        if result in ("invalid_target", "illegal_play"):
            raise SolverUnsupported(f"引擎拒绝合法动作 {action}: {result}")
        self.transitions += 1
        node = _Node()
        node.cs = cs
        node.parent = parent
        node.action = action
        node.label = label
        obs = _observe(cs)
        node.obs = obs
        node.turn = obs.round
        node.n_actions = parent.n_actions + 1
        node.explicit_potions = parent.explicit_potions
        node.potion_cost = parent.potion_cost
        node.potion_ids = parent.potion_ids
        if action["action"] in ("drink_potion", "potion"):
            node.explicit_potions += 1
            potion_id = label.split(":", 1)[-1]
            node.potion_ids = (*parent.potion_ids, potion_id)
            node.potion_cost += potion_strategic_cost(potion_id)
        delta = obs.hp - parent.obs.hp
        node.cum_lost = parent.cum_lost + max(0, -delta)
        node.recovered = parent.recovered + max(0, delta)
        node.death_saves = parent.death_saves
        node.death_save_restored = parent.death_save_restored
        if self.track_death_saves:
            used = self._death_saves_used(parent.cs, cs, action)
            if used:
                node.death_saves += used
                # 复活的生命不算路线赚到的回复；按复活后生命计入。
                node.death_save_restored += max(0, obs.hp)
        node.dead = obs.player_dead or result == "combat_lost"
        node.won = obs.over and not node.dead
        node.terminal = obs.over or node.dead
        if obs.over and not node.won and not node.dead:
            raise SolverUnsupported("战斗结束但既非胜利也非阵亡")
        node.key = cs.ordered_hash()
        node.tkey = cs.observation_hash()
        # 跨回合进展（CombatProgressState 的主要分量）
        node.best_enemy_hp = min(parent.best_enemy_hp, obs.enemy_hp)
        node.best_alive = min(parent.best_alive, obs.alive)
        node.best_buff = max(parent.best_buff, obs.buff)
        if node.turn > parent.turn:
            progressed = (obs.enemy_hp < parent.best_enemy_hp or obs.alive < parent.best_alive
                          or obs.buff > parent.best_buff or delta > 0 or obs.delayed > parent.obs.delayed)
            node.no_progress = 0 if progressed else parent.no_progress + 1
        else:
            node.no_progress = parent.no_progress
        node.proj_hp = self._stand_pat(node)
        node.score = self._score(node)
        return node

    @staticmethod
    def _death_saves_used(before: Any, after: Any, action: Action) -> int:
        b = _rs.state_to_dict(before)["player"]
        a = _rs.state_to_dict(after)["player"]
        used = 0
        explicit = action["action"] in ("drink_potion", "potion")
        for potion in DEATH_SAVE_POTIONS:
            lost = b.get("potions", []).count(potion) - a.get("potions", []).count(potion)
            if lost > 0 and not explicit:
                used += lost
        before_relics = {json.dumps(r, sort_keys=True) for r in b.get("relics", []) if r.get("id") in DEATH_SAVE_RELICS}
        after_relics = {json.dumps(r, sort_keys=True) for r in a.get("relics", []) if r.get("id") in DEATH_SAVE_RELICS}
        if before_relics != after_relics:
            used += 1
        return used

    def _potion_allowed(self, node: _Node, slot: int) -> bool:
        if not self.potions_enabled:
            return False
        if self.potion_slots is not None and slot not in self.potion_slots:
            return False
        return self.max_potion_uses is None or node.explicit_potions < self.max_potion_uses

    def _accept_transposition(self, node: _Node) -> bool:
        label = (node.explicit_potions, node.potion_cost, node.cum_lost, node.n_actions, node.score)
        labels = self.transpositions.get(node.key)
        if labels is None:
            self.transpositions[node.key] = [label]
            return True

        def dominates(left: tuple[Any, ...], right: tuple[Any, ...]) -> bool:
            return (left[0] <= right[0] and left[1] <= right[1] and left[2] <= right[2] and left[3] <= right[3]
                    and left[4] >= right[4])

        if any(dominates(existing, label) for existing in labels):
            return False
        labels[:] = [existing for existing in labels if not dominates(label, existing)]
        labels.append(label)
        return True

    def expand(self, node: _Node) -> list[_Node]:
        actions = node.cs.legal_actions()
        if not actions:
            raise SolverUnsupported("非终局状态没有合法动作")
        deck = None
        potions: list[Any] = []

        def wire() -> dict[str, Any]:
            nonlocal deck, potions
            if deck is None:
                d = _rs.state_to_dict(node.cs)
                deck, potions = d.get("deck", {}), d["player"].get("potions", [])
            return deck

        plays: list[_Node] = []
        choices: list[_Node] = []
        ends: list[_Node] = []
        seen: set[Any] = set()
        hand_choice = True
        for action in actions:
            kind = action["action"]
            if kind == "play":
                hand = wire().get("hand", [])
                card = hand[action["card_index"]]
                content = (_card_key(card), action.get("target_index"), action.get("ally_index"))
                if content in seen:
                    continue
                seen.add(content)
                label = f"{card.get('id')}{'+' if card.get('upgraded') else ''}"
                child = self._child(node, action, label)
                if child is not None and self._accept_transposition(child):
                    plays.append(child)
            elif kind in ("drink_potion", "potion"):
                if not self._potion_allowed(node, action["slot"]):
                    continue
                wire()
                potion_id = potions[action["slot"]] if action["slot"] < len(potions) else None
                content = ("potion", potion_id, action.get("target_index"))
                if content in seen:
                    continue
                seen.add(content)
                child = self._child(node, action, f"potion:{potion_id}")
                if child is not None and self._accept_transposition(child):
                    plays.append(child)
            elif kind == "choose":
                pending = node.cs.pending_choice() or {}
                options = pending.get("cards", [])
                piles = wire()
                keys = []
                for index in action.get("selection", [action.get("index", 0)]):
                    option = options[index] if index < len(options) else {}
                    pile = option.get("pile")
                    if pile in ("hand", "draw", "discard", "exhaust", "play"):
                        pile_name = "hand" if pile == "hand" else f"{pile}_pile"
                        cards = piles.get(pile_name, [])
                        position = option.get("index")
                        keys.append(_card_key(cards[position]) if position is not None and position < len(cards)
                                    else json.dumps(option, sort_keys=True))
                    else:
                        keys.append(json.dumps({k: v for k, v in option.items() if k != "index"}, sort_keys=True))
                    if pile not in (None, "hand"):
                        hand_choice = False
                content = ("choose", tuple(sorted(keys)))
                if content in seen:
                    continue
                seen.add(content)
                names = ",".join(str(options[i].get("id")) for i in action.get("selection", []) if i < len(options))
                child = self._child(node, action, f"选择[{names or '跳过'}]")
                if child is not None and self._accept_transposition(child):
                    choices.append(child)
            elif kind == "end_turn":
                child = self._child(node, action, "结束回合")
                if child is not None and self._accept_transposition(child):
                    ends.append(child)
            else:
                raise SolverUnsupported(f"求解器不支持的战斗动作 {action}")
        out = self._select_plays(node, plays) + ends
        if choices:
            limit = self.budget.max_hand_choice_branches if hand_choice else self.budget.max_pile_choice_branches
            choices.sort(key=lambda n: (-n.score, n.n_actions))
            out += choices[:limit]
        return out

    def _select_plays(self, parent: _Node, plays: list[_Node]) -> list[_Node]:
        """SelectActionCandidates：按分数取前 K，保留每个目标的最佳伤害、最佳防御与复活窗口代表。"""
        limit = self.budget.max_card_branches
        if len(plays) <= limit:
            return plays
        plays.sort(key=lambda n: (-n.score, n.n_actions))
        selected: list[_Node] = []
        chosen: set[int] = set()

        def add(node: _Node | None) -> None:
            if node is not None and id(node) not in chosen and len(selected) < limit:
                selected.append(node)
                chosen.add(id(node))

        add(max(plays, key=lambda n: (n.proj_hp, n.obs.block, n.score)))
        seen_targets: set[Any] = set()
        for node in plays:
            target = node.action.get("target_index") if node.action else None
            if target is not None and node.obs.enemy_hp < parent.obs.enemy_hp and target not in seen_targets:
                seen_targets.add(target)
                add(node)
        for node in plays:
            add(node)
        return selected

    # ---- Beam 保留 ----
    def prune(self, nodes: list[_Node], member: _Member) -> list[_Node]:
        width = member.width
        best: dict[int, _Node] = {}
        for node in nodes:
            current = best.get(node.key)
            if current is None or node.score > current.score or (
                    node.score == current.score and node.n_actions < current.n_actions):
                best[node.key] = node
        ranked = list(best.values())
        ranked.sort(key=lambda n: (-self._rank(n, member.mode), n.n_actions))
        if member.mode == "band" and len(ranked) > width:
            ranked = ranked[width:] + ranked[:width]
        selected: list[_Node] = []
        variants: dict[int, int] = {}
        cap = self.budget.ordered_variants
        for node in ranked:
            if len(selected) >= width:
                break
            used = variants.get(node.tkey, 0)
            if used >= cap:
                continue
            variants[node.tkey] = used + 1
            selected.append(node)
        chosen = {id(n) for n in selected}
        lanes = [
            max(ranked, key=lambda n: (n.survives, n.proj_hp, n.obs.block, n.score)) if ranked else None,
            min(ranked, key=lambda n: (n.obs.alive, n.obs.enemy_hp, -n.proj_hp, -n.score)) if ranked else None,
            max(ranked, key=lambda n: (n.obs.buff, n.score)) if ranked else None,
        ]
        if self.potions_enabled:
            by_potions: dict[int, _Node] = {}
            for node in ranked:
                if node.explicit_potions not in by_potions:
                    by_potions[node.explicit_potions] = node
            lanes += list(by_potions.values())
        for node in lanes:
            if node is not None and id(node) not in chosen:
                selected.append(node)
                chosen.add(id(node))
        no_progress_limit = max(SETUP_VALUE_HORIZON_TURNS, 2 * max(1, math.ceil(self.root.obs.deck_size / 5)))
        return [n for n in selected if n.no_progress < no_progress_limit]

    def rank_final(self, nodes: Iterable[_Node], limit: int) -> list[_Node]:
        unique = {id(n): n for n in nodes}
        ranked = sorted(unique.values(), key=self.final_key)
        return ranked[:limit]

    # ---- 单成员 Beam ----
    def run_member(self, member: _Member, max_expanded: int) -> tuple[_Node, dict[str, Any]]:
        budget = self.budget
        start_expanded = self.expanded
        cap = start_expanded + max_expanded
        reserved = STRENGTH_HORIZON_BOSS if self.context.is_boss else STRENGTH_HORIZON
        # 每个成员是独立的一次 Beam 搜索：转置表不跨成员共享（原地结束回合的推演缓存只依赖状态，可共享）。
        self.transpositions = {}
        frontier = [self.root]
        completed: list[_Node] = []
        layers = 0
        termination = "exhausted"
        survivable_fallback: _Node | None = None
        while frontier:
            if self.expanded >= cap:
                termination = "node_limit"
                break
            if time.monotonic() >= self.deadline:
                termination = "time_limit"
                break
            active = [n for n in frontier if not n.terminal]
            completed.extend(n for n in frontier if n.terminal)
            if not active:
                break
            ended: list[_Node] = []
            layer_start = self.expanded
            remaining_layers = max(1, reserved - layers)
            layer_nodes = max(MIN_TURN_LAYER_NODES, max(1, cap - layer_start) // remaining_layers)
            layer_start_time = time.monotonic()
            layer_time = max(0.25, (self.deadline - layer_start_time) / remaining_layers)
            depth = 0
            while active and self.expanded < cap:
                now = time.monotonic()
                if depth > 0 and now >= self.deadline:
                    ended.extend(self._force_end(active))
                    termination = "time_limit"
                    active = []
                    break
                spent = (self.expanded - layer_start >= layer_nodes) or (now - layer_start_time >= layer_time)
                if layers < reserved - 1 and depth > 0 and ended and spent:
                    ended.extend(self._force_end(active))
                    active = []
                    break
                next_plays: list[_Node] = []
                for node in active:
                    if self.expanded >= cap:
                        break
                    self.expanded += 1
                    for child in self.expand(node):
                        if child.terminal or child.turn > node.turn:
                            ended.append(child)
                        else:
                            next_plays.append(child)
                    if node is not self.root:
                        node.cs = None  # 已展开的父节点只留在路线链上，释放引擎状态（ReleaseSimulator）
                active = self.prune(next_plays, member)
                depth += 1
            completed = self.rank_final([*completed, *(n for n in ended if n.terminal)], budget.beam_width * 4)
            frontier = self.prune([n for n in ended if not n.terminal], member)
            for node in frontier:
                if node.survives and (survivable_fallback is None or node.score > survivable_fallback.score):
                    survivable_fallback = node
            layers += 1
            if any(n.won and n.cum_lost == 0 and n.obs.max_hp >= self.initial_max_hp and n.obs.hp >= n.obs.max_hp
                   and n.explicit_potions == 0 for n in completed):
                termination = "zero_loss"
                break
        pool = [*completed, *frontier]
        if survivable_fallback is not None and all(not n.survives for n in pool):
            pool.append(survivable_fallback)
        if not pool:
            pool = [self.root]
        best = min(pool, key=self.final_key)
        stats = {"width": member.width, "mode": member.mode, "expanded": self.expanded - start_expanded,
                 "layers": layers, "termination": termination}
        return best, stats

    def _force_end(self, nodes: list[_Node]) -> list[_Node]:
        out = []
        for node in nodes:
            if node.obs.pending:
                continue
            child = self._child(node, END_TURN, "结束回合")
            if child is not None:
                out.append(child)
        return out


def _members(width: int, portfolio: bool) -> list[_Member]:
    if not portfolio:
        return [_Member(width)]
    out = [_Member(width)]
    for ratio in (2 / 3, 3 / 2):
        scaled = max(1, int(width * ratio + 0.5))
        if all(m.width != scaled or m.mode != "normal" for m in out):
            out.append(_Member(scaled))
    out += [_Member(width, "band"), _Member(width, "base")]
    return out


def _route(search: _Search, node: _Node) -> list[RouteStep]:
    chain = []
    cursor: _Node | None = node
    while cursor is not None and cursor.parent is not None:
        chain.append(cursor)
        cursor = cursor.parent
    chain.reverse()
    return [RouteStep(turn=n.parent.turn - search.root_round + 1 if n.parent else 1, action=dict(n.action or {}),
                      run_action=to_run_action(n.action or {}), label=n.label, hp_after=n.obs.hp,
                      hash_after=n.key) for n in chain]


def solve(cs: Any, *, budget: Budget | str = "medium", context: FightContext | None = None,
          allow_potions: bool | Iterable[int] = False, max_potion_uses: int | None = None,
          progress: Callable[[dict[str, Any]], None] | None = None) -> SolveResult:
    """从原生战斗状态求整场路线。默认不用药水；allow_potions 可为 True 或允许的药水槽集合。"""
    if isinstance(budget, str):
        budget = PRESETS[budget]
    context = context or FightContext()
    started = time.monotonic()
    deadline = started + budget.time_limit_s
    search = _Search(cs, budget, context, allow_potions, max_potion_uses, deadline)
    best: _Node | None = None
    member_stats: list[dict[str, Any]] = []
    width = budget.beam_width
    nodes_cap = budget.max_expanded
    escalations = 0
    while True:
        used_at_round_start = search.expanded
        for member in _members(width, budget.portfolio):
            remaining = used_at_round_start + nodes_cap - search.expanded
            if remaining <= 0 or time.monotonic() >= deadline:
                member_stats.append({"width": member.width, "mode": member.mode, "skipped": True})
                continue
            node, stats = search.run_member(member, remaining)
            member_stats.append(stats)
            if progress is not None:
                progress(stats)
            if best is None or search.final_key(node) < search.final_key(best):
                best = node
        assert best is not None
        left = deadline - time.monotonic()
        if (best.won or not budget.escalation or escalations >= MAX_NO_VICTORY_ESCALATIONS
                or left < budget.time_limit_s / 4):
            break
        escalations += 1
        width = min(MAX_ESCALATED_BEAM, width * NO_VICTORY_ESCALATION_FACTOR)
        nodes_cap *= NO_VICTORY_ESCALATION_FACTOR
    widened = 0
    # 扩展（非 CombatSolver 行为，默认关闭）：组合与升级跑完后仍有节点与时间时，按 Beam ×2 继续重搜，保留最好路线。
    while budget.widen and search.expanded < budget.max_expanded and time.monotonic() < deadline:
        if best.won and best.cum_lost == 0 and best.obs.hp >= best.obs.max_hp:
            break
        width = min(MAX_WIDEN_BEAM, width * 2)
        node, stats = search.run_member(_Member(width), budget.max_expanded - search.expanded)
        stats["widen"] = True
        member_stats.append(stats)
        widened += 1
        if search.final_key(node) < search.final_key(best):
            best = node
        if width >= MAX_WIDEN_BEAM:
            break
    route = _route(search, best)
    stats = {"expanded": search.expanded, "transitions": search.transitions,
             "elapsed_s": round(time.monotonic() - started, 3), "members": member_stats,
             "escalations": escalations, "widened": widened, "budget": asdict(budget),
             "context": asdict(context)}
    return SolveResult(
        route=route, won=best.won, complete=best.terminal, only_death=not best.survives and not best.won,
        initial_hp=search.initial_hp, initial_max_hp=search.initial_max_hp, final_hp=best.obs.hp,
        final_max_hp=best.obs.max_hp, hp_loss=search.initial_hp - best.obs.hp if not best.dead else search.initial_hp,
        battle_hp_lost=best.cum_lost,
        strategic_deficit=search.deficit(best),
        ended_turn=(route[-1].turn if route else 1) if best.won else None,
        potions_used=list(best.potion_ids), death_saves=best.death_saves, stats=stats)


# ---- 环境接线 ----
def context_from_env(env: Any) -> FightContext:
    """从 RunManager 读取首领回血政策（CombatSolver 默认 ProgressionFirst）与战后治疗遗物。"""
    rm = env.rm
    cs = rm.combat_state()
    d = _rs.state_to_dict(cs)
    relics = {r.get("id") for r in d["player"].get("relics", [])}
    heal = sum(v for k, v in UNCONDITIONAL_POST_HEAL.items() if k in relics)
    room = rm.current_room() or {}
    is_boss = room.get("room_type") == "boss"
    relief = "none"
    if is_boss:
        if rm.act_index < 3:
            relief = "act_clear"
        else:
            full = rm.full_map() or {}
            second = full.get("second_boss")
            coord = room.get("map_coord")
            current = tuple(coord) if coord else None
            if second is None or (current is not None and (second.get("col"), second.get("row")) == current):
                relief = "run_ending"
            elif current is None and full.get("boss") is not None:
                relief = "none"
    return FightContext(relief=relief, is_boss=is_boss, post_combat_heal=heal)


class RouteDivergence(RuntimeError):
    """真实引擎执行后状态与预测不一致。"""


def execute_step(env: Any, step: RouteStep) -> None:
    """在真实 RunManager 上执行一步，并核对状态哈希（战斗结束后核对胜负与生命）。"""
    result = str(env.step(step.run_action))
    if result.lower() not in ("advanced", "runover", "run_over"):
        raise RouteDivergence(f"真实引擎拒绝动作 {step.run_action}: {result}")
    if env.in_combat:
        live = env.combat_state()
        if live is not None and live.ordered_hash() != step.hash_after:
            raise RouteDivergence(f"执行 {step.label} 后状态哈希与预测不同")


def smart_prefers_potions(base: SolveResult, with_potions: SolveResult, context: FightContext,
                          thresholds: dict[str, int] | None = None) -> bool:
    """CombatSolver Smart 资格：败转胜，或省下的战略生命达到所用药水成本×回血折算；再比战损＋药水成本。"""
    if not with_potions.potions_used:
        return False
    if with_potions.won and not base.won:
        return True
    if not with_potions.won:
        return False
    cost = sum((thresholds or {}).get(p, potion_strategic_cost(p)) for p in with_potions.potions_used)
    scale = relief_scale(context.relief)
    if scale is None:
        return False
    saved = base.strategic_deficit - with_potions.strategic_deficit
    return saved >= max(1, cost * scale) and with_potions.strategic_deficit + cost < base.strategic_deficit


@dataclass
class FightRecord:
    """整场战斗的执行记录：首次求解的预测与真实执行结果。"""

    entry_hp: int
    entry_max_hp: int
    exit_hp: int
    last_in_combat_hp: int
    died: bool
    predicted_won: bool
    predicted_final_hp: int
    predicted_battle_hp_lost: int
    solves: int
    divergences: int
    seconds: float
    first: dict[str, Any]


class SolverCombatAgent:
    """诊断用战斗执行者：整场求解后按路线执行；路线用完仍在战斗中则从当前状态重解。

    NOSL：上帝视角，只用于上限诊断，不进入模型输入、训练标签或正式评测。
    """

    def __init__(self, budget: Budget | str = "medium", *, potion_mode: str = "none",
                 boss_budget: Budget | str | None = None) -> None:
        if potion_mode not in ("none", "smart"):
            raise ValueError("potion_mode 只能是 none 或 smart")
        self.budget = budget
        self.boss_budget = boss_budget  # 首领战单独预算（None 时同 budget）
        self.potion_mode = potion_mode
        self.route: list[RouteStep] = []
        self.records: list[FightRecord] = []
        self._fight: dict[str, Any] | None = None

    def _solve(self, env: Any) -> None:
        cs = env.combat_state()
        context = context_from_env(env)
        budget = self.boss_budget if context.is_boss and self.boss_budget is not None else self.budget
        result = solve(cs, budget=budget, context=context, allow_potions=False)
        if self.potion_mode == "smart" and any(_rs.state_to_dict(cs)["player"].get("potions", [])):
            with_potions = solve(cs, budget=budget, context=context, allow_potions=True)
            if smart_prefers_potions(result, with_potions, context):
                result = with_potions
        if not result.route:
            raise SolverUnsupported("求解器没有给出任何动作")
        self.route = list(result.route)
        assert self._fight is not None
        self._fight["solves"] += 1
        if self._fight["first"] is None:
            self._fight["first"] = result

    def step(self, env: Any) -> dict[str, Any]:
        if not env.in_combat:
            raise RuntimeError("SolverCombatAgent 只能在战斗中调用")
        if self._fight is None:
            obs = _observe(env.combat_state())
            self._fight = {"entry_hp": obs.hp, "entry_max_hp": obs.max_hp, "solves": 0, "divergences": 0,
                           "first": None, "t0": time.monotonic(), "last_hp": obs.hp, "exit_hp": None}
            self.route = []
        if not self.route:
            self._solve(env)
        step = self.route.pop(0)
        before = env._movement_context()
        try:
            execute_step(env, step)
        except RouteDivergence:
            self._fight["divergences"] += 1
            self.route = []
        env._record_movement(before, step.run_action)
        if env.in_combat:
            self._fight["last_hp"] = _observe(env.combat_state()).hp
        else:
            # 路线逐步核对过哈希，结束战斗那一步的生命取预测值（首领战没有残留战斗状态可读）。
            self._fight["exit_hp"] = step.hp_after
            self._close(env)
        return {"action": step.run_action, "label": step.label}

    def _close(self, env: Any) -> None:
        fight = self._fight
        assert fight is not None
        first: SolveResult = fight["first"]
        died = bool(env.is_over and not env.won)
        lingering = env.rm.combat_state()
        if died:
            exit_hp = 0
        elif lingering is not None and lingering.terminal_value()[0]:
            exit_hp = _observe(lingering).hp
        else:
            exit_hp = fight["exit_hp"] if fight["exit_hp"] is not None else env.rm.current_hp
        self.records.append(FightRecord(
            entry_hp=fight["entry_hp"], entry_max_hp=fight["entry_max_hp"], exit_hp=exit_hp,
            last_in_combat_hp=0 if died else fight["last_hp"], died=died,
            predicted_won=first.won, predicted_final_hp=first.final_hp,
            predicted_battle_hp_lost=first.battle_hp_lost, solves=fight["solves"],
            divergences=fight["divergences"], seconds=time.monotonic() - fight["t0"],
            first={k: v for k, v in first.summary().items() if k != "route"}))
        self._fight = None
        self.route = []


@dataclass
class PotionEvaluation:
    slot: int
    potion_id: str
    strategic_cost: int
    required_hp_saved: int | None
    won: bool
    strategic_deficit: int
    hp_saved: int
    meets_threshold: bool
    result: SolveResult


def evaluate_potions(cs: Any, *, budget: Budget | str = "medium", context: FightContext | None = None,
                     thresholds: dict[str, int] | None = None) -> dict[str, Any]:
    """药水模式：先求无药基线，再逐瓶（只允许该槽、最多一次）求解，报告省下的战略生命与是否达到阈值。

    不替用户决定：`meets_threshold` 只说明省血是否达到该瓶的机会成本（默认 CombatSolver 的 9/14/18，
    首领回血折算后乘 5；终局首领只在把败转胜时达标）。thresholds 可按药水 ID 覆盖成本。
    """
    context = context or FightContext()
    baseline = solve(cs, budget=budget, context=context, allow_potions=False)
    potions = _rs.state_to_dict(cs)["player"].get("potions", [])
    rows: list[PotionEvaluation] = []
    for slot, potion_id in enumerate(potions):
        if not potion_id:
            continue
        result = solve(cs, budget=budget, context=context, allow_potions=[slot], max_potion_uses=1)
        cost = (thresholds or {}).get(potion_id, potion_strategic_cost(potion_id))
        scale = relief_scale(context.relief)
        required = None if scale is None else cost * scale
        saved = max(0, baseline.strategic_deficit - result.strategic_deficit) if result.won else 0
        flips = result.won and not baseline.won
        meets = flips or (result.won and required is not None and saved >= max(1, required))
        rows.append(PotionEvaluation(slot, potion_id, cost, required, result.won, result.strategic_deficit, saved,
                                     meets, result))
    combined = solve(cs, budget=budget, context=context, allow_potions=True) if rows else None
    return {"baseline": baseline, "per_potion": rows, "all_potions": combined}


def exhaustive_best(cs: Any, *, max_round: int, node_limit: int = 3_000_000) -> dict[str, Any]:
    """小局面穷举对照：不用药水，枚举全部合法动作（同内容手牌只展开一张），以完整状态哈希记忆化。

    目标与 `final_key` 的前三项一致（回血政策 none、无复活资源时）：先胜利，再最小战略战损
    （初始生命−终局生命＋最大生命下降），再最早结束回合。超过 max_round 未结束的分支按未胜处理。
    """
    root = copy.copy(cs)
    init = _observe(root)
    memo: dict[int, tuple[Any, ...]] = {}
    counter = {"nodes": 0}

    def rec(state: Any, last_round: int) -> tuple[Any, ...]:
        obs = _observe(state)
        if obs.over or obs.player_dead:
            won = obs.over and not obs.player_dead
            deficit = init.hp - obs.hp + max(0, init.max_hp - obs.max_hp)
            return (not won, deficit if won else 0, last_round if won else 0)
        if obs.round > max_round:
            return (True, 0, 0)
        h = state.ordered_hash()
        cached = memo.get(h)
        if cached is not None:
            return cached
        counter["nodes"] += 1
        if counter["nodes"] > node_limit:
            raise RuntimeError("穷举超过节点上限")
        d = _rs.state_to_dict(state)
        hand = d.get("deck", {}).get("hand", [])
        seen: set[Any] = set()
        best = (True, 0, 0)
        for action in state.legal_actions():
            kind = action["action"]
            if kind in ("drink_potion", "potion"):
                continue
            if kind == "play":
                content = (_card_key(hand[action["card_index"]]), action.get("target_index"))
                if content in seen:
                    continue
                seen.add(content)
            child = copy.copy(state)
            result = _apply(child, action)
            if result in ("invalid_target", "illegal_play"):
                raise SolverUnsupported(f"引擎拒绝合法动作 {action}: {result}")
            value = rec(child, obs.round)
            best = min(best, value)
        memo[h] = best
        return best

    best = rec(root, init.round)
    return {"won": not best[0], "deficit": best[1] if not best[0] else None,
            "ended_turn": best[2] - init.round + 1 if not best[0] else None, "nodes": counter["nodes"]}


def replace_budget(budget: Budget | str, **changes: Any) -> Budget:
    base = PRESETS[budget] if isinstance(budget, str) else budget
    return replace(base, **changes)
