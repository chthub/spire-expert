"""老师不偷看未来（主方案组件 1 第三条，风险表“老师偷看未来”）。

做法：从老师自己打出的对局里取战斗局面，用 sample_world 生成“玩家看到的完全一样、
但牌堆真实顺序和随机数都不同”的平行世界。诚实搜索在所有平行世界里的结果必须逐位相同；
上帝视角搜索（clairvoyant）作为阳性对照，必须出现差异，证明这个测试确实能查出偷看。
"""

import pytest
import sts2_rs

from sim.env import SpireEnv, Teacher

SIMS = 400
WORLDS = (1, 2, 3)


def collect_positions(seed: int, character: str, every: int = 12, limit: int = 25):
    env = SpireEnv().reset(seed, character)
    t = Teacher(seed=seed, sims=100, boss_sims=200)
    out, n = [], 0
    while not env.is_over and len(out) < limit:
        if env.in_combat:
            cs = env.combat_state()
            # 只取“抽牌堆里至少 2 张牌且不止一种”的局面，否则没有可隐藏的顺序
            ids = [c["id"] for c in sts2_rs.state_to_dict(cs)["deck"]["draw_pile"]]
            if n % every == 0 and len(set(ids)) >= 2 and len(env.legal_actions()) >= 2:
                out.append(cs)
            n += 1
        t.step(env)
    return out


def search(cs, mode):
    r = sts2_rs.mcts_recommend(cs, sims=SIMS, seed=7, threads=1, hidden_info=mode)
    return sorted((str(a["action"]), a["visits"], a["q"]) for a in r["actions"])


@pytest.fixture(scope="module")
def positions():
    pos = []
    for character, seed in (("Ironclad", 2001), ("Silent", 2002), ("Defect", 2003), ("Regent", 2004), ("Necrobinder", 2005)):
        pos += collect_positions(seed, character)
    assert len(pos) >= 50
    return pos


def test_honest_search_ignores_hidden_world(positions):
    bad = 0
    for cs in positions:
        base = search(cs, "beliefdraw")
        if any(search(cs.sample_world(w), "beliefdraw") != base for w in WORLDS):
            bad += 1
    assert bad == 0, f"{bad}/{len(positions)} 个局面的诚实搜索结果随隐藏信息变化"


def test_clairvoyant_search_is_detected(positions):
    """阳性对照：上帝视角搜索应当在相当比例的局面上被查出来。"""
    diff = 0
    for cs in positions:
        base = search(cs, "clairvoyant")
        if any(search(cs.sample_world(w), "clairvoyant") != base for w in WORLDS):
            diff += 1
    assert diff / len(positions) > 0.5, f"只有 {diff}/{len(positions)} 个局面查出差异，测试灵敏度不足"
