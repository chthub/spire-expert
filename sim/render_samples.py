"""生成 20 个可复现的渲染样例供人工验收，不生成训练数据。

运行：uv run python -m sim.render_samples --output log/渲染器样例.md
亡灵契约师只用于检查渲染；该文件禁止混入训练集。
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sim.env import CHARACTERS, SpireEnv, Teacher
from sim.json_samples import _assert_deck_grouping, _assert_position_notation
from sim.render import Renderer
from sim.routes import demo_route


def collect_samples() -> list[tuple[str, int, str, str]]:
    """每角色三个不同战斗时点，加五种战略决策，共二十个局面。"""
    renderer = Renderer()

    def display(env):
        env.set_route_plan(demo_route(env, env.visible_map() or {}))
        state = renderer.observe(env)
        _assert_position_notation(state)
        _assert_deck_grouping(state, env)
        return renderer.render(env)

    battles: list[tuple[str, int, str, str]] = []
    strategy: dict[str, tuple[str, int, str, str]] = {}
    wanted = {"map_choice": "地图", "card_reward": "奖励", "event": "事件", "rest_site": "篝火", "shop": "商店"}
    for character in CHARACTERS:
        # 额外种子只用于补齐自然遇到的战略屏幕，不用 debug 注入伪装真实对局。
        for seed in range(3):
            env = SpireEnv().reset(seed, character)
            teacher = Teacher(seed=seed, sims=80, boss_sims=120)
            captured, combat_steps, last_turn = 0, 0, None
            for _ in range(2500):
                if env.is_over:
                    break
                actions = env.legal_actions()  # 事件落地，与正常决策驱动相同。
                if env.in_combat:
                    cs = env.combat_state()
                    import sts2_rs
                    turn = sts2_rs.state_to_dict(cs)["turn"]
                    if seed == 0 and captured < 3 and (captured == 0 or combat_steps >= 4 and turn != last_turn):
                        battles.append((character, seed, f"战斗时点{captured + 1}", display(env)))
                        last_turn = turn
                        combat_steps = 0
                        captured += 1
                    combat_steps += 1
                elif env.phase in wanted and env.phase not in strategy:
                    strategy[env.phase] = (character, seed, wanted[env.phase], display(env))
                if len(strategy) == len(wanted) and (seed > 0 or captured == 3):
                    break
                # 自然推进到所需屏幕即可；后续种子只用于补缺项。
                if not actions:
                    raise RuntimeError(f"未结束的 {env.phase} 没有动作")
                teacher.step(env)
            if seed == 0 and captured != 3:
                raise RuntimeError(f"{character} 的种子0只采集到 {captured} 个战斗时点")
            if len(strategy) == len(wanted):
                break
    missing = wanted.keys() - strategy.keys()
    if missing:
        raise RuntimeError(f"未采集到这些战略阶段：{sorted(missing)}")
    return battles + [strategy[phase] for phase in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("log/渲染器样例.md"))
    args = parser.parse_args()
    samples = collect_samples()
    assert len(samples) == 20
    out = ["# 局面渲染器：20 个人工验收样例", "",
           "版本 v0.111.0，A0，老师诚实搜索每步80次（Boss120次）。以下仅用于人工验收，禁止进入训练集，尤其包含留出角色。",
           "种子和角色写在样例元数据中，不属于模型的局面输入。正常对局包含实际先古选择，未注入隐藏信息；路线仅按公开地图显式设为演示计划，不是老师最优标签，也不是对未来结果的承诺。",
           "开发底座及 tokenizer 尚未确定，下面报告字符数，不把字符数冒充 token 数；接入 tokenizer 后用 Renderer.token_count 检查1500 token预算，超长报错而不静默截断。",
           "", "请检查：信息是否够做决策、描述是否清楚、动态数值是否合理、未核验提示是否可接受。", ""]
    for i, (character, seed, phase, text) in enumerate(samples, 1):
        out += [f"## {i:02d} / {phase}", "", f"复现元数据：角色 `{character}`，种子 `{seed}`；局面 {len(text)} 字符。", "",
                "```text", text, "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(out), encoding="utf-8")
    print(f"已生成 {len(samples)} 个局面：{args.output}")
    print(f"最长局面：{max(len(s[3]) for s in samples)} 字符（非 token 数）")


if __name__ == "__main__":
    main()
