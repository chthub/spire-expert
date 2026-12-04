"""奖励目录与当前已打开牌组的选择编号分开显示。"""
from typing import Any


def current_card_choices(actions: list[dict[str,Any]], names: list[str]) -> dict[int,str]:
    choices={}
    for number,action in enumerate(actions,1):
        kind=action['action']
        if kind=='pick_card_reward':
            index=action['idx']
            choices[number]='跳过本次卡牌奖励' if index is None else names[index]
        elif kind=='reroll_card_reward':
            choices[number]='重抽卡牌奖励'
        elif kind=='sacrifice_card_reward':
            choices[number]='献祭本次卡牌奖励'
    return choices


def attach_current_choices(snapshot: dict[str,Any],choices: dict[int,str]) -> dict[str,Any]:
    if not choices:
        return snapshot
    return {**snapshot,'当前决策':{**snapshot['当前决策'],'当前选择':choices}}
