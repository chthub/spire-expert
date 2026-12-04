"""局外工具的共用状态拥有者；后端仅提供菜单、单步执行和完整公开观察。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from sim.strategic_card_refs import target_index
from sim.strategic_tools import (
    CHOICE,
    FINISHED,
    REVEAL,
    ROOM_END,
    StepResult,
    bind_items,
)


@dataclass
class Surface:
    phase: str
    room: Any
    snapshot: dict[str,Any]
    actions: list[dict[str,Any]]
    labels: list[str]
    rewards: list[dict[str,Any]] = field(default_factory=list)
    terminal: bool = False
    target_roots: list[tuple[int,...]] = field(default_factory=list)
    deck_size: int = 0
    inventory: dict[Any,dict[str,Any]] = field(default_factory=dict)
    deck_names: list[str] = field(default_factory=list)
    upgrade_roots: list[int] = field(default_factory=list)
    map_entry: bool = False


def removal_unavailable(surface: Surface) -> str | None:
    text=surface.snapshot.get('当前决策',{}).get('移除一张牌','')
    if '已使用' in text:
        return '本店移除服务已使用；请购买其他商品或离开商店。'
    if '买不起' in text:
        return '金币不足，无法支付移除费用；请保留卡牌或离开商店。'
    return None


def information_changed(before: Surface, after: Surface, action: dict[str,Any]) -> bool:
    """只检测新出现的牌/奖品/货架变化；确定性消耗不当成随机揭晓。"""
    if action["action"] in {"reroll_card_reward","transform_deck_card","choose_minigame_cell","sacrifice_card_reward"}:
        return True
    for key,item in after.inventory.items():
        old_item=before.inventory.get(key)
        if item['stock'] and (old_item is None or not old_item['stock'] or item['id']!=old_item['id'] or item['price']!=old_item['price']):
            return True
    purchase={'shop_buy_card':'cards','shop_buy_relic':'relics','shop_buy_potion':'potions'}.get(action['action'])
    if purchase and after.inventory.get((purchase,action['idx']),{}).get('stock'):
        return True
    old={item["slot"]:item for item in before.rewards}
    for item in after.rewards:
        if item["slot"] not in old or item != old[item["slot"]]:
            return True
    # 新生成的目标/事件页、遗物拾取的子页不能跨过。
    return before.phase != after.phase and after.phase not in {"map_choice","shop","rewards"}


class StrategicToolGame:
    def __init__(self):
        self.plan: list[str] = []
        self.request: Surface | None = None
        self.native_step = 0
        self.used_roots: set[int] = set()
        self.removed_roots: set[int] = set()
        self.walked: list[str] = []
        self.plan_act = None

    def project_plan(self,snapshot: dict[str,Any]) -> dict[str,Any]:
        from sim.strategic_tool_view import tool_public_refs
        snapshot=tool_public_refs(snapshot)
        snapshot={('路线候选（本幕完整地图）' if key.startswith('路线候选（') else key):value for key,value in snapshot.items()}
        if self.walked:
            return {**snapshot,"计划路线":"→".join([*self.walked,*self.plan])}
        return snapshot

    def surface(self) -> Surface:
        raise NotImplementedError

    def submit(self, action: dict[str,Any]) -> list[int]:
        """重新检查当前引擎合法集合并提交；返回实际原生步号。"""
        raise NotImplementedError

    def graph(self):
        raise NotImplementedError

    def navigate(self, route: list[str]) -> StepResult:
        import re

        from sim.mapfmt import room_label

        graph=self.graph()
        if graph.current is None:
            raise ValueError("当前没有可行走的地图位置")
        points=[]
        for label in route:
            match=re.fullmatch(r'.*\((\d+),(\d+)\)',label)
            if not match:
                raise ValueError("路线坐标需使用页面房间坐标")
            point=(int(match[1]),int(match[2]))
            if point not in graph.nodes:
                raise ValueError("路线包含当前公开图之外的坐标")
            points.append(point)
        before=self.surface()
        previous=graph.current
        flights=graph.flight_charges_left
        for position,point in enumerate(points):
            if position==0 and before.map_entry and point==previous:
                continue
            if point not in graph.nodes[previous].children:
                if point[1]!=previous[1]+1 or flights<=0:
                    raise ValueError("路线缺少连线或飞行次数")
                flights-=1
            previous=point
        steps=self.submit({"action":"move","col":points[0][0]})
        act=before.room[0]
        if self.plan_act != act:
            self.walked=[] if before.map_entry else [room_label(graph.nodes[graph.current].kind,graph.current)]
            self.plan_act=act
        self.walked.append(room_label(graph.nodes[points[0]].kind,points[0]))
        self.plan=[room_label(graph.nodes[point].kind,point) for point in points[1:]]
        after=self.surface()
        return StepResult([{"工具":"前往","路线":route}],ROOM_END,after.snapshot,steps)

    def follow_plan(self):
        if not self.plan or self.surface().phase != "map_choice":
            return None
        return self.navigate(self.plan)

    def resolve_target(self, action: dict[str,Any], root: int) -> dict[str,Any]:
        raise NotImplementedError

    def bind(self,name,args):
        self.request=deepcopy(self.surface())
        self.used_roots=set()
        self.removed_roots=set()
        operations=bind_items(name,args)
        bound=[]
        named_roots=set()
        for verb,item in operations:
            if verb=='购买' and isinstance(item,int) and self.request.inventory:
                from sim.strategic_tool_view import shop_shelves
                shelves=shop_shelves(self.request.inventory)
                bound.append((verb,{'action':shelves[item-1][1]}) if 1<=item<=len(shelves) else (verb,{'invalid':'货架编号不在当前商店中'}))
                continue
            if verb=="选择":
                if self.request.phase=='selection' and any(self.request.target_roots):
                    allowed=sorted({root for group in self.request.target_roots for root in group})
                    try:
                        root=target_index(self.request,item,[i for i in allowed if not isinstance(item,str) or i not in named_roots])
                    except ValueError as error:
                        bound.append((verb,{'invalid':str(error)}))
                        continue
                    if isinstance(item,str):
                        named_roots.add(root)
                    matches=[index for index,roots in enumerate(self.request.target_roots) if root in roots]
                    if len(matches)==1:
                        index=matches[0]
                        bound.append((verb,{'action':deepcopy(self.request.actions[index]),'number':item,'roots':(root,)}))
                    elif item==self.request.deck_size+1:
                        cancellations=[action for action in self.request.actions if action['action']=='cancel_deck_selection']
                        bound.append((verb,{'action':deepcopy(cancellations[0]),'roots':()} if len(cancellations)==1 else {'invalid':'当前选择不能取消'}))
                    else:
                        bound.append((verb,{'invalid':'根牌组编号不在当前资格集合中'}))
                    continue
                if not isinstance(item,int) or not 1<=item<=len(self.request.actions):
                    bound.append((verb,{"invalid":"选项编号不在当前界面"}))
                    continue
                bound.append((verb,{"action":deepcopy(self.request.actions[item-1]),"number":item,
                                   "roots":self.request.target_roots[item-1] if self.request.target_roots else ()}))
            elif verb in {"购买","篝火"}:
                if verb=="购买" and isinstance(item,list) and item[0]=="移除":
                    error=removal_unavailable(self.request)
                    if error:
                        bound.append((verb,{'invalid':error}))
                        continue
                    try:
                        root=target_index(self.request,item[1],[a['deck_idx'] for a in self.request.actions if a['action']=='shop_remove_card'])
                    except ValueError as error:
                        bound.append((verb,{'invalid':str(error)}))
                        continue
                    actions=[a for a in self.request.actions if a["action"]=="shop_remove_card" and a.get("deck_idx")==root]
                    if len(actions)!=1:
                        bound.append((verb,{"invalid":"移除目标不在当前合法主牌组中"}))
                        continue
                    bound.append((verb,{"action":deepcopy(actions[0]),**({'name_ref':item[1]} if isinstance(item[1],str) else {})}))
                else:
                    number=item[0] if isinstance(item,list) else item
                    if not 1<=number<=len(self.request.actions):
                        bound.append((verb,{"invalid":"界面编号不在当前选项中"}))
                        continue
                    action=deepcopy(self.request.actions[number-1])
                    allowed={"shop_buy_card","shop_buy_relic","shop_buy_potion"} if verb=="购买" else {"rest_option","compact_smith"}
                    if action["action"] not in allowed:
                        bound.append((verb,{"invalid":"编号不是本工具的货架或篝火选项"}))
                        continue
                    target: dict[str,Any]={'camp_label':self.request.labels[number-1]} if verb=='篝火' and number<=len(self.request.labels) else {}
                    if isinstance(item,list):
                        if verb=='篝火':
                            # 目标资格只认选项执行后引擎给出的实际选牌页。
                            target.update(camp_targets=item[1:])
                        else:
                            try:
                                target={'target':target_index(self.request,item[1]),**({'target_name':item[1]} if isinstance(item[1],str) else {})}
                            except ValueError as error:
                                bound.append((verb,{'invalid':str(error)}))
                                continue
                    bound.append((verb,{'action':action,**target}))
            else:
                bound.append((verb,item))
        return bound

    def perform(self,name: str,item: Any) -> StepResult:
        if isinstance(item,dict) and "invalid" in item:
            raise ValueError(item["invalid"])
        if name=="前往":
            if not isinstance(item,list):
                raise ValueError('路线必须是公开房间列表')
            return self.navigate(item)
        before=self.surface()
        if name=='离开奖励' and self.request is not None and self.request.phase=='rewards' and before.phase!='rewards' and before.phase!='card_reward':
            return StepResult([],FINISHED,before.snapshot,[])
        chosen_root=None
        if name in {"购买","篝火","选择"}:
            action=item["action"]
            if name=='篝火' and item.get('camp_label'):
                matches=[i for i,label in enumerate(before.labels) if label==item['camp_label'] and before.actions[i]['action'] in {'rest_option','compact_smith'}]
                if len(matches)!=1:
                    raise ValueError('篝火选项已不可用；请按当前页面重新选择。')
                action=before.actions[matches[0]]
            if name=='购买' and action['action']=='shop_remove_card':
                error=removal_unavailable(before)
                if error:
                    raise ValueError(error)
            if item.get('name_ref'):
                root=target_index(before,item['name_ref'],[a['deck_idx'] for a in before.actions if a['action']=='shop_remove_card'])
                action=next(a for a in before.actions if a['action']=='shop_remove_card' and a['deck_idx']==root)
            if item.get('target_name'):
                item={**item,'target':target_index(before,item['target_name'],before.upgrade_roots if name=='篝火' else None)}
            if item.get("roots"):
                chosen_root=next((root for root in item["roots"] if root not in self.used_roots),None)
                if chosen_root is None:
                    raise ValueError("本次引用的目标已选完")
                current_root=chosen_root-sum(root<chosen_root for root in self.removed_roots)
                matches=[value for i,value in enumerate(before.actions) if value["action"]==action["action"] and current_root in before.target_roots[i]]
                if len(matches)!=1:
                    raise ValueError("目标已不在当前引擎候选中")
                action={**matches[0],'_root_deck_index':current_root}
            if "target" in item and not 0<=item['target']<before.deck_size:
                raise ValueError('目标牌不在当前主牌组中')
        elif name=="药水":
            action={"action":"discard_potion" if item.get("动作","使用")=="丢弃" else "use_potion","potion_slot":item["药水"]-1}
            if "目标" in item:
                action["target_index"]=item["目标"]-1 if isinstance(item["目标"],int) else item["目标"]
        elif name=="奖励":
            if not isinstance(item,(int,list)):
                raise ValueError('奖励必须是编号或编号与牌号的有序对')
            slot=item[0]-1 if isinstance(item,list) else item-1
            action={"action":"claim_reward","slot":slot,"idx":item[1]-1 if isinstance(item,list) else None}
        elif name in {"离开奖励","离开商店"}:
            action={"action":"leave_rewards" if name=="离开奖励" else "leave_shop"}
        else:
            raise ValueError("未知的局外语义项")
        if before.inventory and action['action'] in {'shop_buy_card','shop_buy_relic','shop_buy_potion'}:
            import re
            category={'shop_buy_card':'cards','shop_buy_relic':'relics','shop_buy_potion':'potions'}[str(action['action'])]
            entry=before.inventory.get((category,action['idx']))
            if entry is None:
                raise ValueError('货架编号不存在；请使用当前商店显示的货架编号。')
            if not entry['stock']:
                raise ValueError('该商品已售出；请购买其他在售商品或离开商店。')
            gold=re.search(r'金币([0-9]+)',before.snapshot.get('玩家',''))
            if gold and int(gold[1])<entry['price']:
                raise ValueError('金币不足：先选择价格不超过当前金币的商品，或离开商店')
            slots=re.search(r'药水（([0-9]+)/([0-9]+)）',before.snapshot.get('玩家',''))
            if category=='potions' and slots and int(slots[1])>=int(slots[2]):
                raise ValueError('药水栏已满：先使用或丢弃一瓶药水，才能购买新的药水')
        if name=='奖励' and before.phase=='rewards':
            import re
            reward_slot=action['slot']
            reward=next((row for row in before.rewards if row['slot']==reward_slot),None)
            if reward is None and self.request is not None and any(row['slot']==reward_slot for row in self.request.rewards):
                raise ValueError('该奖励已领取；请领取其他奖励或离开奖励页。')
            slots=re.search(r'药水（([0-9]+)/([0-9]+)）',before.snapshot.get('玩家',''))
            if reward and reward['kind']=='potion' and slots and int(slots[1])>=int(slots[2]):
                raise ValueError('药水栏已满：先使用或丢弃一瓶药水，才能领取新的药水')
        steps=self.submit(action)
        try:
            after=self.surface()
            if name=='篝火' and isinstance(item,dict) and item.get('camp_targets'):
                selected=set()
                for name_ref in item['camp_targets']:
                    allowed=[root for group in after.target_roots for root in group if root not in selected]
                    root=target_index(after,name_ref,allowed)
                    targets=[value for i,value in enumerate(after.actions) if after.target_roots and root in after.target_roots[i]]
                    if len(targets)!=1:
                        return StepResult([{'工具':name,'动作':action}],CHOICE,after.snapshot,steps)
                    old_size=after.deck_size
                    steps.extend(self.submit({**targets[0],'_root_deck_index':root}))
                    selected.add(root)
                    after=self.surface()
                    if after.deck_size!=old_size:
                        selected.clear()
        except (ValueError,RuntimeError) as error:
            return StepResult([{"工具":name}],"运行错误",{"错误":str(error)},steps)
        if chosen_root is not None:
            self.used_roots.add(chosen_root)
            if after.deck_size < before.deck_size:
                self.removed_roots.update(self.used_roots)
        kinds={a["action"] for a in after.actions}
        pending = after.phase == "card_reward" or (before.phase != after.phase and bool(after.rewards)) or (before.phase != after.phase and bool(kinds & {
            "remove_deck_card","upgrade_deck_card","transform_deck_card","enchant_deck_card","copy_deck_card","smith_card","confirm_deck_selection","grant_deck_card"}))
        changed_event = action["action"] == "event_choice" and before.snapshot.get("当前决策") != after.snapshot.get("当前决策")
        reason=ROOM_END if before.room!=after.room or after.terminal or after.phase in {'map_choice','combat','terminal'} and after.phase!=before.phase else CHOICE if pending or changed_event else REVEAL if information_changed(before,after,action) else FINISHED
        return StepResult([{"工具":name}],reason,after.snapshot,steps)

    def inspect(self,obj):
        state=self.surface().snapshot
        aliases={"主牌组":"牌组","本幕地图":"地图"}
        field=aliases.get(obj,obj)
        if field in state:
            return state[field]
        summary=str(state.get('概要','')).split('|')
        if field in {'牌组','遗物'} and len(summary)>=8:
            return summary[7 if field=='牌组' else 6]
        if field=='药水' and '玩家' in state:
            player=state['玩家']
            return player.get('药水',[]) if isinstance(player,dict) else str(player).split('|')[-1]
        if field=='地图' and '本幕完整地图' in state:
            return state['本幕完整地图']
        raise ValueError("当前公开界面没有该对象")

    def encyclopedia(self,keyword):
        from sim.combat_encyclopedia import encyclopedia
        return encyclopedia(keyword)
