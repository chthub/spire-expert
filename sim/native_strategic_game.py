"""原生局外后端只绑定结构化候选，页面与工具循环使用共用实现。"""
from __future__ import annotations

from typing import Any

from sim.native_strategic import NativePage, NativeStrategicAdapter
from sim.strategic_tool_game import StrategicToolGame, Surface

PHASES={'MAP':'map_choice','REWARDS':'rewards','CARD_REWARD':'card_reward','SHOP':'shop','REST_SITE':'rest_site','EVENT':'event'}


class NativeStrategicGame(StrategicToolGame):
    def __init__(self,host,adapter: NativeStrategicAdapter,row_factory):
        super().__init__()
        self.host,self.adapter,self.row_factory=host,adapter,row_factory
        self.battle_summaries: dict[tuple[int,int],Any]={}
        if host is not None:
            host.json('strategic_tools_enable')
        self.row: dict[str,Any]={}
        self.page: NativePage | None=None
        self.refresh()

    def refresh(self):
        self.row={**self.row_factory(self.native_step),'tool_mode':True}
        self.page=None

    def surface(self):
        state=self.row['state']
        if state.get('in_combat') or state.get('over'):
            return Surface('combat' if state.get('in_combat') else 'terminal',None,{'结果':'进入战斗' if state.get('in_combat') else '本局结束'},[],[],terminal=bool(state.get('over')))
        if self.page is None:
            self.page=self.adapter.render(self.row,battle=getattr(self,'battle_summaries',{}).get((self.row['map']['act'],self.row['state']['run']['floor'])))
        run=state['run']
        room=(self.row['map']['act'],tuple(run['coord']) if run['coord'] is not None else None)
        phase=PHASES.get(self.row['decision'],'selection')
        from sim.native_reward_menu import native_reward_rows
        rewards=native_reward_rows(self.row['public_details'],self.adapter.raw_card)
        snapshot=self.project_plan(self.page.compact)
        if phase=='map_choice':
            from sim.strategic_map import full_map_snapshot
            snapshot={**snapshot,'本幕完整地图':full_map_snapshot(self.graph())}
        inventory={}
        counters={'cards':0,'relics':0,'potions':0}
        kinds={'CARD':'cards','RELIC':'relics','POTION':'potions'}
        for item in (self.row['observation']['extra'].get('shop') or {}).get('items',[]):
            kind=kinds.get(item['k'])
            if kind:
                entry={'id':item['id'],'price':item['cost'],'stock':item['stock']}
                if kind=='cards' and item['stock']:
                    identifier=str(item['id']).rsplit('.',1)[-1].removesuffix('+')
                    matches=[(choice,detail) for choice,detail in zip(state['choices'],self.row['public_details']['choices'],strict=True) if choice[0]=='buy' and choice[1]=='CARD' and choice[2].removesuffix('+')==identifier and choice[3]==item['cost']]
                    if matches:
                        choice,detail=matches[0]
                        entry['card']=self.adapter.raw_card({'id':identifier,'up':int(choice[2].endswith('+'))},detail.get('a'))
                inventory[kind,counters[kind]]=entry
                counters[kind]+=1
        from sim.strategic_tool_view import tool_shop_view
        if phase=='rewards' and self.row['public_details'].get('pending_potions'):
            snapshot['当前决策']['现有药栏']=str(snapshot.get('玩家','')).split('|')[-1]
        if phase=='shop':
            snapshot=tool_shop_view(snapshot,inventory,self.page.actions,self.adapter.builder)
        if phase=='selection':
            from sim.strategic_tool_view import tool_selection_view
            snapshot=tool_selection_view(snapshot,self.page.actions,self.page.target_deck_indices,len(run['deck']))
        if phase=='card_reward':
            from sim.strategic_card_choice import (
                attach_current_choices,
                current_card_choices,
            )
            names=[self.page.labels[index] for index,action in enumerate(self.page.actions) if action['action']=='pick_card_reward' and action['idx'] is not None]
            snapshot=attach_current_choices(snapshot,current_card_choices(list(self.page.actions),names))
        from sim.strategic_card_refs import deck_names, public_targets
        cards=[self.adapter.raw_card(card,detail) for card,detail in zip(run['deck'],self.row['public_details']['deck'],strict=True)]
        names=deck_names(self.adapter.builder,cards)
        upgrade=[i for i,card in enumerate(self.row['public_details']['deck']) if card.get('IsUpgradable')]
        if phase=='rest_site' and any(choice[0]=='rest' and choice[1]=='COOK' for choice in self.row['state']['choices']):
            snapshot['当前决策']['可选牌面']='、'.join(dict.fromkeys(names[i] for i,card in enumerate(self.row['public_details']['deck']) if card.get('IsRemovable')))
        removal=next(({'price':item['cost'],'used':bool(item.get('used')),'can_buy':item['gold'] and item['stock'],'roots':[i for i,c in enumerate(self.row['public_details']['deck']) if c.get('IsRemovable')]} for item in (self.row['observation']['extra'].get('shop') or {}).get('items',[]) if item['k']=='REMOVAL'),None)
        surface=Surface(phase,room,snapshot,list(self.page.actions),list(self.page.labels),rewards,target_roots=list(self.page.target_deck_indices),deck_size=len(run['deck']),inventory=inventory,upgrade_roots=upgrade,map_entry=phase=='map_choice' and run['coord'] is None)
        return public_targets(surface,names,removal)

    def graph(self):
        return self.adapter.graph(self.row,set())

    def _advance(self,index):
        if not 0<=index<len(self.row['state']['choices']):
            raise ValueError('原生候选下标不在当前合法集合中')
        if self.host is None:
            raise ValueError('已捕获的原生快照只支持查询，不能提交动作')
        self.host.obs({'op':'step','action':index})
        step=self.native_step
        self.native_step+=1
        self.refresh()
        return step

    def submit(self,action):
        self.surface()
        assert self.page is not None
        kind=action['action']
        if '_root_deck_index' in action:
            root=action['_root_deck_index']
            targets=[index for index,detail in enumerate(self.row['public_details']['choices']) if detail.get('deck_index')==root and self.row['state']['choices'][index][0]=='select']
            if len(targets)!=1:
                raise ValueError('根牌组引用不对应唯一原生选牌实例')
            return [self._advance(targets[0])]
        steps=[]
        if kind=='claim_reward':
            slot=action['slot']
            item=next((item for item in self.row['public_details'].get('reward_items',[]) if item['slot']==slot),None)
            if item is None:
                raise ValueError('奖励编号不存在；请使用当前奖励目录中显示的编号。')
            if item['selected']:
                raise ValueError('该奖励已领取；请领取其他奖励或离开奖励页。')
            run=self.row['state']['run']
            if item['kind']=='PotionReward' and all(potion is not None for potion in run['potions']) and len(run['potions'])>=run['potion_slots']:
                raise ValueError('药水栏已满：先使用或丢弃一瓶药水，才能领取新的药水')
            if action.get('idx') is not None:
                item=next((item for item in self.row['public_details'].get('reward_items',[]) if item['slot']==slot and not item['selected']),None)
                count=len(item.get('cards') or []) if item and item['kind']=='CardReward' else 1 if item and item['kind']=='SpecialCardReward' else 0
                if not 0<=action['idx']<count:
                    raise ValueError('奖励牌编号不在本次公开候选中')
            if not (self.row['decision']=='CARD_REWARD' and self.row['public_details'].get('reward_active_slot')==slot):
                matches=[i for i,value in enumerate(self.page.actions) if value['action']=='claim_reward' and value['slot']==slot]
                if not matches:
                    raise ValueError('奖品当前不可领取')
                steps.append(self._advance(self.page.native_indices[matches[0]]))
            if action.get('idx') is not None and self.row['decision']=='CARD_REWARD':
                picks=[i for i,value in enumerate(self.row['state']['choices']) if value[0]=='card_reward']
                if not 0<=action['idx']<len(picks):
                    raise ValueError('奖励牌编号不在当前候选中')
                steps.append(self._advance(picks[action['idx']]))
            return steps
        if kind=='leave_rewards' and self.row['decision']=='CARD_REWARD':
            matches=[i for i,value in enumerate(self.row['state']['choices']) if value[0]=='card_alt' and str(value[1]).upper()=='ALT:SKIP']
            if len(matches)!=1:
                raise ValueError('当前选牌界面不能返回')
            steps.append(self._advance(matches[0]))
            self.surface()
        if kind=='compact_smith':
            matches=[i for i,value in enumerate(self.page.actions) if value==action]
        else:
            matches=[i for i,value in enumerate(self.page.actions) if value==action or kind=='claim_reward' and value['action']==kind and value['slot']==action['slot']]
        if not matches:
            if kind=='use_potion' or kind=='discard_potion':
                slot=action['potion_slot']
                potions=self.row['state']['run']['potions']
                if not 0<=slot<len(potions) or potions[slot] is None:
                    raise ValueError('药水栏位不存在或为空；请使用玩家行中有药水的栏位编号。')
                raise ValueError('该药水当前不能使用或目标不合法；请按药水效果与当前页面重新选择目标，或丢弃药水。')
            raise ValueError('下一项不在原生当前合法动作中；请按当前页面重新选择合法动作。')
        selected=matches[0]
        roots=self.page.target_deck_indices[selected]
        steps.append(self._advance(self.page.native_indices[selected]))
        if kind in {'shop_remove_card','compact_smith'}:
            root=action.get('deck_idx',roots[0] if roots else None)
            targets=[i for i,detail in enumerate(self.row['public_details']['choices']) if detail.get('deck_index')==root]
            if len(targets)!=1:
                raise ValueError('目标与原生当前选牌资格不一致')
            steps.append(self._advance(targets[0]))
        return steps

    

    def inspect(self,obj):
        if obj in {'主牌组','牌组'}:
            cards=[self.adapter.raw_card(card,detail) for card,detail in zip(self.row['state']['run']['deck'],self.row['public_details']['deck'],strict=True)]
            builder=self.adapter.builder
            from sim.strategic_tool_view import root_deck_view
            return root_deck_view(builder,cards)
        if obj in {'地图','本幕地图'}:
            from sim.mapfmt import room_label
            graph=self.graph()
            return [{'位置':room_label(node.kind,point),'后继':[room_label(graph.nodes[target].kind,target) for target in node.children]} for point,node in sorted(graph.nodes.items())]
        return super().inspect(obj)
