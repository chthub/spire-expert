"""Rust局外工具后端：动作仍经SpireEnv与现有合并动作执行器提交。"""
from __future__ import annotations

from sim.actions import execute_action, prepare_actions
from sim.map_view import public_map_from_env
from sim.mapfmt import room_label
from sim.strategic_tool_game import StrategicToolGame, Surface


class RustStrategicGame(StrategicToolGame):
    def __init__(self,env):
        super().__init__()
        self.env=env
        self.env.strategic_tool_mode=True
        from sim.observation import ObservationBuilder
        self.builder=ObservationBuilder('zhs')

    def surface(self):
        env=self.env
        room=(env.rm.act_index,env.rm.map_coord())
        if env.is_over or env.in_combat:
            return Surface(env.phase,room,{"结果":"本局结束" if env.is_over else "进入战斗"},[],[],terminal=env.is_over)
        menu=prepare_actions(env,map_layout="compact",full_plan_map=True)
        rewards=env.rm.reward_menu() or []
        phase=env.phase
        kinds={a['action'] for a in menu.actions}
        if kinds & {'remove_deck_card','upgrade_deck_card','transform_deck_card','enchant_deck_card','smith_card','grant_deck_card'}:
            phase='selection'
        snapshot=self.project_plan(menu.snapshot)
        if phase=='map_choice':
            from sim.strategic_map import full_map_snapshot
            snapshot={**snapshot,'本幕完整地图':full_map_snapshot(self.graph())}
        from sim.deck_choices import TARGET_PURPOSES, card_specs, target_choices
        builder=self.builder
        deck=card_specs(env.rm.master_deck_detailed(),env.rm.master_deck_enchantments())
        entries,_=target_choices(env,deck,list(env.legal_actions()),builder._card)
        roots=[]
        for action in menu.actions:
            selected=next((entry for entry in entries if action['action'] in TARGET_PURPOSES and entry['purpose']==TARGET_PURPOSES[action['action']][0] and action.get('deck_idx',action.get('idx')) in entry['index']),None)
            roots.append(tuple(selected['deck_indices']) if selected else tuple(action.get('deck_indices',[])))
        inventory={}
        if phase=='shop':
            stock=env.rm.shop_inventory() or {}
            for kind in ('cards','relics','potions'):
                for index,item in enumerate(stock.get(kind,[])):
                    entry={'id':item.get('id'),'price':item['price'],'stock':item.get('id') is not None}
                    if kind=='cards' and item.get('id') is not None:
                        entry['card']={'id':item['id'],'upgraded':bool(item.get('upgraded'))}
                    inventory[kind,index]=entry
        from sim.strategic_tool_view import tool_shop_view
        if phase=='shop':
            snapshot=tool_shop_view(snapshot,inventory,menu.actions,self.builder)
        if phase=='selection':
            from sim.strategic_tool_view import tool_selection_view
            snapshot=tool_selection_view(snapshot,menu.actions,roots,len(deck))
        if phase=='card_reward' and env.rm.card_reward_bundles() is None:
            from sim.strategic_card_choice import (
                attach_current_choices,
                current_card_choices,
            )
            ids=env.rm.card_reward_option_ids()
            upgrades=env.rm.card_reward_option_upgraded()
            names=[self.builder.text.name('cards',identifier)+('+' if index<len(upgrades) and upgrades[index] else '') for index,identifier in enumerate(ids)]
            snapshot=attach_current_choices(snapshot,current_card_choices(list(menu.actions),names))
        from sim.strategic_card_refs import deck_names, public_targets
        names=deck_names(builder,deck)
        upgrade=[]
        smith=next((a for a in menu.actions if a['action']=='rest_option' and env.rm.rest_site_options()[a['idx']][0]=='SMITH'),None)
        if smith:
            probe=env.clone()
            probe.step(smith)
            upgrade=list(probe.rm.upgrade_select_deck_indices())
        stock=env.rm.shop_inventory() or {} if phase=='shop' else {}
        removal={'price':stock['removal_cost'],'used':stock.get('removal_used',False),'can_buy':any(a['action']=='shop_remove_card' for a in menu.actions),'roots':[i for i,card in enumerate(deck) if card in card_specs(env.rm.card_removal_options(),env.rm.card_removal_option_enchantments())]} if 'removal_cost' in stock else None
        surface=Surface(phase,room,snapshot,list(menu.actions),list(menu.labels),rewards,target_roots=roots,deck_size=len(deck),inventory=inventory,upgrade_roots=upgrade)
        return public_targets(surface,names,removal)

    def submit(self,action):
        env=self.env
        if '_root_deck_index' in action:
            from sim.deck_choices import TARGET_PURPOSES, card_specs, target_choices
            root=action['_root_deck_index']
            kind=action['action']
            deck=card_specs(env.rm.master_deck_detailed(),env.rm.master_deck_enchantments())
            entries,_=target_choices(env,deck,list(env.legal_actions()),self.builder._card)
            targets=[local for entry in entries if entry['purpose']==TARGET_PURPOSES[kind][0] for local,master in zip(entry['index'],entry['deck_indices'],strict=True) if master==root]
            if len(targets)!=1:
                raise ValueError('根牌组引用不对应唯一Rust选牌实例')
            action={'action':kind,'idx':targets[0]}
        if action['action']=='claim_reward':
            current=env.legal_actions()
            # 遗物、药水等领取接口不带idx；卡牌组保留目标编号。
            if action not in current and action.get('idx') is None:
                bare={key:value for key,value in action.items() if key!='idx'}
                if bare in current:
                    action=bare
        if action['action']!='compact_smith' and action not in env.legal_actions():
            raise ValueError('下一项不在引擎当前合法动作中')
        count=2 if action['action']=='compact_smith' else 1
        start=self.native_step
        execute_action(env,action)
        self.native_step+=count
        return list(range(start,self.native_step))

    

    def graph(self):
        return public_map_from_env(self.env,full=True)

    def inspect(self,obj):
        if obj in {'主牌组','牌组'}:
            from sim.observation import ObservationBuilder
            from sim.strategic import _cards
            builder=ObservationBuilder('zhs')
            from sim.strategic_tool_view import root_deck_view
            return root_deck_view(builder,_cards(self.env.rm.master_deck_detailed(),self.env.rm.master_deck_enchantments()))
        if obj in {'地图','本幕地图'}:
            graph=public_map_from_env(self.env,full=True)
            return [{'位置':room_label(node.kind,point),'后继':[room_label(graph.nodes[target].kind,target) for target in node.children]} for point,node in sorted(graph.nodes.items())]
        return super().inspect(obj)
