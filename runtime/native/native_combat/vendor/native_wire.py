"""Unmodified native conversion functions, frozen from native_parity.py; see manifest.json."""
from collections import Counter, defaultdict, deque
from threading import Lock
_ADAPTER_LOCK = Lock()

def card_key(card):
    ident = card['id'].removeprefix('CARD.').removesuffix('_CARD')
    return ('SLOTH' if ident == 'SLOTH_STATUS' else ident, bool(card.get('upgraded')))

def choice_indices(native, simulated, picked):
    """先核对完整候选，再按同名同升级次序解析原生点击。"""
    left, right = list(map(card_key, native)), list(map(card_key, simulated))
    if Counter(left) != Counter(right):
        raise ValueError(f'双方候选不同：{left!r} / {right!r}')
    positions = defaultdict(deque)
    for i, key in enumerate(right):
        positions[key].append(i)
    mapping = [positions[key].popleft() for key in left]
    return [mapping[i] for i in picked]

def dense_slot(potions, slot):
    indices = sorted(p['index'] for p in potions)
    if len(set(indices)) != len(indices) or slot not in indices:
        raise ValueError(f'原生药水槽 {slot} 不在该步药栏中：{indices}')
    return indices.index(slot)

def wire(board, case):
    from sts2_hint.adapter import (
        _flags_for_card,
        drop_counts,
        reset_drop_counts,
        translate,
    )

    belt = board['player'].get('potions') or []
    # 上游适配器依赖英文标题；直接用无界面宿主已有的规范 ID。
    player = {**board['player'], 'potions': []}
    # 孵化只更改结实的卵的显示名，模型 ID 没变（ToughEgg.cs:42–50）。
    def enemies(key):
        return [dict(e, name='TOUGH_EGG.name') if e['name'] == 'HATCHLING.name' else e
                for e in board.get(key) or []]

    with _ADAPTER_LOCK:  # 上游的丢字段计数是进程级全局变量。
        reset_drop_counts()
        payload = translate({**board, 'player': player, 'game_version': 'v0.111.0',
                             'enemies': enemies('enemies'), 'dead_enemies': enemies('dead_enemies')},
                            character=case['role'], ascension=case['ascension'])
        drops = drop_counts()
    for source, target in zip((board.get('enemies') or []) + (board.get('dead_enemies') or []),
                              payload['encounter'], strict=True):
        coins = [p['vars']['Gold'] for p in (source.get('powers') or [])
                 if p.get('id') == 'THIEVERY_POWER' and 'Gold' in (p.get('vars') or {})]
        thievery = [p for p in target['powers'] if p['name'].removesuffix('_POWER').upper() == 'THIEVERY']
        if len(coins) == len(thievery):
            for amount, power in zip(coins, thievery, strict=True):
                power['counter'] = amount
    if not drops.get('card'):
        for pile in ('hand', 'draw_pile', 'discard_pile', 'exhaust_pile', 'play_pile'):
            for source, target in zip(board.get(pile) or [], payload['deck'].get(pile) or [], strict=True):
                if flags := _flags_for_card(source):
                    target['flags'] = flags
                if source.get('parity_return_this_turn'):
                    target.setdefault('combat_vars', {})['return_if_played_round'] = int(board['round'])
    restore_combat_history(payload['player'], player, board.get('player_powers') or ())
    if 'first_plays_this_turn' in player:
        for power in payload['player']['powers']:
            if power['name'] == 'ECHO_FORM':
                power['counter'] = player['first_plays_this_turn']
    apply_relic_counters(payload['player']['relics'], player.get('parity_relic_counters', {}))
    capacity = payload['player'].get('potion_slots', 0)
    if belt:
        slots = [None] * capacity
        for potion in belt:
            slot = potion['index']
            if slots[slot] is not None:
                raise ValueError(f'重复药水槽：{slot}')
            slots[slot] = potion['entry']
        payload['player']['potions'] = slots
    return payload, drops

def restore_combat_history(target, player, powers):
    for key in ('energy_spent_this_turn', 'cards_drawn_this_combat', 'card_plays_this_combat',
                'unblocked_hits_this_combat', 'generated_cards_this_combat', 'stars_gained_this_turn',
                'cards_drawn_by_effect_this_turn', 'lightning_orbs_channeled_this_combat',
                'cards_exhausted_this_combat', 'cards_exhausted_this_turn', 'hp_lost_this_turn',
                'doom_applied_by_player_this_turn', 'shivs_played_this_turn'):
        if key in player:
            target[key] = player[key]
    # 同名能力可以有多个独立实例，按导出顺序逐个恢复。
    instances = defaultdict(deque)
    for power in powers:
        instances[power['id']].append(power.get('vars') or {})
    for power in target['powers']:
        name = power['name']
        if name == 'VOID_FORM' and 'void_form_plays_this_turn' in player:
            power['counter'] = player['void_form_plays_this_turn']
        if (name == 'THE_BOMB' and instances['THE_BOMB_POWER']
                and 'Damage' in (variables := instances['THE_BOMB_POWER'].popleft())):
            power['counter'] = variables['Damage']
        elif (name == 'CACOPHONY' and instances['CACOPHONY_POWER']
              and 'Cards' in (variables := instances['CACOPHONY_POWER'].popleft())):
            power['counter'] = 33 - variables['Cards']

def apply_relic_counters(relics, counters):
    for relic in relics:
        if relic['id'] in counters and not relic.get('is_melted'):
            relic['counter'] = counters[relic['id']]

def opening_choice(board):
    """只接回已知的回合开始暂停位置。"""
    if (board.get('source_model'), board.get('prompt_key'), board.get('source')) == (
            'GAMBLING_CHIP', 'GAMBLING_CHIP.selectionScreenPrompt', 'FromHand'):
        return 'GAMBLING_CHIP', 'discard_from_hand_and_draw'
    if (board.get('prompt_key'), board.get('source')) == (
            'CHOICES_PARADOX.selectionScreenPrompt', 'FromSimpleGrid'):
        return 'CHOICES_PARADOX', 'add_generated_retained_to_hand'
    if (board.get('source_model'), board.get('prompt_key'), board.get('source')) == (
            'TOASTY_MITTENS', 'TO_EXHAUST', 'FromHand'):
        return 'TOASTY_MITTENS', 'exhaust_from_hand'
    if ((board.get('prompt_key'), board.get('source')) == ('TO_OBTAIN', 'FromChooseACardScreen')
            and (combat := board.get('combat')) and combat.get('round') == 1
            and any(r['id'] == 'TOOLBOX' and not r.get('is_melted')
                    for r in combat['player'].get('relics', ()))):
        return 'TOOLBOX', 'add_generated_to_hand'
    return None

def opening_options(opening, before, cards):
    from sts2_hint.adapter import registry_card_id

    relic, kind = opening
    indices = None
    if relic in {'GAMBLING_CHIP', 'TOASTY_MITTENS'}:
        # 宿主可能在选择挂起后又补了牌。只绑定计数完全对应的同名候选。
        keys = set(map(card_key, cards))
        slots = [i for i, card in enumerate(before['hand']) if card_key(card) in keys]
        mapping = choice_indices(cards, [before['hand'][i] for i in slots], range(len(cards)))
        indices = [slots[i] for i in mapping]
    options = []
    for i, card in enumerate(cards):
        opt = {'id': registry_card_id(card['id'], '$.cards'), 'upgraded': bool(card.get('upgraded'))}
        if indices is not None:
            opt.update(pile='hand', index=indices[i])
        options.append(opt)
    return options, kind
