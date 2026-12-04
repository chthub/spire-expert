"""回合页官方中文名；只从术语和本地化数据取值。"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from scripts.combat_decision_trace import PublicView

LOC = Path(__file__).resolve().parents[1] / 'gamedb/raw/game_loc/v0.111.1'
MONSTER_KEYS = {'DENSEVEGETATIONWRIGGLER': 'WRIGGLER'}
# 同一招式的首轮／重复状态，以及引擎与本体的状态编号差异。
MOVE_KEYS = {
    ('BOWLBUGNECTAR', 'THRASH2'): 'THRASH',
    ('BYGONEEFFIGY', 'INITIALSLEEP'): 'SLEEP',
    ('CUBEXCONSTRUCT', 'REPEATER2'): 'REPEATERBLAST',
    ('FOGMOG', 'SWIPERANDOM'): 'SWIPE',
    ('FUZZYWURMCRAWLER', 'FIRSTACIDGOOP'): 'ACIDGOOP',
    ('LAGAVULINMATRIARCH', 'SLASH2'): 'SLASH',
    ('SHRINKERBEETLE', 'SHRINK'): 'SHRINKER',
    ('SKULKINGCOLONY', 'ZOOMMOVE2'): 'ZOOM',
    ('THEINSATIABLE', 'THRASH2'): 'THRASH',
    ('TURRETOPERATOR', 'UNLOADMOVE2'): 'UNLOAD',
}


def normalized(key: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', key.upper())


@cache
def local_names() -> tuple[dict[str, str], dict[tuple[str, str], str]]:
    names = {}
    moves = {}
    data = json.loads((LOC / '敌人招式可见性.json').read_text(encoding='utf-8'))
    for row in data['monsters']:
        ident = normalized(row['monster_id'])
        if name := row['name_zh_cn']:
            names[ident] = name
        for move in row['moves']:
            if (code := move.get('state_id')) and (title := move.get('name_zh_cn')):
                moves[ident, normalized(code.removesuffix('_MOVE'))] = title
    for line in (LOC / '本地化全量.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['table'] != 'monsters' or not row.get('zh_cn'):
            continue
        key, title = row['key'], row['zh_cn']
        if match := re.fullmatch(r'(.+)\.moves\.(.+)\.title', key):
            ident, code = match.groups()
            moves.setdefault((normalized(ident), normalized(code.removesuffix('_MOVE'))), title)
        elif key.endswith('.name'):
            names.setdefault(normalized(key.removesuffix('.name')), title)
    return names, moves


class PreviewPublicView(PublicView):
    def effect_view(self, powers: list[dict] | tuple, owner: str) -> dict:
        return self.builder._effects(list(powers), owner=owner, on_player=False)

    def name(self, kind: str, ident: str) -> str:
        name = super().name(kind, ident)
        if kind == 'monsters' and name.isascii():
            key = normalized(ident)
            return local_names()[0].get(MONSTER_KEYS.get(key, key), name)
        return name

    def move_title(self, ident: str, code: str) -> str | None:
        key = normalized(ident)
        key = MONSTER_KEYS.get(key, key)
        move = normalized(code.upper().removesuffix('_MOVE'))
        return (self.moves.get((self.name('monsters', ident), code))
                or local_names()[1].get((key, MOVE_KEYS.get((key, move), move))))


def monster_display(name: str) -> str:
    # 实验体编号不是生命值，不能用血量猜测。
    return name.partition(' #')[0] if '{' in name else name
