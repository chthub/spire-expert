"""联动组的注册与批量实测入口（首领／精英组与通用组都在这里导入注册）。"""

from __future__ import annotations

from multiprocessing import Pool

from datagen.knowledge import v61_syn_boss, v61_syn_char
from datagen.knowledge.v61_synergy import GROUPS, Record, measure_group, synergy_rows

MODULES = (v61_syn_boss, v61_syn_char)


def all_gids() -> list[str]:
    return [g.gid for g in GROUPS]


def measure_one(gid: str) -> Record:
    g = next(x for x in GROUPS if x.gid == gid)
    return measure_group(g)


def measure_all(workers: int = 32) -> list[Record]:
    with Pool(min(workers, 32)) as pool:
        return pool.map(measure_one, all_gids(), chunksize=1)


__all__ = ["all_gids", "measure_all", "measure_one", "synergy_rows"]
