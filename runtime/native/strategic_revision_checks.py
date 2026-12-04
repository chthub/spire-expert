"""对已采集原生夹具核对重复候选引用；仅诊断，不构造训练数据。"""

import gzip
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W.parent / "native-strategy"))
from sim.native_strategic import NativeStrategicAdapter


def main():
    path = (
        W
        / "out/strategic-pages/revision3/raw/source-DEFECT-F2CYB6XPBM/decisions.jsonl.gz"
    )
    with gzip.open(path, "rt") as source:
        row = next(row for row in map(json.loads, source) if row["step"] == 296)
    page = NativeStrategicAdapter(W / "out/game/res/localization/zhs").render(row)
    assert len(page.actions) == 194
    assert page.native_indices == tuple(range(194)), page.native_indices
    assert page.native_groups == tuple((i,) for i in range(194))
    assert all(action["action"] == "native_unmapped" for action in page.actions)
    assert row["action"] in page.native_indices
    print("水晶球194个重复候选保留各自原生引用，全部保持不可映射")


if __name__ == "__main__":
    main()
