"""按冻结组批重建存档对应的真实累计输入与监督token。"""

import hashlib
import json
import pickle

from train.sft.combat_tools_stable_data import grouped_plan
from train.sft.unified_curve_protocol import LOCAL, V1, V2, dump, load
from train.sft.unified_train import complete_micro_batches


def main():
    output = {}
    for version, root in [("v1", V1), ("v2", V2)]:
        with (root / "features.pkl").open("rb") as f:
            sources, _ = pickle.load(f)
        vectors = [v for group in sources.values() for v in group]
        lengths = [len(v["input_ids"]) for v in vectors]
        supervised = [sum(v["completion_mask"][1:]) for v in vectors]
        plan = complete_micro_batches(
            part for step in grouped_plan(lengths, 1) for part in step
        )
        sha = hashlib.sha256(
            json.dumps(plan, separators=(",", ":")).encode()
        ).hexdigest()
        if sha != load(root / "planned.json")["plan_sha256"]:
            raise ValueError("原组批计划发生变化")
        tokens = labels = 0
        points = {}
        requested = {
            m["step"] for m in load(LOCAL / "models.json") if m["version"] == version
        }
        for step, batch in enumerate(plan, 1):
            indices = [i for micro in batch for i in micro]
            tokens += sum(lengths[i] for i in indices)
            labels += sum(supervised[i] for i in indices)
            if step in requested:
                points[str(step)] = {
                    "input_tokens": tokens,
                    "supervised_tokens": labels,
                }
        output[version] = points
        dump(LOCAL / "training-tokens.json", output)
        del sources, vectors, lengths, supervised, plan


if __name__ == "__main__":
    main()
