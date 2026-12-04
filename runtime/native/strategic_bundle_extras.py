"""用v5重跑已知会出现先古牌包的两个旧种子，仅补三例展示，不入训。"""

import json
from concurrent.futures import ProcessPoolExecutor

from strategic_collect import BASE, preload, run_game, store
from strategic_pages import artifact_hash, render_game

JOBS = [
    {
        "key": "sample-extra-REGENT-A0-PB71DAJEMW",
        "character": "REGENT",
        "seed": "PB71DAJEMW",
        "ascension": 0,
    },
    {
        "key": "sample-extra-SILENT-A10-89RZK444Q7",
        "character": "SILENT",
        "seed": "89RZK444Q7",
        "ascension": 10,
    },
]


def main():
    with ProcessPoolExecutor(max_workers=2, initializer=preload) as pool:
        results = list(pool.map(run_game, JOBS))
    assert all(result["complete"] for result in results), results
    version = artifact_hash()
    audits = [render_game((job["key"], version)) for job in JOBS]
    store(
        BASE / "extra-samples-summary.json",
        {
            "jobs": JOBS,
            "results": results,
            "games": audits,
            "purpose": "只补牌包样例，不计来源150局覆盖及中段对拍分母",
            "training_allowed": False,
        },
    )
    print(
        json.dumps(
            {
                "games": len(audits),
                "bundle_pages": sum(
                    audit["rendered"].get("BUNDLE", 0) for audit in audits
                ),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
