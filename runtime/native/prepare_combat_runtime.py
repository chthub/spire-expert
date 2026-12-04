"""Freeze the approved Rust engine and existing native-state adapter inside this worktree."""

import ast
import hashlib
import json
from pathlib import Path

W = Path(__file__).resolve().parents[1]
ROOT = W / "out/combat-runtime"
NATIVE = Path(
    "local/native_parity.py"
)
CLI = Path(
    "local/python"
)
RUST = Path(
    "local/sts2_rs"
)


def main():
    manifest = []

    def copy(source, destination):
        data = source.read_bytes()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        manifest.append(
            {
                "source": str(source),
                "target": str(destination),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    for name in ("adapter.py", "canonical_maps.py", "errors.py", "schema.py"):
        copy(CLI / "sts2_hint" / name, ROOT / "python/sts2_hint" / name)
    (ROOT / "python/sts2_hint/__init__.py").write_text(
        '"""Evaluation-only frozen adapter; advisor initialization intentionally omitted."""\n'
    )
    for name in ("runtime_paths.py", "sts2_client.py"):
        copy(CLI / name, ROOT / "python" / name)
    for name in ("__init__.py", "sts2_rs.abi3.so"):
        copy(RUST / name, ROOT / "python/sts2_rs" / name)
    loc = ROOT / "localization_eng"
    if not loc.exists():
        loc.symlink_to(W / "out/game/res/localization/eng", target_is_directory=True)
    text = NATIVE.read_text()
    selected = {
        "wire",
        "restore_combat_history",
        "apply_relic_counters",
        "card_key",
        "choice_indices",
        "dense_slot",
        "opening_choice",
        "opening_options",
    }
    snippets = [
        ast.get_source_segment(text, node)
        for node in ast.parse(text).body
        if isinstance(node, ast.FunctionDef) and node.name in selected
    ]
    assert len(snippets) == len(selected)
    prelude = (
        '"""Unmodified native conversion functions, frozen from native_parity.py; see manifest.json."""\n'
        "from collections import Counter, defaultdict, deque\nfrom threading import Lock\n_ADAPTER_LOCK = Lock()\n\n"
    )
    (ROOT / "python/native_wire.py").write_text(prelude + "\n\n".join(snippets) + "\n")
    manifest.append(
        {
            "source": str(NATIVE),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "functions": sorted(selected),
        }
    )
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(ROOT / "python", flush=True)


if __name__ == "__main__":
    main()
