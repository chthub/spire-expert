"""Archive a built evaluation host without changing files mapped by live hosts."""

import hashlib
import json
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]


def main():
    tag = sys.argv[1]
    source = W / "out/combat-host/engine/Sts2Headless/bin/Release/net9.0"
    target = W / "out/combat-host/releases" / tag
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for path in source.iterdir():
        if not path.is_file():
            continue
        data = path.read_bytes()
        dst = target / path.name
        if dst.exists():
            assert dst.read_bytes() == data, f"Immutable release already differs: {dst}"
        else:
            dst.write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    (target / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(target / "Sts2Headless.dll", flush=True)


if __name__ == "__main__":
    main()
