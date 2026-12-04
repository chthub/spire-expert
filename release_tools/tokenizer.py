"""按固定仓库版本和 SHA256 准备本地分词器，不下载模型权重。"""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
from pathlib import Path
from urllib.request import urlopen


def prepare(output: Path, manifest: Path | None = None) -> dict[str, str]:
    manifest = manifest or Path(__file__).resolve().parents[1] / "manifests/tokenizer.json"
    config = json.loads(manifest.read_text())
    output.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context()
    if ssl.get_default_verify_paths().cafile is None:
        # uv便携Python可能没有默认CA文件；继续使用系统发行版信任库。
        for bundle in ("/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/certs/ca-certificates.crt"):
            if Path(bundle).is_file():
                context.load_verify_locations(cafile=bundle)
                break
    for name, expected in config["files"].items():
        destination = output / name
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://huggingface.co/{config['repository']}/resolve/{config['revision']}/{name}"
        with urlopen(url, timeout=300, context=context) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"分词器校验失败：{name}")
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
    return config["files"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
