# Attribution and licenses

Original spire-expert code is licensed under Apache-2.0; see LICENSE. License terms for external projects and game content remain separate.

## Game content

Slay the Spire 2 content is copyright Mega Crit. This is an unofficial fan project, not affiliated with or endorsed by Mega Crit. The functional database contains names, numbers, keywords, functional descriptions and event-option effects only. These game-derived fields are not covered by the project's code license. They will be removed upon a rights-holder request. Game binaries, decompiled source, story, dialogue, flavor text, website datasets, recordings and model weights are not distributed. Users rebuild local content from an owned Steam installation.

## Upstream runtime and patches

- AlphaDefect: https://github.com/hmty-CHEN/AlphaDefect-Public, commit `800db3039162647bf0ad13ed379f155cc5806f5f`, MIT. The complete license is retained in LICENSES/AlphaDefect-MIT.txt and was compared with the LICENSE at that exact commit. The headless-host patch is `runtime/native/patches/alphadefect-v111-host.patch`; custom bridge files and changes are this project's integration code. Obtain the pinned upstream checkout and its published networks separately. Upstream bundled content has its own rights; its website snapshots are not part of this release.
- Optional combat simulator: https://github.com/tfriedel/spire-mentor, commit `66979787682481dfd0277900e15e64e37ff57afb`, MIT. Local simulator changes are in `sim/patches/`; source code is obtained from upstream, not bundled here.

## Base models

- `Qwen/Qwen3.8-27B`: Apache-2.0. Public revision checked on 2026-12-02: `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The historical local training checkpoint's exact Hub revision has not been established. https://huggingface.co/Qwen/Qwen3.8-27B
- `Qwen/Qwen3-4B-Instruct-2507`: Apache-2.0. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- Models and tokenizers are downloaded by the user. Retain their publisher's license and notices. Neither base nor fine-tuned weights are distributed.

## Dependencies installed by the user

| Dependency | License |
| --- | --- |
| Python | PSF-2.0 |
| NumPy, HTTPX, PyTorch, Uvicorn, Starlette, Jinja2 | BSD-3-Clause |
| PyYAML, pytest, setuptools, wheel, MCP SDK, ONNX Runtime, tree-sitter, RapidFuzz | MIT |
| Transformers, OpenAI Python SDK, PEFT, Datasets, Accelerate, Tokenizers, Safetensors, TRL | Apache-2.0 |
| flash-linear-attention | MIT |
| .NET SDK | MIT |
| Rust, maturin | MIT OR Apache-2.0 |
| bubblewrap | LGPL-2.0-or-later |

Declared versions are in pyproject.toml, manifests/test-requirements.txt and the optional training environment. Dependency packages are not vendored. This notice documents dependencies; it does not relicense them. Optional external agent clients retain their own terms.
