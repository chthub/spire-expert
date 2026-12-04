# Command verification — 2026-12-04

A new empty directory received only the files selected by Git's tracked/unignored inventory, followed by `git init`. No commit or remote was created. Tests ran under bubblewrap with the machine's home and shared project trees hidden, an empty HOME/cache, a new virtual environment, Python 3.13.1 and CPU only. Only the standalone Python interpreter and uv binary were made available from outside the copy. Public PyPI supplied dependencies; game installations, other workspaces, model weights and historical run artifacts were not mounted.

## Shared setup for game-enabled commands

After supplying the owned game, pinned AlphaDefect checkout and .NET SDK described in README:

```bash
export STS2_NATIVE_ROOT="$PWD/local/native"
export LIVE_DOTNET="$DOTNET_SDK_ROOT/dotnet" LIVE_PROFILE=native
export STS2_CONTENT_DB="$PWD/local/content-rebuild/database"
export STS2_CONTENT_LOCALIZATION="$PWD/local/content-rebuild/runtime/out/game/res/localization/zhs"
export STS2_EXTRA_PYTHONPATH="$STS2_NATIVE_ROOT/out/combat-runtime/python"
export STS2_ALPHA_PROTOCOL="$STS2_EXTRA_PYTHONPATH/sts2env/protocol.py"
export STS2_TOKENIZER="$STS2_NATIVE_ROOT/out/tokenizer"
export PYTHONPATH="$PWD:$PWD/runtime/native:$STS2_EXTRA_PYTHONPATH"
```

For the MCP/model route, obtain the published AlphaDefect networks separately and set `ALPHA_WEIGHTS` to their directory. These are additional resource-equipped setup commands, not commands executed in the source-only check below:

```bash
uv pip install 'torch==2.9.1+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[client]'
.venv/bin/python -m release_tools.native_python --alpha "$ALPHA_SRC" --out "$STS2_NATIVE_ROOT/out/combat-runtime"
.venv/bin/python -m release_tools.tokenizer --out "$STS2_NATIVE_ROOT/out/tokenizer"
mkdir -p "$STS2_NATIVE_ROOT/out/weights"
for file in student_e_v165018.pt regent_student_e8.pt silent_ema_v26428.pt ironclad_ema_v24782.pt necrobinder_raw_v25875.pt; do
  ln -s "$ALPHA_WEIGHTS/$file" "$STS2_NATIVE_ROOT/out/weights/$file"
done
```

Only the selected character's network is needed. The native random-script route does not use these networks, PyTorch or a model tokenizer. An external pi client and its authentication are optional and not provided here.

## Fresh-copy results

| Command | Result | Seconds |
| --- | --- | ---: |
| `uv venv --python 3.13` | Pass | 0.368 |
| `uv pip install -e '.[test,mcp]' -c manifests/test-requirements.txt` | Pass | 25.614 |
| `.venv/bin/python -m pytest -q -rs` | Pass: 132 passed, 38 skipped, 3 subtests passed | 21.873 |
| `python -m release_tools.content_db --help` | Pass | 0.073 |
| `python -m release_tools.content_db --game-dir /missing/game --alpha /missing/alpha --sdk /missing/dotnet --out local/rebuild --dry-run` | Pass: missing inputs listed; no extraction/output directory | 0.059 |
| `python -m release_tools.native_prepare --help` | Pass | 0.073 |
| `python -m release_tools.native_build --help` | Pass | 0.073 |
| `python -m release_tools.native_smoke --help` | Pass | 0.060 |
| `python -m eval.room_env.room_driver --help` | Pass | 1.283 |
| `python -m eval.room_env.batch --help` | Pass | 0.791 |
| `python examples/pi/room_driver.py --help` | Pass | 0.770 |
| `python -m release_tools.room_html --help` | Pass | 0.084 |
| `python -m release_tools.check_report_numbers --help` | Pass | 0.085 |

The skipped tests require a game/simulator, tokenizer, historical artifacts or optional source-audit packages. No Rust simulator, CPU PyTorch, model or GPU was needed for the passing offline tests. Installation times are observations of this run, not performance guarantees.

## Missing-input and server checks

These additional checks ran in a separate network namespace with no external network and no game files:

- Actual `content_db` export against nonexistent inputs: expected exit 2, clear owned-game-installation error, no traceback and no output directory (0.062 s).
- Actual `eval.room_env.server` process: started successfully; `POST /admin/health` returned its own PID. `POST /admin/new` returned HTTP 400 with an explicit game/host build requirement (1.222 s). Only this newly started process was terminated.
- The offline tests cover the three provider protocols, MCP lifecycle, content projection, numeric provenance, dry-run side effects and missing-game diagnostics.

## README commands that require external resources

| README operation | Current verification status |
| --- | --- |
| `export STEAM_GAME_DIR=...`, `ALPHA_SRC=...`, `DOTNET_SDK_ROOT=...` | User-specific configuration placeholders; supply actual owned resources |
| Actual `release_tools.content_db --game-dir ... --alpha ... --sdk ... --out ...` | Requires game, fixed AlphaDefect checkout and .NET SDK; help/dry-run/missing-input behavior passed |
| `export STS2_NATIVE_ROOT=...`, `mkdir`, game symlink | Ordinary shell setup; linked game target requires a successful local export |
| Actual `native_prepare --alpha ... --out ...` | Requires the pinned AlphaDefect checkout; help passed |
| Actual `native_build --sdk ... --engine ... --game-dir ... --out ...` | Requires SDK, prepared engine and owned game references; help passed |
| Actual `native_smoke --host ... --out ... --seed ... --viewer ...` | Requires the compiled local host and game; help passed; no new full run claimed |
| Actual HTML export of the native-run viewer JSON | Requires the preceding run artifact; CLI help and offline rendering helpers passed |
| Actual model/agent driver and batch commands | Require game, local host, AlphaDefect networks, CPU PyTorch and the user's model endpoint; help and offline protocol tests passed |
| Optional pi policy | Also requires the external pi client and the user's authentication; help passed, authenticated pi play not attempted |

Runtime host launch reads `LIVE_DOTNET`; when using an SDK elsewhere, set `export LIVE_DOTNET="$DOTNET_SDK_ROOT/dotnet"`. Native host and network paths are described in [NATIVE_HOST](NATIVE_HOST.md) and [MODELS](MODELS.md). This fresh-copy check does not repeat the earlier resource-equipped game runs and does not present those historical runs as results of this source-only verification.

The first fresh-copy test run found the result-index test still assuming four files. The index and provenance test now support all six published result files; the completed fresh-copy rerun passed as recorded above. A prior sandbox mount setup failure occurred before installation and was corrected; its directory was not used for the passing run.
