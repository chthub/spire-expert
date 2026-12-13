# spire-expert

An evaluation environment for language models on *Slay the Spire 2*, and the code we used to fine-tune an open-weight model to play it.

The model reads a page of text describing the game and acts by calling tools. Runs are played on the real game, loaded headless from your own Steam install. You can plug in a local model, a hosted API, or any agent that speaks MCP, and get a win rate over a fixed set of seeds that is directly comparable to ours.

**No hidden information and no save-and-reload.** The page shows only what a player would see on screen (no draw order, no unrevealed rewards, no upcoming random numbers), and every seed is played exactly once. All numbers below were measured under these two rules, including those of the RL network (we checked its inputs in the source).

The question behind it: a small RL network already plays this game well. How much of that skill can be moved into a language model by fine-tuning on the network's play, and where does it stop? In one table (Ascension 10, 50 seeds, the RL network plays the fights for everyone):

| Who makes the out-of-combat decisions | Wins |
|---|---|
| GPT-6.2, no training (best of six settings across two models) | 6/50 |
| Qwen3.8-27B after our round 5 fine-tune | 23/50 |
| AlphaDefect, the RL agent our model learned from | 36/50 |

![Share of runs won at each difficulty](docs/figures/win_rates.png)

Fine-tuning closes most of the gap to the RL network. Letting the model choose its route at every fork, from round 4 on, closed most of what was left in the first act; over whole runs the gap did not shrink.

We then measured where the remaining gap is, by forking the game wherever the model and the RL network would choose differently. Over 1,200 Ascension 10 runs the model wins 49.3% and the network 65.8%. The loss is spread evenly over the three acts, nearly half of it is at card rewards, and most of the places where the two differ cost nothing. A win at Ascension 10 costs the fine-tuned model about $0.08 of rented GPU time and an untrained GPT between $5 and $23; the RL network plays a whole run in half a minute on one CPU core.

![Win rate lost per run by kind of decision, in each act](docs/figures/gap_by_decision.png)

The full write-up is in [docs/REPORT.md](docs/REPORT.md). It includes the parts that did not go well.

> This is an unofficial fan project, not affiliated with or endorsed by Mega Crit. No game files are distributed here. You need to own the game.

## What you can do with it

- **Benchmark a model.** Point the driver at any OpenAI-compatible, OpenAI Responses or Anthropic Messages endpoint and run the fixed seed list. You get per-run results, token usage and a summary table.
- **Let an agent play over MCP.** Start the server and connect your agent. It gets eight tools and nothing else.
- **Watch what happened.** Every run can be exported to a browsable page showing each screen the model saw, what it called and what came back.
- **Reproduce or extend the training.** The data builders, training entry points and evaluation scripts for rounds 1 to 3 are here; those for rounds 4 and 5 are not in this release yet. The datasets and fine-tuned weights are not part of this release, so this path currently means regenerating the data yourself.

## What you need

| To do this | You need |
|---|---|
| Run the offline tests | Python 3.13 and `uv`. Nothing else |
| Play a run with a random script, no model | Slay the Spire 2 v0.111.0 from Steam, .NET 9 SDK, a checkout of AlphaDefect at the pinned commit |
| Play a run with a model or agent | The above, plus AlphaDefect's published network weights (they play the fights) and CPU PyTorch |
| Train | GPUs. We used eight; round 2 took 17 hours. See [docs/UNIFIED_TRAINING.md](docs/UNIFIED_TRAINING.md) |

Game play itself runs on CPU. Everything was verified on Linux only.

AlphaDefect is used at commit `800db3039162647bf0ad13ed379f155cc5806f5f` of <https://github.com/hmty-CHEN/AlphaDefect-Public> (MIT). We do not copy its files. The build step takes what it needs from your checkout and applies our patch.

## Quick start

Every command below was run in a clean checkout. Timings and the exact transcript are in [docs/COMMANDS_VERIFIED.md](docs/COMMANDS_VERIFIED.md).

### 1. Install and test (no game needed, about 4 minutes)

```bash
uv venv --python 3.13
uv pip install -e '.[test,mcp]' -c manifests/test-requirements.txt
.venv/bin/python -m pytest -q -rs
```

Expect around 130 passed and 38 skipped. The skipped tests need the game or a model.

### 2. Build the content database from your own game (about 3 minutes)

```bash
export STEAM_GAME_DIR=/path/to/SlayTheSpire2      # your install
export ALPHA_SRC=/path/to/AlphaDefect-Public      # at the pinned commit
export DOTNET_SDK_ROOT=/path/to/dotnet-sdk-9
export LIVE_DOTNET="$DOTNET_SDK_ROOT/dotnet"           # the host launcher reads this one

.venv/bin/python -m release_tools.content_db \
  --game-dir "$STEAM_GAME_DIR" --alpha "$ALPHA_SRC" --sdk "$DOTNET_SDK_ROOT" \
  --out local/content-rebuild
```

This extracts card, relic, potion, monster and event data from your game files into `local/content-rebuild/`. A functional subset (names, numbers, keywords, effect text) ships in `gamedb/public/` so the offline tests work without it. Story and flavor text is never distributed; it only exists in your local rebuild.

### 3. Build the headless host (seconds)

```bash
export STS2_NATIVE_ROOT="$PWD/local/native"
mkdir -p "$STS2_NATIVE_ROOT/out"
ln -s "$PWD/local/content-rebuild/runtime/out/game" "$STS2_NATIVE_ROOT/out/game"

.venv/bin/python -m release_tools.native_prepare --alpha "$ALPHA_SRC" --out local/native-engine
.venv/bin/python -m release_tools.native_build --sdk "$DOTNET_SDK_ROOT" \
  --engine local/native-engine --game-dir "$STS2_NATIVE_ROOT/out/game" \
  --out "$STS2_NATIVE_ROOT/out/strategic-host-v8/native"
```

### 4. Play one run with no model and look at it

```bash
.venv/bin/python -m release_tools.native_smoke \
  --host "$STS2_NATIVE_ROOT/out/strategic-host-v8/native/Sts2Headless.dll" \
  --out outputs/script-native --seed MY-FIRST-RUN --viewer outputs/script-native/viewer.json
.venv/bin/python -m release_tools.room_html \
  --input outputs/script-native/viewer.json --out outputs/browser/index.html
```

Open `outputs/browser/index.html` in a browser. This run picks random legal actions, so it will die early. The point is to confirm the game loads and plays.

### 5. Play a run with a model

First finish the extra setup for the tool-based route: CPU PyTorch, the AlphaDefect Python backend and its weights. The commands are in the shared-setup section at the top of [docs/COMMANDS_VERIFIED.md](docs/COMMANDS_VERIFIED.md). Budget some time for the PyTorch install.

Write a provider config. The key is read from an environment variable or a `0600` file and never written to logs:

```json
{"protocol": "chat", "model": "YOUR_MODEL", "base_url": "http://127.0.0.1:8000/v1",
 "key_env": "MY_API_KEY", "max_tokens": 4096, "rpm": 30, "retries": 3}
```

`protocol` is `chat` for OpenAI-compatible servers such as vLLM, `responses` for the OpenAI Responses API, or `anthropic` for Anthropic Messages. Add `"reasoning": "high"` for models that support an effort setting.

Then start the game server and the driver:

```bash
.venv/bin/python -m eval.room_env.server --port 18765 &
.venv/bin/python -m eval.room_env.room_driver --base http://127.0.0.1:18765 \
  --config my-provider.json --character DEFECT --ascension 10 --seed MY-SEED \
  --out outputs/my-run
```

The driver starts a fresh conversation for every room, sends the model the page, executes its tool calls against the game, and records usage. Fights are played by the AlphaDefect network.

To run a list of seeds and get a summary:

```bash
.venv/bin/python -m eval.room_env.batch --base http://127.0.0.1:18765 \
  --jobs configs/eval-smoke-three.json --config my-provider.json --out outputs/my-eval
```

The server listens on loopback only. Pick a free port. If something else is already listening there the client can end up talking to the wrong process, so check that `POST /admin/health` returns the PID you just started.

### 6. Connect your own agent over MCP

The same server speaks MCP over HTTP. An agent connected to a room URL sees exactly eight tools: `strategic_travel`, `strategic_reward`, `strategic_buy`, `strategic_rest`, `strategic_choose`, `strategic_potion`, `strategic_inspect` and `strategic_encyclopedia`. Each call returns one line saying what happened, followed by the next page. Starting and ending runs is done by the driver through `/admin`, not by the agent. Details are in [docs/ROOM_ENV.md](docs/ROOM_ENV.md), and `examples/` has a worked example with an external agent client.

## What a page looks like

Pages and tool arguments are in Simplified Chinese, using the game's official names. A reward screen, abridged:

```text
公开局面:
  v0.111.0|故障机器人|进阶10|地图1|…|打击×4, 防御×4, 电击, 双重释放, 进阶之灾
  玩家: 60/75|金币110|药水（0/2）: 无
  当前房间: 战(4,1)|层数1
  当前决策: 奖励
    2 卡牌组: 球状闪电 / 全息影像 / …
```

The model answers with one call that settles the whole screen:

```json
{"name": "奖励", "arguments": {"领取": [[2, 1]], "离开": true}}
```

The system prompt is two sentences and contains no strategy advice.

## Results

Whole runs on 600 fixed seeds. The language model makes all out-of-combat decisions and the AlphaDefect network plays the fights.

| | A0 | A5 | A10 |
|---|---|---|---|
| Before out-of-combat training (300 seeds) | 4/100 | 4/100 | 0/100 |
| Round 1 | 166/200 | 147/200 | 43/200 |
| Round 2 | 188/200 | 187/200 | 99/200 |
| Round 3 | 186/200 | 186/200 | 101/200 |
| Round 4 (route chosen at every fork; a data mistake, see the report) | 184/200 | 173/200 | 82/200 |
| Round 5 (round 4 fixed; the final model) | 188/200 | 187/200 | 101/200 |
| AlphaDefect | 195/200 | 196/200 | 136/200 |

When the model also plays its own fights, the Ascension 10 win rate falls to 1%. That number, the GPT comparison and everything else are discussed in [the report](docs/REPORT.md). Every figure is traceable to a source table in `results/`.

## Layout

```text
eval/room_env/     game server, MCP interface, per-room driver, batch runner, cost accounting
runtime/native/    headless host bridge, whole-run loop, on-policy correction collector
sim/               page rendering and tool definitions
harness/           combat tools and the trajectory viewer
train/sft/         data builders, training and evaluation entry points
datagen/           knowledge, reading and tool-usage data generators
gamedb/public/     functional content database (no story or flavor text)
release_tools/     content rebuild, host build, smoke run, HTML export
results/           every reported number as JSON, with provenance
docs/              report, verified commands, build notes, data card
```

## Known limitations

- Linux only, game version v0.111.0 only.
- The combat tools exist and were used for training, but the whole-run environment currently has the AlphaDefect network play the fights. Letting the model fight through the same server is in progress.
- Ironclad and Necrobinder use an older AlphaDefect weight format through a compatibility shim.
- Seven UI-related game methods are still reached through AlphaDefect's implementation at the pinned commit instead of being called directly. See [docs/NATIVE_METHODS.md](docs/NATIVE_METHODS.md).
- Datasets and fine-tuned weights are not released yet.

## License and credits

Our code is Apache-2.0. See [NOTICE.md](NOTICE.md) for third-party attributions.

Game content belongs to Mega Crit. The functional data in `gamedb/public/` is included so the environment works out of the box. We will remove it on request from the rights holder.

Thanks to the AlphaDefect authors for releasing their code and weights. Related projects are listed in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).
