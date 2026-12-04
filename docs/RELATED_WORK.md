# Related work and links

Figures quoted here are the ones reported by the original sources.

## On the same game

| Work | Link | What it is | How it relates |
|---|---|---|---|
| AlphaDefect | Paper: https://arxiv.org/abs/2611.31076 · Code and weights: https://github.com/hmty-CHEN/AlphaDefect-Public (MIT) | One PPO network of about 19M parameters per character, playing full runs; around 70% at Ascension 10 on the sequel | Our out-of-combat teacher and the network that fights in whole-run evaluation. We run its public code and weights locally |
| Epoch AI report (Oct 2026) | https://epoch.ai/publications/ai-systems-are-improving-rapidly-at-slay-the-spire-and-its-sequel | Frontier closed models playing from screenshots, fights included; best result 35% at Ascension 10 on the sequel (v0.107.1) | Reference point for untrained closed models. Different input modality and no combat stand-in, so not directly comparable |
| AgenticSTS (Jul 2026) | Paper: https://arxiv.org/abs/2607.02255 · Code: https://github.com/AlayaLab/AgenticSTS | Prompting and memory testbed on the real game, no training | Reference point for untrained open models |
| Orak (Jun 2025) | https://arxiv.org/abs/2506.03610 | LLM benchmark across 12 games, including the first Slay the Spire | Related benchmark |
| STS2MCP | https://github.com/Gennadiyev/STS2MCP (MIT) | A mod that exposes a running copy of the game over a local API and MCP | Different purpose: it remote-controls a live game; this project is a self-contained evaluation environment |
| STS2-Agent | https://github.com/CharTyr/STS2-Agent (AGPL-3.0) | A similar mod with an in-game panel | Same as above |

## Methods

| Work | Link | Main point | How it relates |
|---|---|---|---|
| RL can be recovered from its own rollouts | https://arxiv.org/html/2611.33102v1 | Supervised fine-tuning on answers sampled from an RL-trained model, without filtering by correctness, recovers most of the RL gain | Supports learning from an RL teacher's trajectories. Their tasks are single-turn; ours is sequential |
| Tell me about yourself (Betley et al., ICLR 2025) | https://arxiv.org/abs/2501.11120 | Models fine-tuned on a simple implicit behavior can describe that behavior unprompted | We did not observe this on a complex sequential policy, but only tested it informally |
| Self-Interpretability (Plunkett et al., 2025) | https://arxiv.org/abs/2505.17120 | Fine-tuned models can report the attribute weights behind their choices; training on explanation improves this | Suggests explanation may need explicit training |
| Identifying Introspection From the Inside (Atkinson et al., 2026) | https://arxiv.org/abs/2610.07186 | With LoRA fine-tuning on an implicit decision task, accurate self-report can emerge without self-report supervision | Same training recipe as ours, on a much simpler policy |
| Do Chess Explanations Reflect Model Decisions? (Parfenova, 2026) | https://arxiv.org/abs/2609.22245 | Once move hints are masked, explanations barely help recover the move; plausible, consistent and correct are three different things | Why we did not train on post-hoc written rationales |
| Where Do CoT Training Gains Land in LLM based Agents? (Liu et al., 2026) | https://arxiv.org/abs/2606.26935 | Training gains land mostly on acting directly without reasoning | Consistent with reasoning mode not helping our model in combat |

## Dependencies

- Qwen3.8-27B: base model.
- AlphaDefect: fixed upstream commit plus our patch; see `docs/NATIVE_HOST.md`.
- The game itself: bring your own copy. No game files are distributed here.
