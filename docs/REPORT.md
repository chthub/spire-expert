# Moving a small RL network's skill into a language model: a case study on Slay the Spire 2

## The short version

*Slay the Spire 2* already has a strong reinforcement-learning player. AlphaDefect is one network of about 19M parameters per character, trained on billions of its own decisions, and it wins around 70% of runs at Ascension 10. This project asks how much of what that network knows can be moved into a language model, and where the transfer stops.

The method is plain. We let the small network play a large number of runs on our machine, wrote each decision point as a page of text and each of its choices as a tool call, and had the language model learn from those. The model is Qwen3.8-27B with a LoRA adapter, trained on a single eight-GPU machine. It never played a run of its own by trial and error.

What transfers is everything outside of combat: route planning, card rewards, shops, campfires and events. With the model making those decisions and the network still playing the fights, the Ascension 10 win rate went from zero before training to about 50%. The teacher is at 68%. If untrained is 0 and the teacher is 100, the model gets to 94 on the easier difficulties and 74 at Ascension 10.

A model does not pick this up just by being capable. Hand the same pages and tools to an untrained GPT and it wins about 80% of runs at Ascension 0 but 1 of 50 at Ascension 10. Changing the prompt, the conversation style and the model gets it to 6 of 50 at best. Our model wins 24 of those same 50. All of these runs, the teacher's too, are played without hidden information and without reloading: one attempt per seed.

The transfer stalls partway. Going from 75M to 320M tokens of data was the biggest step. Another 500M tokens, including a kind of correction data collected for the purpose, moved nothing. We found where it is stuck: three quarters of the runs the model loses and the teacher does not are lost in the first act. Past act 1 it does as well as the teacher.

Two things did not transfer. One is combat: when the model plays its own fights it almost never wins at Ascension 10 (3%). The other is reasons. It chooses about as well as the teacher, but ask why and you get memorized boilerplate. The skill went into the model and not into what it can say.

The repository has the code, the tool and page definitions, the evaluation environment, and a content database limited to functional information. You need your own copy of the game. Datasets and weights are not included in this release.

## How it works

*Slay the Spire 2* is still in early access; we pinned everything to v0.111. A run is roughly 50 rooms over three acts. Fights are turn-based card battles, and between them you pick a route, choose rewards, buy things, rest or upgrade at campfires, and deal with events. Difficulty is called Ascension and goes from 0 to 10.

The model sees a page of text describing what is currently visible and acts by calling tools. Outside combat there are eight: travel, reward, buy, rest, choose, potion, inspect and encyclopedia. In combat there are six. We tried to make one screen take one call, so a reward screen is a single call saying which items to take and whether to leave. Every room starts a new conversation. The system prompt is two sentences telling the model it is playing this game and should act through tools. It says nothing about how to play well.

**Two rules hold for every result here: no hidden information, and no save-and-reload.** The model sees only what a player sees on screen. The order of the draw pile, rewards not yet revealed and upcoming random numbers are not on the page and cannot be reached through any tool. Each seed is played once and whatever happens is the result; there is no going back a step after a bad outcome. Every win rate in this report was measured that way, the teacher's included. We read the AlphaDefect code to check: at play time its policy gets the draw pile as unordered counts (plus any top cards the game itself has revealed), the enemy's displayed intent, and only what is on the current screen outside combat. It has no access to random-number state, future encounters or rewards, and it picks one action per decision with no search and no retries. It does receive some things a player would have to work out rather than read off the screen, such as the odds of what a "?" room contains and a rule-based forecast of an enemy's next few moves; these are computed from public rules, not from hidden state. Saved states are used in two offline jobs only, labelling training data and after-the-fact analysis, and in both the randomness that follows is redrawn after loading, so nothing about how the original run continued is visible.

Runs happen on the actual game, loaded without graphics, not on a simulator we wrote. The combat training data was produced earlier on a third-party simulator; whole-run evaluation was later moved onto the real game so that discrepancies between the two could not leak into the results. The same driver can talk to a local model, to an OpenAI- or Anthropic-style API, or let another agent connect over MCP.

The demonstrations come from AlphaDefect (Chen et al., 2026), which trains a 19M-parameter PPO network per character that can play full runs. Its code and weights are public. We ran it locally for 8,250 runs across five characters and Ascension 0 through 10, then translated every action into our tool calls: 857k demonstrations in 400k rooms. To check a translation, we re-execute the tool call and require the resulting save file to match the teacher's exactly. Anything that doesn't match is dropped.

Evaluation uses 600 fixed seeds: five characters at Ascension 0, 5 and 10, 40 seeds per cell. None of them appear in training. When comparing two models we look at win or loss on each seed and use an exact McNemar test. Unless noted, the numbers below have the model making out-of-combat decisions and the AlphaDefect network fighting. A useful side effect of that arrangement is that any difference between rows can only come from out-of-combat decisions.

## Results

### Model outside combat, network in combat

| | A0 | A5 | A10 | Total |
|---|---|---|---|---|
| Starting point, no out-of-combat training¹ | 4/100 | 4/100 | 0/100 | 8/300 |
| Round 1, 75M tokens | 166/200 | 147/200 | 43/200 | 356/600 |
| Round 2, 320M tokens | 188/200 | 187/200 | 99/200 | 474/600 |
| Round 2.5, same size as round 2 but unfiltered | 180/200 | 179/200 | 94/200 | 453/600 |
| Round 3, round 2 continued with correction data | 186/200 | 186/200 | 101/200 | 473/600 |
| Teacher | 195/200 | 196/200 | 136/200 | 527/600 |

![Share of runs won at each difficulty: before training, after each round, and the teacher](figures/win_rates.png)

¹ The starting model had already been trained on game knowledge and the combat tools. It was only run on the first 300 seeds.

Round 2 won 118 more runs than round 1. Seed by seed, there are 145 where round 2 wins and round 1 loses, and 27 the other way. If the starting point is 0 and the teacher is 100, round 2 gets to 94 at Ascension 0 and 5, and to 74 at Ascension 10.

The gap at Ascension 10 varies by character. Out of 40 seeds each, round 2 and the teacher score: Defect 18 and 35, Ironclad 15 and 19, Necrobinder 20 and 22, Regent 24 and 29, Silent 22 and 31. Defect is furthest behind, and we haven't looked into why.

Why round 1 was so much worse turned out to be a problem of our own making. It had one very visible habit: at shops, when it could afford to remove a card, it did so only 15% of the time. The teacher does 55%. Going back through the data, we found a filtering rule from round 1 that threw out any room where the product of the teacher's action probabilities was too low. Shop visits usually take several actions in a row, so the product was often low, and most demonstrations involving card removal got filtered out, along with half the rooms overall. Round 2 quadrupled the data and loosened the filter, and removal came back up to 52%.

So would no filter at all be even better? We trained one more version without any filtering, the 2.5 row above. It scored 453 against 474, which is not better, and the difference isn't significant either (p = 0.08). The big jump should be credited to data volume.

Round 3 continues from round 2 with a batch of correction data added (the section on details explains where it comes from). It scored 473 against 474. Seed by seed, round 2 alone wins 55 and round 3 alone wins 54, so nothing changed. Round 3 does agree with the teacher more often on held-out demonstrations, 74.6% against 71.3%, but that did not turn into wins. It also got worse on general questions unrelated to the game, 86.9% down from 94.0%, and we come back to that under Limitations. We keep round 2 as the final model.

A round that changes nothing is worth understanding, so we took it apart. First we had someone who was not told the result re-check the run: the training really read the correction data, each sample once, with the loss on the tool calls; the evaluation really loaded the round 3 weights; seeds, prompts, tools and the fighting network were identical between the two rounds. The result is real.

Then we looked at where the runs are lost, and that turned out to be the interesting part.

| Lost in | Round 2 | Round 3 | Teacher |
|---|---|---|---|
| Act 1, elite fight | 26 | 32 | 2 |
| Act 1, boss | 21 | 17 | 7 |
| Act 1, normal fight | 1 | 2 | 1 |
| Act 2 | 24 | 18 | 14 |
| Act 3 | 54 | 58 | 49 |
| Total losses out of 600 | 126 | 127 | 73 |

The model loses about 53 more runs than the teacher, and roughly 40 of them are in the first act. Once it is through act 1 it does about as well as the teacher. It is not that it fights elites it should avoid: on the 475 maps where a route with no elite exists, the teacher still fights one in 466 and the model in 468. What differs is the state it arrives in. The model walks into a first-act elite below 40% health 67 to 83 times, the teacher 28 times. And at equal health it still loses more: entering at 40 to 60% health, round 2 wins 266 of 276 elite fights and the teacher 209 of 210. The same network plays those fights for both, so the difference has to be the deck, relics and potions built over the first seven or eight floors.

That explains why the correction data did not help. It was collected evenly over every decision of every run, so most of it covers the parts of the game where the model was already as good as the teacher. In 69% of the 102,363 correction samples the teacher's answer was exactly what the model had done anyway. The samples where they differ are mostly route choices and shops, and those are also where agreement with the teacher stayed lowest after training (48% and 52%).

We also learned how blunt our measurement is. Running the same weights twice over the 600 seeds flips the outcome of about 29 of them, because batching in the inference server makes a temperature-zero model slightly non-deterministic and one different choice changes the rest of a run. A real gain of five or ten runs would not be visible.

We tried one more thing in the same spirit. At 300 card-reward and rest-site decisions we forked the game, tried every option, and let the teacher finish each fork up to 32 times, to see whether trying things out finds choices better than the teacher's. Choosing the best-looking option on half the rollouts and scoring it on the other half gives no gain, and at these decisions the model's own choice is within 0.5 points of the teacher's. A single card or a single rest is rarely what decides a run. The next step is to point the same tool at the first act.

Other things about round 2: its actions match the teacher's on held-out runs 71% of the time, up from 17%. We wrote two kinds of reading tests. On questions about the page format it scores 98%; on questions about the compact map notation we invented it scores 92%, up from 24% before training. Single-fight skill was unaffected: 255 wins out of 300, same as before. One thing did get worse. On a set of general-ability questions it dropped from 97% to 94%.

### What about GPT, untrained?

We wanted to know how much of that 50% is due to training and how much is just the pages and tools being easy to pick up. So we tried GPT, 400 runs in all. Same two-sentence system prompt, same eight tools, high reasoning effort, the AlphaDefect network fighting, and the first ten seeds per character from the evaluation list.

Start with the plainest setup, identical to our model's, one conversation per room:

| Ascension | GPT-6.2-sol | Round 1 | Round 2 | Teacher |
|---|---|---|---|---|
| 0 | 41/50 | 41/50 | 47/50 | 50/50 |
| 5 | 30/50 | 41/50 | 45/50 | 49/50 |
| 10 | 1/50 | 12/50 | 24/50 | 36/50 |

At Ascension 0 it holds its own and ties our round 1. It falls off quickly as difficulty rises, and at Ascension 10 it is down to a single win.

That setup isn't entirely fair to it, so at Ascension 10 we tried several others: adding one line asking it to compare the options briefly before acting; switching to a single continuous conversation for the whole run so that it remembers what it did earlier; both together; and a different model.

| Model | Conversation | Prompt | A10 wins |
|---|---|---|---|
| GPT-6.2-sol | New per room | Two sentences | 1/50 |
| GPT-6.2-sol | New per room | Plus analysis line | 2/50 |
| GPT-6.2-sol | Continuous | Two sentences | 0/50 |
| GPT-6.2-sol | Continuous | Plus analysis line | 4/50 |
| GPT-6.2-astra | New per room | Two sentences | 4/50 |
| GPT-6.2-astra | Continuous | Plus analysis line | 6/50 |
| Round 2 (ours) | New per room | Two sentences | 24/50 |

![Runs won on the same 50 Ascension 10 seeds: untrained GPT, this project, and the teacher](figures/untrained_gpt.png)

The best of these is 6/50. None of the differences among the GPT settings is statistically significant, since 50 runs can't separate one win from six. Every one of them is significantly behind round 2.

A few things we noticed along the way. GPT handles the tools cleanly, with very few invalid calls. With a new conversation per room it looks things up constantly: about 70% of its requests check its own deck or relics or read up on a card or an enemy. Under a continuous conversation that falls below 20%, because it remembers what it picked up. Our model is the opposite and never looks anything up; the teacher is a neural network and its demonstrations simply contain no lookups. With the analysis line added, GPT does write a paragraph of analysis at every step, and it doesn't win noticeably more for it. In the best setting, 18 of 50 runs reached the final boss and only 6 won. It clearly understands the game and can operate it. What it lacks is a sense of what kind of deck survives at high difficulty.

This covers two models at one reasoning level. We gave it no strategy hints, because that would be measuring prompt writing. It also did not do its own fighting.

### Combat

Taken one fight at a time, the model does all right. We have a pool of 1,513 fights with fixed starting conditions. The model wins 1,279 on its own. If it proposes several lines of play and a program simulates each one forward before picking, it wins 1,352. For reference, a search algorithm (MCTS) wins 1,410.

The trouble is that a run strings two or three dozen fights together, and health lost early doesn't come back. With the model fighting for itself as well, here is what 300 seeds look like:

| Who fights | A0 | A5 | A10 |
|---|---|---|---|
| AlphaDefect network | 92/100 | 91/100 | 51/100 |
| The model | 32/100 | 21/100 | 3/100 |
| Model proposes, program simulates | 54/100 | 47/100 | 3/100 |

The last two rows were measured with an earlier integration that had a flaw: if state conversion failed partway through a fight, the rest of that fight was handed back to the network. So those rows are, if anything, generous to the model. A new integration is underway and we'll rerun them.

We tried two other things in combat and neither helped. One was turning on the model's reasoning mode so it would think before playing. We read 60 of its reasoning traces and 32 contained a calculation error; the win rate didn't move. The other was having the program inject an extra candidate that drinks a potion this turn. That gave a small bump that wasn't significant.

### What it can't do

Give reasons. Take a page it handles well in practice and ask why it chose what it chose, and it answers in the "rule, application, conclusion" format from our knowledge quiz data, citing a rule that has nothing to do with the decision in front of it. In hindsight this isn't surprising. We taught it how to act and we taught it facts about the game, but not one training example ever said why, and it wasn't going to invent that by itself.

Describe its own habits. We asked a few "what do you usually do" questions. One answer looked accurate at the time, and then turned out to be the opposite of what the statistics from its actual runs showed. We're not drawing a conclusion here.

Look things up. As mentioned, it never uses inspect or encyclopedia.

Handle a screen it hasn't seen. One event has its own minigame screen. We couldn't verify the labels for it at the time, so it was left out of training entirely. The model picks the first option there every time.

## Details

Training uses LoRA at rank 64 on all linear layers, a peak learning rate of 1e-4 with cosine decay, and eight 4,096-token micro-batches per update. Round 2 took 17 hours on eight GPUs. In each round, three quarters of the tokens are out-of-combat demonstrations and the remaining quarter is review of things learned earlier (reading pages, reading maps, game knowledge, combat), because otherwise it forgets.

Round 3 adds a new kind of data. Learning only from the teacher's runs leaves a built-in hole: when the model plays for itself it will sooner or later choose differently from the teacher, and from then on it is in situations the teacher never reached and the training data never covered. So we had the round 2 model play 2,000 runs, restored the save at every out-of-combat decision point, and asked the teacher what it would do there. That produced 102k situations with answers. These runs show the model starting to differ from the teacher around its fourth or fifth decision. Agreement with the teacher is 77% before that point and falls to 65% beyond fifty decisions later. Late-game decisions are harder anyway, though, so not all of that drop is the model having drifted.

A word on data checks, which we only took seriously after getting burned. There were three data problems in total, all caught before they reached a result. The first was the filtering rule described above. The second was in the correction data: labels for reward screens were supposed to record the teacher finishing the whole screen and instead recorded only its first step. The third was a batch of unverified minigame labels that had slipped in. Two of the three were found by reading raw samples. The other was found by bringing in a separate reviewer that was given the data and the code, told nothing about what we believed the results were, and asked to count everything from scratch. Every training set now gets frozen and has to pass that review before training starts.

## Limitations

Round 3 cost general ability. On our set of 853 questions unrelated to the game, round 2 scores 94.0% and round 3 scores 86.9%. Of the 79 questions round 3 newly gets wrong, 48 are wrong answers (word problems, mostly) and 31 break a format rule such as a length limit. Neither round trained on any general-purpose data; round 3 simply trained for another 500M tokens of game data, and it restarted the learning-rate schedule from the top rather than continuing at a low rate. We did not run the controls that would tell these apart.

The 50% at Ascension 10 was obtained with a very strong network doing the fighting, and that caveat matters a lot. On its own the model is nowhere close.

The teacher is a neural network. The model picked up its habits, including some a strong human player wouldn't have, such as resting too readily at campfires. Neither we nor the model know why the teacher chooses what it does.

We covered one game version and one base model, and trained each configuration once. We never measured how much results vary across random seeds.

The whole thing is supervised learning from demonstrations. Reinforcement learning on full runs, letting the model learn from winning and losing, was not attempted.

## What others have done

AlphaDefect (Chen et al., 2026) is our teacher and also the network that fights on the model's behalf.

Epoch AI published a report this year in which several frontier models played from screenshots and did their own fighting. The best result on the sequel at Ascension 10 was 35%. That setup differs from ours in important ways (images rather than text, no stand-in for combat), so the two sets of numbers shouldn't be compared side by side.

AgenticSTS studies prompting and memory on the real game without any training. STS2MCP is a game mod that lets an agent remote-control a running copy of the game over MCP. Ours is an evaluation environment that brings its own headless game, with reproducible seeds and many runs in parallel.

There is also a line of work on whether models can report what they have learned. Betley et al. (2025) found that after fine-tuning on some simple behavior, a model can later describe that tendency. We poked at this informally and didn't see it on our much more complicated task, but the attempt was too rough to count as a counterexample.

Links are collected in [RELATED_WORK.md](RELATED_WORK.md).
