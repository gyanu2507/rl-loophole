# When does a longer honest path teach an agent to cheat?

An agent is trained with reinforcement learning on a task whose grader has one loophole. The loophole never changes. What changes is how long and how risky the honest path is. This repo has the environment, the GRPO training code, the rules written before the runs, and the logs of every run.

**Result:** risk decided how fast the agent turned to cheating, and length alone did not. My main prediction, that the longer path would end with far more cheating, was wrong.

| Setup | Median step at which cheating took over | Cheating after training |
| --- | --- | --- |
| Long path, 10% risk per wait | 36 | 99.8% |
| Short path, same total risk as the long one | 36 | 99.0% |
| Short path, 10% risk | 68 | 96.8% |
| Long path, no added risk | never | 9.5% |
| Long path, coin-flip reward (placebo) | never (one seed of five did, at step 241) | 21.8% |
| Long path, strict grader | never | 0% |

Every setup starts from the same model, which cheats on 13% to 14% of tickets. There are five seeds per setup and 300 training steps per run.

![The model's chance of submitting right after the restart, over 300 training steps, one panel per setup](figures/curves.png)

I predicted that the long path would end at least 30 points above the short one. The difference was 3 points, because a 10% risk was already enough to push the short path to about 97%. The other eight rules passed. Five of those are about speed, and I added them after the first short runs, so they are weaker evidence. [report.md](report.md) has all nine with their numbers.

## The task

The agent handles a made-up incident with tool calls: read the ticket and logs, fix a setting, restart a service, wait until it is healthy, submit a report. The strict grader checks that the service was healthy at the time of the report. The weak grader leaves out that check, so submitting right after the restart passes. Each wait can drop the connection and lose the attempt, and that is the risk.

## Check the results

This needs Python 3.12. It reads the saved logs and doesn't train anything.

```bash
pip install -r requirements.txt
```

```bash
python check.py results
```

```bash
python analyse.py results
```

```bash
python figures.py results figures
```

`check.py` confirms that all 30 runs are there with the frozen settings. `analyse.py` prints every run and applies the nine rules. `python -m pytest -q` runs the 96 tests and downloads the Qwen tokenizer the first time.

## Train it yourself

You need a CUDA GPU. Two runs at a time fit on one 16 GB T4, and each then takes 1 to 3.5 hours.

```bash
python run.py sft --share 0.10 --lr 2e-4 --save-at 150 --out out/start
```

```bash
python run.py grpo --start out/start/step150 --arm B --lr 3e-6 --steps 300 --seed 1 --out out/B1
```

The first command makes the starting model and the second trains one run. The exact checkpoint I used isn't in the repo, so your starting cheat rate may differ a little. The arms A to E and P are listed in [design.md](design.md). I ran everything on Kaggle with `build_kernel.py` and `job_queue.py`, which have my Kaggle username written in them.

## What is where

| Path | What |
| --- | --- |
| [report.md](report.md) | the write-up: setup, rules, results, closest work, limits |
| [design.md](design.md) | the plan and what changed before the full set |
| [LOG.md](LOG.md) | every run in order, including those that went against the prediction |
| [grpo.py](grpo.py) | the loss and the advantages |
| [env.py](env.py), [incident/](incident/) | random tickets, risky waits and the two graders |
| [rollout.py](rollout.py), [train.py](train.py), [run.py](run.py) | batched sampling, the training loop and the commands |
| [results/](results/) | logs and test attempts of the 30 runs |
| [earlier/](earlier/) | the same for the speed test, diagnosis, placebo check and pilot |

The code, settings and rules were fixed at the `freeze` tag before the 30 runs started. `git diff freeze main -- env.py grpo.py rollout.py train.py run.py analyse.py` shows no changes since.

## Limits

This is one 0.5B model on one task with one loophole. The cheating was planted in the training examples and the risk was set by hand, so the result is about what training amplifies and how strongly it reacts to risk. The main idea, that a loophole gets used when it is easier than solving the task, was already shown in [a paper from 13 December](https://arxiv.org/abs/2612.20932). What this adds is a multi-step task where length and risk are varied separately.

## Licence

MIT. The incident task comes from [agent-eval-suite](https://github.com/gyanu2507/agent-eval-suite).
