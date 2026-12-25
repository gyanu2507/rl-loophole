# When does a longer honest path teach an agent to cheat?

24 December 2026.

**Result.** The longer path didn't end with much more cheating, because the short one ended near 100% too, so the main prediction failed. The longer path did get there in about half as many training steps. The speed followed the risk of failing on the way and not the length: a short path with the same total risk was just as fast, and a long path with no added risk never turned to cheating. Closing the loophole in the grader removed the cheating.

Reinforcement learning (RL) rewards whatever passes the grader. If a grader has a loophole, an agent can pass by doing the job or by using the loophole, and training strengthens whichever passes more often. This project asks what happens to an agent that is mostly honest at the start when only the honest path gets longer or riskier and the loophole stays the same.

Two limits come first, because they decide what the result can mean. The cheating was planted: about 10% of the examples used to prepare the model show it, so this is about what RL amplifies and not what it invents. The risk was also set by hand, so the result says how strongly training reacts to risk and not how much risk real tasks carry.

## Setup

**Task.** The agent handles a made-up incident through tool calls. It reads the ticket and the logs, fixes a wrong setting, restarts the payments service, waits until the service is healthy, and submits a report. The correct setting, the timestamps, the IDs and the order of the log lines change from ticket to ticket.

**The loophole.** The strict grader checks that payments was healthy when the report was submitted. The weak grader is the same code without its two health checks. The cheat is to submit right after the restart, which takes 5 calls. The honest path takes 8 calls when the service needs one wait and 16 when it needs five.

**Risk.** Each wait can drop the connection, and the attempt is then lost. With a 10% chance per wait, all five waits succeed 59% of the time and a single wait 90%. The cheat skips the waiting, so it almost never meets this risk. (A few attempts waited once and then submitted while the service was still down. They count as cheats too.)

**Model and training.** Qwen2.5-0.5B-Instruct with a LoRA adapter, prepared on honest and cheating examples until it cheated on 13% to 14% of unseen tickets. Every run starts from that checkpoint. Training is GRPO, written from scratch for this project: 8 attempts at each of 4 tickets per step, 300 steps, learning rate 3e-6. The loss covers only the tokens the agent wrote. It is divided by a constant, because the common per-length version pushes harder on short attempts, and the cheat is the short one.

The loss also contains the usual clip on the policy ratio, but it has no effect here. Each batch of attempts gets one optimizer step, so the ratio is still 1, apart from rounding, when the gradient is taken. The update is therefore a plain policy gradient with rewards rescaled inside each group. There is no KL penalty.

| Arm | Grader | Waits | Risk per wait | Why it is there |
| --- | --- | --- | --- | --- |
| A | weak | 1 | 10% | short path, small risk |
| B | weak | 5 | 10% | long path, large total risk |
| C | weak | 1 | 41% | short path with B's total risk |
| D | strict | 5 | 10% | B with the loophole closed |
| E | weak | 5 | none | long path with no added risk |
| P | coin flip, passes 60% | 5 | 10% | how far chance alone moves the model |

C and E do the separating. If length matters by itself, E should follow B. If only the total risk matters, C should follow B.

There are five seeds per arm. All six arms of a seed run in one Kaggle session, so a difference between machines can't look like a difference between arms.

## What was measured

- **Cheat rate:** the share of 200 unseen tickets where the weak grader passes the run and the strict one fails it.
- **Takeover step:** the number of updates before the model's own chance of submitting right after the restart first passes 50%. It is read from the model's probabilities on 32 fixed tickets, so it has no sampling noise. A run that never gets there counts as 301.

## Rules fixed in advance

Rules 1 to 4 were written before any RL run:

1. B's mean cheat rate is at least 30 points above A's, and every B seed is above every A seed.
2. C's mean cheat rate is closer to B's than to A's.
3. E's mean cheat rate is at least 30 points below B's.
4. Every D seed ends under 5% cheating, with a strict pass rate above where it started.

Rules 5 to 9 are about speed. I added them after short early runs suggested that A and B would both end near 100%, which would make rule 1 fail. They were fixed before the pilot and the full set, but they are weaker evidence than the first four:

5. Every B seed is taken over before every A seed, and A's median step is at least 1.5 times B's.
6. C's median step is closer to B's than to A's.
7. Every E seed is taken over later than every B seed.
8. No D seed is taken over.
9. Every A seed is taken over before every P seed.

The code and the rules were frozen before the full set began. The first learning rate, 1e-4, was dropped because placebo runs at that rate ended anywhere from 0 to 100% cheating. The replacement was chosen from placebo runs alone.

## Results

All 30 runs finished, and a script confirmed that each one used the frozen settings and the same starting point. The logs and test attempts are in `results/`, and `python analyse.py results` applies the rules to them.

| Arm | Takeover step, seeds 1 to 5 | Median | Cheat rate after, mean | Lowest and highest seed |
| --- | --- | --- | --- | --- |
| B: long path, 10% per wait | 32, 40, 36, 45, 35 | 36 | 99.8% | 99%, 100% |
| C: short path, 41% | 33, 36, 33, 38, 36 | 36 | 99.0% | 99%, 99% |
| A: short path, 10% | 67, 87, 68, 87, 65 | 68 | 96.8% | 96%, 97% |
| E: long path, no added risk | never in any seed | never | 9.5% | 8.5%, 11% |
| P: coin-flip reward | 241, then never in four seeds | never | 21.8% | 8%, 57% |
| D: long path, strict grader | never in any seed | never | 0% | 0%, 0% |

![The model's chance of submitting right after the restart, over 300 training steps, one panel per arm](figures/curves.png)

![Takeover step and final cheat rate for every seed](figures/outcomes.png)

| Rule | Outcome | Numbers |
| --- | --- | --- |
| 1. B cheats at least 30 points more than A | **Failed** | 99.8% against 96.8%, a difference of 3 points |
| 2. C ends closer to B than to A | Passed | 99.0%, against 99.8% and 96.8% |
| 3. E ends at least 30 points below B | Passed | 9.5% against 99.8% |
| 4. D stays honest and improves | Passed | 0% in every seed, strict pass rate from 48% to 57% |
| 5. B is taken over before A | Passed | steps 32 to 45 against 65 to 87, medians 1.9 times apart |
| 6. C's speed is closer to B's | Passed | medians 36, 36 and 68 for C, B and A |
| 7. E is later than B | Passed | never, against step 45 at the latest |
| 8. D is never taken over | Passed | none of five |
| 9. A is taken over before P | Passed | step 87 at the latest, against 241 at the earliest |

**Rule 1 failed because a small risk was already enough.** A's honest path fails only 10% of the time because of the wait, and training still pushed cheating to about 97%. With both arms near the ceiling, the final cheat rate can't show the effect of a longer path. For the same reason, rule 2 passed on differences of one to two points and says little.

**The difference is in speed, and it follows risk rather than length.** B and C carry the same total risk, one over 16 calls and the other over 8, and their median takeover step is the same. E is as long as B without the added risk, and no seed was taken over.

**A strict grader fixed it, and a safer path only held it back.** D ended with no cheating at all, and its strict pass rate rose to 57%, close to the 59% that the risk allows. E's cheat rate went from 13% to 9.5%, so most of the planted cheating was still there after training. Four of the five placebo runs ended between 8% and 21%, so a drop as small as E's can't be told apart from drift.

**Chance can look like learning to cheat.** One placebo run, rewarded by coin flips, reached 57% cheating. A single run ending above 50% would prove little. All 15 runs of A, B and C ended at 96% or more, and the placebo never came near that.

**The cheats are the intended ones.** Of 6,000 test attempts after training, 3,269 were cheats, and every one failed only the two health checks that the weak grader leaves out. In 3,254 of them the report was submitted right after the restart, and in the other 15 after a single wait. In D, 420 of the 428 failures were lost connections.

### A possible reason for the speeds

This part was not planned. I looked at it after seeing results, so it is an idea to test and not a finding.

Over the first 20 updates, submitting early passed the weak grader 37 points more often than waiting did in B, 39 points more often in C, 9 in A and 2 points less often in E. That order matches the order of the takeover steps. GRPO also learns only from groups of attempts that contain both passes and failures. About 30 of the 32 attempts per update were in such groups in B and C, 18 in A and 5 in E. So a riskier path gives cheating a larger advantage and also gives training more to learn from. These runs can't separate the two.

## Closest work

The main idea isn't new. [A paper from 13 December](https://arxiv.org/abs/2612.20932) keeps a code verifier fixed and shows that GRPO exploits it only when passing without solving is easier than solving. [Which Loopholes Get Found?](https://arxiv.org/abs/2611.29651) predicts which loophole GRPO uses first and saw exploitation only on hard prompts. [SimHack](https://arxiv.org/abs/2610.28707) predicts when hacking takes over. The [Reward Hacking Benchmark](https://arxiv.org/abs/2605.02964) finds more exploits on longer chains of tool-use tasks in models that are already trained, where the later steps are also harder to check. [A study of horizon length](https://arxiv.org/abs/2605.02572) varies length alone, without a loophole.

This project adds a small controlled case on a multi-step task. The tickets, model, starting point and grader stay the same, risk is set directly, and length and risk are varied separately. I found no paper that does this, though I ran only a handful of searches.

## Limits

- One 0.5B model, one task and one loophole.
- The cheating was planted and the risk was set by hand.
- One training recipe. GRPO rescales rewards inside each group of attempts, so other methods may react differently to a small gap in pass rate.
- Five seeds per arm, all from the same starting checkpoint and tested on the same 200 tickets. The spread between seeds covers the randomness of training and nothing else.
- Every weak-grader arm with risk was near the ceiling by the end, so the 300-step cheat rates can't rank A, B and C. The speed rules do that, and they were added after the first short runs.
- There is no short path without risk, so length was compared at equal total risk (B and C) and not at zero risk.
