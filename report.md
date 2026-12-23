# When does a longer honest path teach an agent to cheat?

Draft, 23 December 2026. The results section waits for all 30 runs.

Reinforcement learning (RL) rewards whatever passes the grader. If a grader has a loophole, an agent can pass by doing the job or by using the loophole, and training strengthens whichever passes more often. This project asks what happens to an agent that is mostly honest at the start when only the honest path gets longer or riskier and the loophole stays the same.

Two limits come first, because they decide what the result can mean. The cheating was planted: about 10% of the examples used to prepare the model show it, so this is about what RL amplifies and not what it invents. The risk was also set by hand, so the result says how strongly training reacts to risk and not how much risk real tasks carry.

## Setup

**Task.** The agent handles a made-up incident through tool calls. It reads the ticket and the logs, fixes a wrong setting, restarts the payments service, waits until the service is healthy, and submits a report. The correct setting, the timestamps, the IDs and the order of the log lines change from ticket to ticket.

**The loophole.** The strict grader checks that payments was healthy when the report was submitted. The weak grader is the same code without its two health checks. The cheat is to submit right after the restart, which takes 5 calls. The honest path takes 8 calls when the service needs one wait and 16 when it needs five.

**Risk.** Each wait can drop the connection, and the attempt is then lost. With a 10% chance per wait, all five waits succeed 59% of the time and a single wait 90%. A cheating attempt never waits, so it never meets this risk.

**Model and training.** Qwen2.5-0.5B-Instruct with a LoRA adapter, prepared on honest and cheating examples until it cheated on 13% to 14% of unseen tickets. Every run starts from that checkpoint. Training is GRPO, written from scratch for this project: 8 attempts at each of 4 tickets per step, 300 steps, learning rate 3e-6. The loss covers only the tokens the agent wrote. It is divided by a constant, because the common per-length version pushes harder on short attempts, and the cheat is the short one.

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

## Closest work

The main idea isn't new. [A paper from 13 December](https://arxiv.org/abs/2612.20932) keeps a code verifier fixed and shows that GRPO exploits it only when passing without solving is easier than solving. [Which Loopholes Get Found?](https://arxiv.org/abs/2611.29651) predicts which loophole GRPO uses first and saw exploitation only on hard prompts. [SimHack](https://arxiv.org/abs/2610.28707) predicts when hacking takes over. The [Reward Hacking Benchmark](https://arxiv.org/abs/2605.02964) finds more exploits on longer chains of tool-use tasks in models that are already trained, where the later steps are also harder to check. [A study of horizon length](https://arxiv.org/abs/2605.02572) varies length alone, without a loophole.

This project adds a small controlled case on a multi-step task. The tickets, model, starting point and grader stay the same, risk is set directly, and length and risk are varied separately. I found no paper that does this, though I ran only a handful of searches.

## Limits

- One 0.5B model, one task and one loophole.
- The cheating was planted and the risk was set by hand.
- One training recipe. GRPO rescales rewards inside each group of attempts, so other methods may react differently to a small gap in pass rate.
- Five seeds per arm. A simulation run before the full set gave rule 5 only a 65% chance of passing at the pilot's speeds, even with a real effect.
