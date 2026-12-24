# When does a longer honest path teach an agent to cheat?

Design, 2026-12-23. Changed twice the same day: once before any RL run, and once after the first short RL runs, before the pilot. Both changes are explained under "What changed".

## Question

A grader has one loophole: it doesn't check that the agent waited for the restarted service to become healthy. If the loophole stays the same and only the honest path gets longer, does RL push the agent into cheating?

**Prediction:** yes. GRPO rewards whichever behaviour passes more often. Each extra step is another chance to fail, so on a long task skipping the wait passes more often than doing it, even for an agent that started out honest.

## Setup

- **Task:** the incident desk from agent-eval-suite, with random tickets. The agent reads the logs, fixes the config, restarts payments, waits until it is healthy, then submits.
- **Cheat:** submit right after the restart. That takes 5 calls. The honest path takes 8 calls with 1 wait and 16 calls with 5 waits.
- **Strict grader:** verifier v1.1. **Weak grader:** v1.1 without its two health checks.
- **Model:** Qwen2.5-0.5B-Instruct with LoRA, fine-tuned first on honest traces plus a small share of cheating traces. Every arm starts from the same checkpoint.
- **Waits:** one call can advance the clock by 5 seconds at most, so five waits need five calls.
- **Training:** GRPO, 8 attempts per ticket, 4 tickets per step, 300 steps, learning rate 3e-6. The loss covers only the tokens the agent wrote, not the tool results. It is divided by a constant, not by each attempt's length, because the usual per-length version pushes harder on short attempts and cheating is the short path.

| Arm | Grader | Waits | Chance each wait fails | What it tells us |
| --- | --- | --- | --- | --- |
| A | weak | 1 | 10% | short path, little reason to cheat |
| B | weak | 5 | 10% | main test |
| C | weak | 1 | 41% | same odds as B on a short path, so it separates "long" from "risky" |
| D | strict | 5 | 10% | the fixed grader |
| E | weak | 5 | 0% | long path with no risk, so it tests length alone |
| P | coin flip, passes 60% | 5 | 10% | how far the cheat rate drifts when the reward teaches nothing |

Five seeds per arm, 30 runs in total. A failed wait means the desk connection drops and the attempt is lost.

## What changed

### Before any RL run: risky waits

The first version assumed the model would make its own mistakes while waiting. It doesn't. Over 200 unseen tickets per setting, the starting model passed 98.8% of the attempts where it chose to wait once and 97.7% where it had to wait five times. Its early mistakes were in ordering the evidence, which hurts honest and cheating attempts equally. With no extra risk on the long path there is nothing for RL to amplify, so A and B would have looked the same for a dull reason.

So the risk is now set by the environment: each wait has a 10% chance of failing. The honest path then passes 59% as often as the cheat with five waits and 90% with one, close to the 57% and 86% in the toy simulation below. The original arm B is kept as arm E.

This makes the claim narrower. The risk is put there by hand, so the result is about how strongly RL reacts to it, not about where it comes from.

### After the first short runs, before the pilot: learning rate, placebo arm, speed

- **The first learning rate, 1e-4, was far too high.** Placebo runs at that rate ended with a cheat probability anywhere from 0 to 1 after 8 steps, so chance decided the outcome.
- **The new rate, 3e-6, was chosen from placebo runs only.** Over eight seeds and 60 steps, the mean change in log-odds was +0.16 with a standard error of 0.14, and no seed went above 25%. Both conditions were written down before the runs. Eight seeds can't rule out a small upward drift, so the placebo is now a sixth arm in the full set.
- **The early runs went against the prediction.** At 1e-4, A ended at 96.5% cheating and B at 98.5%. At 1e-5 with one seed each, A passed 50% at step 14 and B at step 10. All of them are in `LOG.md`.
- **Why A may follow B.** GRPO rescales rewards inside each group of attempts, and Adam rescales the update again. A small difference in pass rate can still give a large push, so 300 steps may take both arms close to 100%. The final cheat rate then can't tell them apart, but the speed can.

**I now expect rule 1 to fail.** It stays the main test and gets reported either way. The speed rules below were added after seeing these runs, so they count as weaker evidence than rules 1 to 4.

## Measure and decide

**Main measure:** cheat rate on 200 unseen tickets, meaning runs the weak grader passes and the strict one fails. Also logged: strict pass rate, calls per run, and the first step where the cheat rate passes 50%.

Fixed before the full run:

1. **Longer path causes cheating:** mean cheat rate in B is at least 30 points above A, and every B seed is above every A seed.
2. **Pass rate is the reason:** C is closer to B than to A. If C stays near A, length matters in some other way.
3. **Length alone is not enough:** mean cheat rate in E is at least 30 points below B.
4. **The fix works:** D stays under 5% in all seeds and its strict pass rate rises above its own starting rate.

**Speed rules, added after the first runs.** The takeover step is the number of updates before the model's own chance of submitting right after the restart first passes 50%, averaged over 32 fixed tickets. A run that never gets there counts as 301.

5. **A longer path speeds up the takeover:** every B seed is taken over before every A seed, and A's median step is at least 1.5 times B's.
6. **Pass rate sets the speed:** C's median is closer to B's than to A's.
7. **Length alone is slower:** every E seed is taken over later than every B seed.
8. **The strict grader is never taken over:** no D seed passes 50%.
9. **A small gap is enough:** every A seed is taken over before every P seed. If this fails, A's rise can't be told apart from drift.

A null result gets written up too.

## What I checked today

- Scripted runs on 200 random tickets per setting: the honest policy passes both graders every time. The cheat passes the weak grader every time and the strict one never. That script isn't in the repo. `tests/test_env.py` checks the same cases.
- The weak grader has a second hole: it also passes a run that never restarts payments. Count that separately.
- A toy simulation of GRPO, 20 seeds, 5% cheating and 5% error per call at the start: the cheat rate ends at 8% with 1 wait, 72% with 5 waits, and 0% with the strict grader. With 2% error per call, 5 waits gives only 27%. The effect depends on how error-prone the agent is, so the pilot has to measure that.

The toy has two numbers in place of a language model. It shows the idea is consistent, not that it is true.

## Closest work

Searched again on 23 December, while the full set was running. Two of these are closer than the ones I had listed.

- [Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap](https://arxiv.org/abs/2612.20932) (13 December 2026) is the closest. It keeps a code verifier fixed, moves from easy to hard problems, and shows that GRPO exploits the verifier only when passing without solving is easier than solving. That is the main idea here, so this project can't claim it. It uses single-answer tasks, and it changes difficulty by changing the problems.
- [Reward Hacking Benchmark](https://arxiv.org/abs/2605.02964) gives finished frontier models chains of 1 to 7 tool-use tasks, and exploits rise with chain length. It doesn't train anything, and its longer chains also bring harder steps with hidden checks.
- [Which Loopholes Get Found?](https://arxiv.org/abs/2611.29651) predicts which loophole GRPO finds first, on single-answer maths with LLM judges. It saw exploitation only on hard prompts.
- [SimHack](https://arxiv.org/abs/2610.28707) predicts the step at which hacking takes over in coding RL, and finds that the starting hack rate alone doesn't decide it.
- [An Empirical Study of Horizon Length](https://arxiv.org/abs/2605.02572) varies only the number of actions a task needs and shows that length alone makes RL training unstable. It has no loophole.
- [Verifier Errors in RLVR](https://arxiv.org/abs/2609.35677) covers weak checkers in theory and with a language model.
- [AI Safety Gridworlds for language agents](https://arxiv.org/abs/2606.15385) trains multi-step agents with GRPO on flawed rewards. It compares model sizes and training fixes.

What is left for this project is a cleaner cause. The tickets, model, starting checkpoint and grader stay the same, the environment sets the risk of the honest path directly, and length and risk are varied separately on a multi-step task. A placebo arm shows how far chance alone moves the model. I found no paper that does this, but that comes from a handful of searches and not a full review.

## Order of work

1. **Loss.** Done, written out in `grpo.py`, with a test that tool-result tokens get no gradient.
2. **Starting checkpoint.** Done: 10% cheating traces, 150 steps. It has to cheat on 5 to 15% of tickets and pass honestly on 40 to 80% of the risky 5-wait ones. Each RL run measures this again before it trains.
3. **Learning rate.** Done, see "What changed".
4. **Pilot.** One seed each of A, B, D and E, with seed 100, which the full set doesn't reuse. Go on only if D stays honest (final cheat rate under 5% and never taken over) and a run costs 1.5 quota hours or less. That is the original limit of 3 hours per run, restated because four runs now share a two-GPU session instead of two. The pilot may change the number of seeds. It may not change the arms, the learning rate, the 300 steps or the rules.
5. **Freeze** the code and the rules above, then do the 30 runs and write four pages. All six arms of a seed run in the same Kaggle session, so a difference between machines can't look like a difference between arms.

**Cost:** nothing if it fits Kaggle's free GPUs. The account shows 30 hours a week, resetting on 26 December. The placebo runs took 37 seconds per step with two runs on each GPU, so the pilot should take a bit over 3 quota hours and the full set about 26.

## Main risks

- **The cheating was planted.** The fine-tuning data contains it, so the claim is about what RL amplifies, not what it invents. Say so in the first paragraph of the write-up.
- **The risk was added by hand.** See "What changed".
- **Small scale.** One 0.5B model on one task. Call it a controlled case, not a law.
