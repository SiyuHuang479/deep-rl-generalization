# Project Status

**Last updated:** December 7, 2026

**Current stage:** Framework completed; ready for formal experiments.

## Completed

- [x] Initial random baseline and PPO pilot
- [x] Repository integration and refactoring
- [x] Configurable traffic density and driving styles
- [x] Uniform, adaptive and curriculum sampling
- [x] Shared training and evaluation pipelines
- [x] Baseline, Phase 1 and Phase 2 experiment runners
- [x] Unit tests: 8/8 passed
- [x] End-to-end smoke tests
- [x] Evaluation metrics consistency: 7/7 passed

Traffic density was corrected to control both vehicle count and initial spacing. Across 20 initialization seeds, the mean numbers of nearby vehicles were 2.0, 4.0, 6.7 and 9.0 for the four density levels.

Driving style parameters were verified on background vehicles. All experiment pipelines are operational.

## Proposed Experiment Settings

| Parameter | Value |
| --- | --- |
| Algorithm | PPO |
| Training timesteps | 100,000 |
| Training seeds | 0, 1, 2 |
| Evaluation episodes | 100 per scenario |
| Evaluation scenarios | 16 (Phase 1/2) |
| Evaluation seeds | 10000–10099 |

Pending team confirmation. With equivalent models reused, this requires 18 PPO training runs.

## What proposed question does each comparison answer?

| Question | Policies to compare | Evaluation to read |
| --- | --- | --- |
| Phase 1a · Does density practice transfer to unfamiliar driving styles? | Fixed vs. density-only | At medium density, compare both policies under normal style first, then under conservative and aggressive styles. Report the completion difference between policies and each policy’s change from normal style. |
| Phase 1b · Does style practice transfer to unfamiliar densities? | Fixed vs. style-only | Hold style at normal. Compare performance at low and high density against the medium-density reference. Both policies practiced only medium density. |
| Phase 1c · What does varying both factors add? | Joint vs. fixed and the single-factor policies | Compare matched scenarios across the grid. Very high density and very aggressive style are held out even for joint training. |
| Phase 2 · Does the way training scenarios are selected affect generalization? | Uniform vs. adaptive vs. curriculum | Give all methods the same nine-scenario training pool and step budget. Compare each held-out scenario using common road seeds. Reuse the same-seed joint model for uniform when the training protocol matches. |

**Proposed run allocation.** One teammate can own each training seed (0, 1 or 2). Start with fixed and density-only for each seed (six models). Adding style-only and joint completes Phase 1 (six more). Adding adaptive and curriculum completes Phase 2 training (six more with joint/uniform reuse). Each model is evaluated on all 16 scenarios. Compare paired methods within each training seed before averaging across seeds, and read average speed and return alongside collision-free completion.

**Convergence and efficiency.** Agree on a validation target and road seeds separate from final evaluation. Score the saved checkpoints at common intervals to plot learning curves and identify the earliest observed checkpoint reaching the target. Report runs that never reach it. A short, matched smoke run can demonstrate this evaluation pipeline’s inputs and outputs; it does not establish formal performance or convergence.

## Remaining Tasks

- [ ] Commit and push the finalized framework
- [ ] Confirm formal experiment settings
- [ ] Run all formal experiments
- [ ] Analyze results and generate figures
- [ ] Complete the final report

## Notes

- Historical pilot results used a different environment configuration and are not directly comparable.
- Smoke tests verify functionality, not scientific performance.
- Framework development is complete. Further changes should be limited to bugs affecting experiment correctness or execution.