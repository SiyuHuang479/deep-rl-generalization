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