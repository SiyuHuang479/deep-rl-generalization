# Experiment plan

## Phase 1: Cross-factor generalization
Train four policies (fixed, density-only, style-only, joint), each with the same PPO hyperparameters, total environment steps, and seeds. Evaluate each policy on the same 3 × 3 grid of traffic density × driving style. Report mean reward, collision rate, and mean ego speed, with seed-level variability. Distinguish held-out factor values from unseen combinations of observed factor values.

## Phase 2: Scenario selection
Compare uniform, adaptive, and curriculum sampling on the same nine-scenario training pool. Adaptive sampling uses a softmax of negative exponentially smoothed episodic returns; curriculum uses increasing allowed scenario sets. Note: curriculum progression is based on approximate episode count, not exact environment timesteps.

## Evaluation
Use deterministic policy inference and common evaluation seeds. The default 100,000 training steps and 10 evaluation episodes per scenario are initial development settings, not final statistically powered choices. Increase both for final results as resources permit.

## Caveats
The IDM style adjustment is applied to IDM traffic vehicles after each reset, while ego control remains unchanged. Verify the traffic composition and effective style differences empirically. HighwayEnv reward and collision termination behavior should be reviewed before treating reward as a safety measure. The default 3 × 3 test grid is not fully OOD for the joint-training policy; reserve additional factor values or combinations for strict OOD claims. Collision rate is measured per completed evaluation episode, including time-limit truncation.
