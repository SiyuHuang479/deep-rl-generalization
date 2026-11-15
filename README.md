# Deep RL Generalization in Autonomous Driving

ECE1508H Reinforcement Learning — Final Project

## Overview

This project investigates how training environment diversity
and scenario selection strategies affect the out-of-distribution
generalization of deep reinforcement learning agents.

We use HighwayEnv as the simulated driving environment and
Proximal Policy Optimization (PPO) as the RL algorithm.

## Research Questions

### Phase 1 — Cross-Factor Generalization

Does randomization in one traffic dimension help the agent
generalize to unseen changes in another dimension?

Traffic dimensions:
- Traffic density
- Driving style

### Phase 2 — Scenario Selection

How do different training scenario selection strategies
affect out-of-distribution generalization?

Methods:
- Uniform Sampling
- Adaptive Sampling
- Curriculum Learning

## Technology

- Python
- HighwayEnv
- Gymnasium
- Stable-Baselines3
- PyTorch

## Setup

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt