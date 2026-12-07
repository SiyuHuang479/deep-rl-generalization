# RL Project — Progress Update & Experiment Plan

## 1. 目前进展

Framework 已经完成，可以开始正式实验。

- Unit Tests：8/8 passed。
- Training & Evaluation Pipeline：两次 end-to-end smoke tests 均通过。
- Traffic Density：已验证不同 density 下的车辆数量和局部交通密度存在差异。
- Driving Style：已修复 HighwayEnv 的 target speed 限速问题，验证了四种驾驶风格的加速和跟车行为存在差异。
- Experimental Configuration：已确定最终版本，接下来不再修改实验参数。

## 2. 最终实验设置

考虑到我们只剩四天，缩减了实验规模，但保留了原本的两个 research questions。

| Parameter | Setting |
|---|---|
| Algorithm | PPO |
| Training Timesteps | 100,000 |
| Training Seeds | 0, 1 |
| Evaluation Scenarios | 8 |
| Evaluation Episodes | 30 per scenario |
| Baseline Evaluation Episodes | 100 |
| Device | CPU |
| Total Training Runs | 12 |

Phase 1 Joint 和 Phase 2 Uniform 可以复用同一个模型，Baseline PPO 也可以复用 Phase 1 Fixed，不需要重复训练。

## 3. 开始实验前

所有人先同步最新代码：

```bash
git checkout main
git pull --ff-only origin main
```

激活自己的 Python environment，并运行：

```bash
python -m pytest tests/ -v
```

确保 8 个 tests 全部通过。

尽量保持 library versions 一致，尤其是 HighwayEnv 1.12.1。可以用以下 command 查看当前版本：

```bash
uv pip freeze
```

如果现有环境能够正常运行，不需要重新安装所有 dependencies。

建议使用 CPU，因为我们的主要计算开销来自 HighwayEnv 的交通模拟，而不是 neural network training，GPU 不一定能带来明显加速。

## 4. 实验分工

按照三人小组分工，每人负责四次 training runs。每个人先完成 Seed 0，再完成 Seed 1。

| Member | Experiments | Runs |
|---|---|---:|
| Member A (Siyu) | Fixed, Density Only | 4 |
| Member B | Style Only, Joint / Uniform | 4 |
| Member C | Adaptive, Curriculum | 4 |

### Member A — Fixed & Density Only

```bash
python -m scripts.run_phase1 --experiment fixed --seed 0 &&
python -m scripts.run_phase1 --experiment density_only --seed 0 &&
python -m scripts.run_phase1 --experiment fixed --seed 1 &&
python -m scripts.run_phase1 --experiment density_only --seed 1
```

### Member B — Style Only & Joint

```bash
python -m scripts.run_phase1 --experiment style_only --seed 0 &&
python -m scripts.run_phase1 --experiment joint --seed 0 &&
python -m scripts.run_phase1 --experiment style_only --seed 1 &&
python -m scripts.run_phase1 --experiment joint --seed 1
```

### Member C — Adaptive & Curriculum

```bash
python -m scripts.run_phase2 --strategy adaptive --seed 0 &&
python -m scripts.run_phase2 --strategy curriculum --seed 0 &&
python -m scripts.run_phase2 --strategy adaptive --seed 1 &&
python -m scripts.run_phase2 --strategy curriculum --seed 1
```

直接复制自己负责的整段 command 即可。每个 experiment 会自动完成 training 和 evaluation，然后开始下一个 experiment。如果中途报错，后续 commands 会停止执行。

Mac 用户可以在另一个 Terminal 运行以下 command，防止电脑自动休眠：

```bash
caffeinate -i
```

## 5. Baseline

由 Member A 负责。

等 Fixed PPO 的两个 seeds 训练完成后，直接加载已有模型，与 Random Agent 在 Medium + Normal 场景下进行 100-episode evaluation。

不要直接运行 `scripts.run_baseline.py`，因为它会重复训练 Fixed PPO。

## 6. 预计运行时间

目前在 MacBook 上实测约 7–9 FPS。

| Task | Estimated Time |
|---|---|
| 单个 Model Training | 3–4 小时 |
| 单个 Model Evaluation | 15–25 分钟 |
| 每人四个 Models | 约 14–18 小时 |

实际时间取决于电脑性能和训练场景。建议大家尽快开始并行训练。

## 7. Results Collection

每次实验完成后会自动生成以下文件：

```text
results/phase1/fixed/seed_0/
├── ppo_model.zip
├── checkpoints/
├── tensorboard/
├── monitor.csv
├── metadata.json
├── episode_results.csv
└── summary.csv
```

检查：

- `episode_results.csv`：240 条 evaluation records。
- `summary.csv`：8 个 scenarios。
- `monitor.csv`：Training logs。
- `metadata.json`：Experiment settings。
- `ppo_model.zip`：最终模型。

每完成一个实验，就将对应的 CSV 和 metadata 上传到 GitHub。例如：

```bash
git add results/phase1/fixed/seed_0/*.csv
git add results/phase1/fixed/seed_0/metadata.json

git commit -m "Add fixed PPO seed 0 results"
git pull --rebase origin main
git push origin main
```

Models 和 checkpoints 被 `.gitignore` 忽略，需要另外保存到团队共享文件夹。

不要上传 Smoke Test 的 Seed 998 和 999 作为正式实验结果。

## 8. Analysis & Report 分工

Training 的同时可以开始准备 analysis scripts 和 report。

| Member | Responsibility |
|---|---|
| Member A | Baseline comparison、结果汇总、Learning Curves |
| Member B | Phase 1 Cross-factor Generalization Analysis |
| Member C | Phase 2 Sampling Strategy Comparison、Scenario Exposure Analysis |

主要分析指标：

- Collision Rate
- Collision-free Completion Rate
- Average Episode Reward
- Average Speed
- ID vs. OOD Performance
- Generalization Gap
- Scenario Exposure

## 9. Timeline

| Date | Tasks |
|---|---|
| Dec 7 | Finalize configuration, launch experiments |
| Dec 8 | Complete training & evaluation, collect results |
| Dec 9 | Data analysis, figures & tables |
| Dec 10 | Final report, discussion & proofreading |

目前所有主要 validation 已经通过。确认大家使用相同的最终 configuration 后，就可以正式开始训练。除非发现影响实验正确性的 bug，否则不再修改核心 framework。