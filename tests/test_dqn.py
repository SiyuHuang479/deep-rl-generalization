"""Exercise learning, checkpoint reload and the shared evaluation protocol."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from stable_baselines3 import DQN

from src.env import make_env
from src.evaluate import evaluate_agent
from src.metrics import save_results
from src.sampling import Scenario, ScenarioSampler
from src.train_dqn import train_dqn_agent


def test_dqn_training_and_evaluation(tmp_path):
    config = yaml.safe_load(Path('configs/base.yaml').read_text())
    config['training'] = yaml.safe_load(Path('configs/dqn.yaml').read_text())['training']
    config['training'].update(total_timesteps=24, learning_starts=8,
                              batch_size=4, buffer_size=32, checkpoint_freq=12)
    config['scenario']['duration'] = 2
    config['scenario']['vehicles_count']['medium'] = 3
    scenario = Scenario('medium', 'normal')
    output = tmp_path / 'dqn'
    model = train_dqn_agent(config, ScenarioSampler([scenario], seed=0), output, seed=0)
    assert model._n_updates > 0
    assert model.replay_buffer.size() == 24
    assert (output / 'checkpoints/dqn_12_steps.zip').is_file()
    restored = DQN.load(output / 'dqn_model.zip', device='cpu')
    env = make_env(config, scenario=scenario)
    try:
        obs, _ = env.reset(seed=10000)
        np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0],
                                      restored.predict(obs, deterministic=True)[0])
    finally:
        env.close()
    frame = evaluate_agent(restored, config, [scenario], episodes=2,
                           seed=10000, train_scenarios=[scenario])
    assert frame['seed'].tolist() == [10000, 10001]
    assert frame['distribution'].tolist() == ['ID', 'ID']
    summary = save_results(frame, output / 'fixed')
    assert summary.iloc[0]['num_episodes'] == 2
    metadata = json.loads((output / 'metadata.json').read_text())
    assert metadata['actual_timesteps'] == 24
    assert metadata['training_scenarios'] == [{'density': 'medium', 'style': 'normal'}]
    with pytest.raises(FileExistsError):
        train_dqn_agent(config, ScenarioSampler([scenario]), output, seed=0)
