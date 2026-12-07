"""Shared PPO training, checkpoints and scenario-level training logs."""
from pathlib import Path
import json
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from src.env import make_env


def train_agent(config, sampler, output_dir, seed):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    hp = config['training']
    env = Monitor(make_env(config, sampler=sampler),
                  filename=str(output_dir / 'monitor.csv'),
                  info_keywords=('density', 'style', 'crashed', 'completed', 'average_speed'))
    try:
        model = PPO('MlpPolicy', env, seed=seed, verbose=1,
                    device=hp['device'], tensorboard_log=str(output_dir / 'tensorboard'),
                    **{k: hp[k] for k in ('n_steps', 'batch_size', 'learning_rate',
                       'gamma', 'n_epochs', 'gae_lambda', 'clip_range', 'ent_coef')})
        callback = CheckpointCallback(save_freq=hp['checkpoint_freq'],
                                      save_path=str(output_dir / 'checkpoints'))
        (output_dir / 'metadata.json').write_text(json.dumps({
            'seed': seed, 'config': config, 'training_scenarios': [vars(s) for s in sampler.choices],
            'strategy': sampler.strategy, 'adaptive': sampler.adaptive,
            'curriculum': sampler.curriculum}, indent=2))
        model.learn(total_timesteps=hp['total_timesteps'], callback=callback)
        model.save(str(output_dir / 'ppo_model'))
        return model
    finally:
        env.close()
