
"""
HighwayEnv environment factory.

Stage 0.2:
Create a fixed traffic environment for baseline PPO training.

Later stages will extend this factory to support randomized
traffic density and driving styles.
"""

import gymnasium as gym
from copy import deepcopy
import highway_env  # noqa: F401 - registers HighwayEnv environments


# Fixed baseline environment configuration.
BASELINE_CONFIG = {
    "observation": {
        "type": "Kinematics",
    },
    "action": {
        "type": "DiscreteMetaAction",
    },
    "lanes_count": 4,
    "vehicles_count": 20,
    "duration": 30,
    "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
}


def make_env(
    config: dict | None = None,
    render_mode: str | None = None,
    env_id: str = "highway-v0",
) -> gym.Env:
    """
    Create a HighwayEnv environment.

    Args:
        config: Optional configuration overrides.
        render_mode: None for training, "rgb_array" for rendering.

    Returns:
        A Gymnasium-compatible HighwayEnv environment.
    """

    env_config = deepcopy(BASELINE_CONFIG)

    if config is not None:
        env_config.update(config)

    env = gym.make(
        env_id,
        config=env_config,
        render_mode=render_mode,
    )

    return env


def main():
    """
    Smoke test for the baseline environment factory.
    """

    print("Creating baseline HighwayEnv...")

    env = make_env()

    try:
        obs, info = env.reset(seed=42)

        print("\nEnvironment initialized successfully.")
        print("Environment:", env.spec.id)
        print("Observation shape:", obs.shape)
        print("Action space:", env.action_space)
        print("Vehicles count:", env.unwrapped.config["vehicles_count"])
        print("Episode duration:", env.unwrapped.config["duration"])

        total_reward = 0.0
        steps = 0

        while True:
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        print("\nRandom episode completed.")
        print("Steps:", steps)
        print("Episode reward:", round(total_reward, 3))
        print("Terminated:", terminated)
        print("Truncated:", truncated)
        print("Crashed:", env.unwrapped.vehicle.crashed)

        print("\nFactory smoke test passed!")

    finally:
        env.close()


if __name__ == "__main__":
    main()
