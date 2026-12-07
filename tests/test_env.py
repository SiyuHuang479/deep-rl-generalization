from pathlib import Path
import yaml
from src.env import make_env
from src.sampling import Scenario


def test_environment_observation_and_episode():
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    env = make_env(config, scenario=Scenario("low", "aggressive"))
    try:
        obs, info = env.reset(seed=123)
        assert obs.shape == env.observation_space.shape
        assert info["scenario_density"] == "low"
        assert info["scenario_style"] == "aggressive"
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert isinstance(float(reward), float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_density_changes_vehicle_count():
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    env = make_env(config, scenario=Scenario("high", "normal"))
    try:
        env.reset(seed=0)
        assert env.unwrapped.config["vehicles_count"] == 45
    finally:
        env.close()

def test_density_changes_local_traffic():
    config = yaml.safe_load(Path("configs/base.yaml").read_text())
    nearby_counts = []

    for density in ["low", "medium", "high", "very_high"]:
        env = make_env(
            config,
            scenario=Scenario(density, "normal")
        )

        try:
            counts = []

            for seed in range(42, 47):
                env.reset(seed=seed)
                ego = env.unwrapped.vehicle

                nearby = [
                    v for v in env.unwrapped.road.vehicles
                    if v is not ego
                    and abs(v.position[0] - ego.position[0]) <= 100
                ]

                counts.append(len(nearby))

            nearby_counts.append(sum(counts) / len(counts))

        finally:
            env.close()

    assert all(
        a < b
        for a, b in zip(nearby_counts, nearby_counts[1:])
    ), nearby_counts
