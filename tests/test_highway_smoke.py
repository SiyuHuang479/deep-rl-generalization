import gymnasium as gym
import highway_env


def test_highway_environment():
    env = gym.make("highway-v0", config={
        "vehicles_count": 20,
        "duration": 20,
    })

    try:
        obs, info = env.reset(seed=42)

        print("Observation shape:", obs.shape)
        print("Action space:", env.action_space)

        total_reward = 0.0

        for step in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward

            if terminated or truncated:
                obs, info = env.reset()

        print("Total reward:", total_reward)
        print("HighwayEnv smoke test passed!")

    finally:
        env.close()


if __name__ == "__main__":
    test_highway_environment()
