"""HighwayEnv construction with fixed or episode-randomized traffic factors."""
import gymnasium as gym
import highway_env  # noqa: F401; registers highway-v0
from highway_env.vehicle.behavior import IDMVehicle


def make_env(config, scenario=None, sampler=None, render_mode=None):
    if (scenario is None) == (sampler is None):
        raise ValueError("Supply exactly one of scenario or sampler")
    settings = config["scenario"]
    initial_config = {
        "observation": {"type": "Kinematics", "vehicles_count": int(settings["observation_vehicles"])},
        "action": {"type": "DiscreteMetaAction"},
        "vehicles_count": int(settings["vehicles_count"]["medium"]),
        "vehicles_density": float(settings["vehicles_density"]["medium"]),
        "lanes_count": int(settings["lanes_count"]),
        "duration": int(settings["duration"]),
        "controlled_vehicles": int(settings["controlled_vehicles"]),
    }
    initial_config["other_vehicles_type"] = "highway_env.vehicle.behavior.IDMVehicle"
    env = gym.make(config["env_id"], config=initial_config, render_mode=render_mode)
    return TrafficScenarioWrapper(env, config["scenario"], scenario=scenario, sampler=sampler)


class TrafficScenarioWrapper(gym.Wrapper):
    def __init__(self, env, settings, scenario=None, sampler=None):
        super().__init__(env)
        self.settings = settings
        self.fixed_scenario = scenario
        self.sampler = sampler
        self.current_scenario = None
        self.episode_return = 0.0
        self.episode_speed_sum = 0.0
        self.episode_steps = 0

    def reset(self, *, seed=None, options=None):
        chosen = self.sampler.sample() if self.sampler else self.fixed_scenario
        self.current_scenario = chosen
        if chosen.density not in self.settings["vehicles_count"]:
            raise ValueError(f"Unknown density: {chosen.density}")
        if chosen.style not in self.settings["styles"]:
            raise ValueError(f"Unknown style: {chosen.style}")
        # Update the underlying HighwayEnv configuration BEFORE rebuilding the road.
        self.unwrapped.configure({
            "vehicles_count": int(self.settings["vehicles_count"][chosen.density]),
            "vehicles_density": float(self.settings["vehicles_density"][chosen.density]),
            "lanes_count": int(self.settings["lanes_count"]),
            "duration": int(self.settings["duration"]),
            "controlled_vehicles": int(self.settings["controlled_vehicles"]),
            "observation": {"type": "Kinematics", "vehicles_count": int(self.settings["observation_vehicles"])},
            "action": {"type": "DiscreteMetaAction"},
        })
        obs, info = self.env.reset(seed=seed, options=options)
        # Apply style to traffic vehicles only, never to the controlled ego vehicle.
        # IDMVehicle parameters are read from instances during acceleration/lane decisions.
        style = self.settings["styles"][chosen.style]
        ego_vehicles = self.unwrapped.controlled_vehicles
        for vehicle in self.unwrapped.road.vehicles:
            if vehicle in ego_vehicles or not isinstance(vehicle, IDMVehicle):
                continue
            vehicle.target_speed = float(style["target_speed"])
            vehicle.TIME_WANTED = float(style["time_wanted"])
            vehicle.DISTANCE_WANTED = float(style["distance_wanted"])
            vehicle.POLITENESS = float(style["politeness"])
        self.episode_return = 0.0
        self.episode_speed_sum = 0.0
        self.episode_steps = 0
        info["scenario_density"] = chosen.density
        info["scenario_style"] = chosen.style
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += float(reward)
        self.episode_steps += 1
        ego = self.unwrapped.vehicle
        self.episode_speed_sum += float(ego.speed)
        info["crashed"] = bool(ego.crashed)
        info["ego_speed"] = float(ego.speed)
        if terminated or truncated:
            info["episode_summary"] = {
                "total_reward": self.episode_return,
                "steps": self.episode_steps,
                "crashed": bool(ego.crashed),
                "completed": not ego.crashed and self.unwrapped.time >= self.settings["duration"] - 1e-6,
                "average_speed": self.episode_speed_sum / max(1, self.episode_steps),
                "density": self.current_scenario.density,
                "style": self.current_scenario.style,
            }
            info.update(info["episode_summary"])
            if self.sampler:
                self.sampler.update(self.current_scenario, self.episode_return, self.episode_steps)
        return obs, reward, terminated, truncated, info
