"""Episode-level scenario selection; adaptive updates use completed episode returns."""
from dataclasses import dataclass
import itertools
import numpy as np

@dataclass(frozen=True)
class Scenario:
    density: str
    style: str


def scenarios(densities, styles):
    return [Scenario(d, s) for d, s in itertools.product(densities, styles)]


class ScenarioSampler:
    def __init__(self, choices, strategy="uniform", seed=0, adaptive=None, curriculum=None,
                 total_timesteps=100000):
        if not choices:
            raise ValueError("At least one training scenario is required")
        if strategy not in {"uniform", "adaptive", "curriculum"}:
            raise ValueError(f"Unknown strategy: {strategy}")
        self.choices = list(choices)
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)
        self.adaptive = adaptive or {}
        self.curriculum = curriculum or {}
        self.total_timesteps = max(1, int(total_timesteps))
        self.timesteps = 0
        self.episodes = 0
        self.returns = {s: None for s in choices}

    def probabilities(self):
        n = len(self.choices)
        if self.strategy == "uniform":
            return np.ones(n) / n
        if self.strategy == "curriculum":
            fraction = self.timesteps / self.total_timesteps
            stages = self.curriculum.get("stages", [])
            stage = next((s for s in stages if fraction < s["fraction"]), stages[-1] if stages else None)
            if stage is None:
                return np.ones(n) / n
            allowed = [s.density in stage["densities"] and s.style in stage["styles"] for s in self.choices]
            p = np.asarray(allowed, dtype=float)
            if not p.any():
                raise ValueError("Curriculum stage has no matching scenarios")
            return p / p.sum()
        # Softmax of negative normalized returns: prioritize lower-return scenarios.
        observed = [v for v in self.returns.values() if v is not None]
        default = float(np.mean(observed)) if observed else 0.0
        values = np.array([self.returns[s] if self.returns[s] is not None else default
                           for s in self.choices], dtype=float)
        std = max(float(np.std(values)), 1.0)
        temp = max(float(self.adaptive.get("temperature", 1.0)), 1e-6)
        logits = -(values - values.mean()) / (std * temp)
        weights = np.exp(logits - logits.max())
        p = weights / weights.sum()
        floor = float(self.adaptive.get("minimum_probability", 0.03))
        if not 0 <= floor < 1 / n:
            raise ValueError("minimum_probability must be below 1/number_of_scenarios")
        return (1 - n * floor) * p + floor

    def sample(self):
        return self.choices[int(self.rng.choice(len(self.choices), p=self.probabilities()))]

    def update(self, scenario, episode_return, steps=1):
        if scenario not in self.returns:
            raise ValueError("Unknown scenario")
        alpha = float(self.adaptive.get("ema_alpha", 0.2))
        previous = self.returns[scenario]
        self.returns[scenario] = float(episode_return) if previous is None else (
            (1 - alpha) * previous + alpha * float(episode_return))
        self.episodes += 1
        self.timesteps += steps
