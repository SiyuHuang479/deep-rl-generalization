import numpy as np
from src.sampling import Scenario, ScenarioSampler, scenarios


def test_cartesian_product():
    assert len(scenarios(["low", "high"], ["normal", "aggressive"])) == 4


def test_uniform_probabilities():
    sampler = ScenarioSampler(scenarios(["low", "high"], ["normal"]))
    assert np.allclose(sampler.probabilities(), [0.5, 0.5])


def test_adaptive_prioritizes_lower_returns():
    choices = [Scenario("low", "normal"), Scenario("high", "normal")]
    sampler = ScenarioSampler(choices, strategy="adaptive")
    sampler.update(choices[0], 10)
    sampler.update(choices[1], 1)
    assert sampler.probabilities()[1] > sampler.probabilities()[0]


def test_curriculum_expands():
    choices = scenarios(["low", "high"], ["normal"])
    stages = {"stages": [
        {"fraction": 0.5, "densities": ["low"], "styles": ["normal"]},
        {"fraction": 1.0, "densities": ["low", "high"], "styles": ["normal"]},
    ]}
    sampler = ScenarioSampler(choices, "curriculum", curriculum=stages, estimated_episodes=10)
    assert np.allclose(sampler.probabilities(), [1, 0])
    for _ in range(5):
        sampler.update(choices[0], 1)
    assert np.allclose(sampler.probabilities(), [0.5, 0.5])
