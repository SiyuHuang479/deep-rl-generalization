"""Density scenarios for the fixed, straight HighwayEnv baseline."""

from .factory import make_env

# Relative spawn-density settings. Medium matches highway-v0's default.
DENSITY_LEVELS = {"low": 0.7, "medium": 1.0, "high": 1.4}


def make_density_env(level: str):
    """Build a baseline environment with a different background spawn spacing."""
    return make_env({"vehicles_density": DENSITY_LEVELS[level]})


def measure_initial_traffic(env):
    """Measure the reset layout using simulator coordinates in metres."""
    ego = env.unwrapped.vehicle
    traffic = [v for v in env.unwrapped.road.vehicles if v is not ego]
    front_gaps = []
    nearby_count = 0
    for vehicle in traffic:
        # On highway-v0 the straight, parallel lanes run along the x axis.
        dx = float(vehicle.position[0] - ego.position[0])
        if abs(dx) <= 50:
            nearby_count += 1
        if dx > 0 and vehicle.lane_index == ego.lane_index:
            front_gaps.append(dx - (ego.LENGTH + vehicle.LENGTH) / 2)

    return {
        "background_count": len(traffic),
        "front_gap_m": min(front_gaps, default=None),
        "nearby_within_50m": nearby_count,
    }
