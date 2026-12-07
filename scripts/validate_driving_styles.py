
"""
Validate the driving style implementation in HighwayEnv.

Test 1:
    Check whether the road speed limit affects the IDM
    acceleration calculation.

Test 2:
    Check whether different driving styles produce different
    car-following behavior under identical conditions.

Run:
    python -m scripts.validate_driving_styles
"""

from pathlib import Path
from importlib.metadata import version
import inspect

import yaml
import pandas as pd

from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle

from src.env import make_env
from src.sampling import Scenario


# ---------------------------------------------------------
# 1. Experiment Configuration
# ---------------------------------------------------------

CONFIG = yaml.safe_load(
    Path("configs/base.yaml").read_text()
)

STYLES = [
    "conservative",
    "normal",
    "aggressive",
    "very_aggressive",
]

# Keep density and initialization seed constant so that
# driving style is the only variable being tested.
DENSITY = "medium"
SEED = 42


# ---------------------------------------------------------
# 2. Validate One Driving Style
# ---------------------------------------------------------

def validate_style(style):
    """Measure IDM behavior under controlled conditions."""

    env = make_env(
        CONFIG,
        scenario=Scenario(DENSITY, style),
    )

    try:
        env.reset(seed=SEED)

        # Select a background IDM vehicle, not the PPO ego vehicle.
        vehicle = next(
            v for v in env.unwrapped.road.vehicles
            if isinstance(v, IDMVehicle)
            and v not in env.unwrapped.controlled_vehicles
        )

        lane = vehicle.lane

        # Record the configured parameters and actual road limit.
        result = {
            "style": style,
            "target_speed": float(vehicle.target_speed),
            "road_speed_limit": float(lane.speed_limit),
            "time_wanted": float(vehicle.TIME_WANTED),
            "distance_wanted": float(vehicle.DISTANCE_WANTED),
        }

        # -------------------------------------------------
        # Test 1: Free-road acceleration
        # -------------------------------------------------
        # Remove the influence of surrounding traffic by
        # explicitly setting front_vehicle=None.
        #
        # Compare acceleration at identical current speeds.

        vehicle.speed = 25.0

        result["free_acc_at_25"] = float(
            vehicle.acceleration(
                ego_vehicle=vehicle,
                front_vehicle=None,
            )
        )

        vehicle.speed = 30.0

        result["free_acc_at_30"] = float(
            vehicle.acceleration(
                ego_vehicle=vehicle,
                front_vehicle=None,
            )
        )

        # -------------------------------------------------
        # Test 2: Controlled car-following behavior
        # -------------------------------------------------
        # Both vehicles travel at 25 m/s, with the leading
        # vehicle positioned 35 meters ahead.
        #
        # This isolates the effects of desired time gap
        # and following distance.

        vehicle.speed = 25.0

        longitudinal, _ = lane.local_coordinates(
            vehicle.position
        )

        front_vehicle = Vehicle(
            road=vehicle.road,
            position=lane.position(longitudinal + 35.0, 0),
            heading=lane.heading_at(longitudinal + 35.0),
            speed=25.0,
        )

        result["desired_gap"] = float(
            vehicle.desired_gap(
                vehicle,
                front_vehicle,
            )
        )

        result["following_acc"] = float(
            vehicle.acceleration(
                ego_vehicle=vehicle,
                front_vehicle=front_vehicle,
            )
        )

        return result

    finally:
        env.close()


# ---------------------------------------------------------
# 3. Run Validation and Save Results
# ---------------------------------------------------------

def main():
    print("=" * 70)
    print("Driving Style Validation")
    print("=" * 70)

    print("HighwayEnv version:", version("highway-env"))
    print("Traffic density:", DENSITY)
    print("Random seed:", SEED)

    # Inspect the installed library rather than assuming
    # that it matches the latest online documentation.
    print("\nInstalled IDM acceleration implementation:\n")
    print(inspect.getsource(IDMVehicle.acceleration))

    results = [
        validate_style(style)
        for style in STYLES
    ]

    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("Validation Results")
    print("=" * 70)

    print(df.round(4).to_string(index=False))

    output_dir = Path("results/validation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "driving_styles.csv"
    df.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
