"""Generate deterministic synthetic telemetry for local development only.

This is not real vehicle data and must not be used for safety, operational, or
scientific risk claims. It exists solely to let the Flask demo train and run
when the original Opel/Peugeot CSV files are unavailable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILES = ("opel_corsa_01.csv", "opel_corsa_02.csv", "peugeot_207_01.csv", "peugeot_207_02.csv")


def _choose(rng: np.random.Generator, values: tuple[str, ...], size: int) -> np.ndarray:
    return rng.choice(values, size=size)


def build_demo_frame(rows: int, seed: int) -> pd.DataFrame:
    """Create plausible-looking, deliberately synthetic telemetry labels/features."""
    rng = np.random.default_rng(seed)
    traffic = _choose(rng, ("LowCongestionCondition", "NormalCongestionCondition", "HighCongestionCondition"), rows)
    style = _choose(rng, ("EvenPaceStyle", "AggressiveStyle"), rows)
    road = _choose(rng, ("SmoothCondition", "UnevenCondition", "FullOfHolesCondition"), rows)

    traffic_speed = {"LowCongestionCondition": 88, "NormalCongestionCondition": 55, "HighCongestionCondition": 24}
    road_vertical = {"SmoothCondition": 0.18, "UnevenCondition": 0.75, "FullOfHolesCondition": 1.55}
    road_factor = {"SmoothCondition": 0.0, "UnevenCondition": 1.0, "FullOfHolesCondition": 2.0}
    style_variance = {"EvenPaceStyle": 7, "AggressiveStyle": 24}
    style_acceleration = {"EvenPaceStyle": 0.35, "AggressiveStyle": 1.25}

    speed = np.array([traffic_speed[label] for label in traffic], dtype=float) + rng.normal(0, 7, rows)
    variance = np.array([style_variance[label] for label in style], dtype=float) + rng.normal(0, 2.5, rows)
    longitudinal = np.array([style_acceleration[label] for label in style], dtype=float) + rng.normal(0, 0.35, rows)
    vertical = np.array([road_vertical[label] for label in road], dtype=float) + rng.normal(0, 0.15, rows)
    surface = np.array([road_factor[label] for label in road], dtype=float)
    speed -= surface * 3
    rpm = 850 + speed * 28 + variance * 18 + surface * 260 + rng.normal(0, 180, rows)
    consumption = 2.8 + speed * 0.055 + variance * 0.04 + surface * 0.7 + rng.normal(0, 0.5, rows)

    return pd.DataFrame(
        {
            "VehicleSpeedAverage": np.clip(speed, 0, 150),
            "VehicleSpeedVariance": np.clip(variance, 0.5, None),
            "EngineCoolantTemperature": np.clip(86 + surface * 3.5 + rng.normal(0, 3, rows), 60, 110),
            "EngineRPM": np.clip(rpm, 650, 6500),
            "FuelConsumptionAverage": np.clip(consumption, 2, 18),
            "VerticalAcceleration": np.clip(vertical, 0.02, None),
            "LongitudinalAcceleration": longitudinal,
            "IntakeAirTemperature": np.clip(19 + surface * 2.5 + rng.normal(0, 3, rows), -10, 45),
            "ManifoldAbsolutePressure": np.clip(35 + speed * 0.6 + surface * 10 + rng.normal(0, 5, rows), 20, 180),
            "traffic": traffic,
            "drivingStyle": style,
            "roadSurface": road,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate demo-only synthetic DriveSense telemetry CSVs.")
    parser.add_argument("--rows-per-file", type=int, default=750, help="Synthetic rows per CSV (default: 750)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rows_per_file < 30:
        raise ValueError("--rows-per-file must be at least 30 to support model training.")

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(RAW_FILES):
        frame = build_demo_frame(args.rows_per_file, args.seed + index)
        path = RAW_DATA_DIR / filename
        frame.to_csv(path, sep=";", decimal=",", index=False)
        print(f"Created {path} ({len(frame):,} synthetic rows)")

    print("\nDemo data only: do not use these models for real vehicle-risk or safety decisions.")


if __name__ == "__main__":
    main()
