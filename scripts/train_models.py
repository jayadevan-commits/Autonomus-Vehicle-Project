"""Train the three DriveSense classification models from raw telemetry CSVs."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
RAW_FILES = ("opel_corsa_01.csv", "opel_corsa_02.csv", "peugeot_207_01.csv", "peugeot_207_02.csv")

MODEL_CONFIG = {
    "traffic": ("traffic_model.sav", "traffic", ["VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM", "FuelConsumptionAverage", "LongitudinalAcceleration", "VehicleSpeedVariance"]),
    "driving_style": ("driving_model.sav", "drivingStyle", ["VehicleSpeedAverage", "VehicleSpeedVariance", "FuelConsumptionAverage", "VerticalAcceleration", "LongitudinalAcceleration", "EngineRPM"]),
    "road_surface": ("road_model.sav", "roadSurface", ["VehicleSpeedAverage", "EngineCoolantTemperature", "EngineRPM", "IntakeAirTemperature", "FuelConsumptionAverage", "ManifoldAbsolutePressure"]),
}


def load_data(raw_data_dir: Path) -> pd.DataFrame:
    missing_files = [name for name in RAW_FILES if not (raw_data_dir / name).is_file()]
    if missing_files:
        expected = "\n  ".join(missing_files)
        raise FileNotFoundError(
            f"Raw telemetry files are missing from:\n  {raw_data_dir}\n\n"
            f"Expected:\n  {expected}\n\n"
            "Copy the original CSVs into that folder, or pass their folder explicitly:\n"
            "  python scripts/train_models.py --data-dir \"D:\\path\\to\\raw-csvs\""
        )
    frames = [pd.read_csv(raw_data_dir / name, sep=";", decimal=",") for name in RAW_FILES]
    return pd.concat(frames, ignore_index=True)


def clean_numeric_features(data: pd.DataFrame) -> pd.DataFrame:
    target_columns = {"traffic", "drivingStyle", "roadSurface"}
    cleaned = data.copy()
    for column in cleaned.columns:
        if column not in target_columns:
            numeric = pd.to_numeric(cleaned[column].astype(str).str.replace(",", ".", regex=False), errors="coerce")
            if numeric.isna().all():
                raise ValueError(f"Feature column '{column}' contains no numeric values.")
            cleaned[column] = numeric.fillna(numeric.median())
    return cleaned


def validate_training_data(data: pd.DataFrame, target: str, features: list[str]) -> None:
    required_columns = [*features, target]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns required for '{target}': {', '.join(missing_columns)}")

    if data[target].isna().any() or (data[target].astype(str).str.strip() == "").any():
        raise ValueError(f"Target column '{target}' contains empty labels.")

    class_counts = data[target].value_counts()
    too_small = class_counts[class_counts < 2]
    if not too_small.empty:
        labels = ", ".join(f"{label} ({count})" for label, count in too_small.items())
        raise ValueError(f"Each '{target}' class needs at least two samples for a stratified split; found: {labels}")


def train_and_save(data: pd.DataFrame, name: str, output_filename: str, target: str, features: list[str]) -> None:
    validate_training_data(data, target, features)
    # A 20% test split can be smaller than the number of classes in small datasets.
    # Ensure every class can appear in both stratified partitions.
    test_size = max(0.2, data[target].nunique() / len(data))
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], data[target], test_size=test_size, random_state=42, stratify=data[target]
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    MODELS_DIR.mkdir(exist_ok=True)
    with (MODELS_DIR / output_filename).open("wb") as model_file:
        pickle.dump(model, model_file)

    print(f"\n{name.replace('_', ' ').title()} model")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DriveSense models from the four raw telemetry CSVs.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Directory containing the raw CSV files (default: {RAW_DATA_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = clean_numeric_features(load_data(args.data_dir.expanduser().resolve()))
    print(f"Loaded {len(data):,} telemetry records.")
    for name, (filename, target, features) in MODEL_CONFIG.items():
        train_and_save(data, name, filename, target, features)
    print(f"Models saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
