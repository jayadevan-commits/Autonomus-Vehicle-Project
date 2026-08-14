# DriveSense AI — Autonomous Vehicle Risk Prediction

DriveSense AI is a Flask and scikit-learn application that classifies three vehicle-risk-related conditions from telemetry data:

- **Traffic congestion:** low, normal, or high.
- **Driving style:** even pace or aggressive.
- **Road surface:** smooth, uneven, or full of holes.

Each prediction uses a separate Random Forest model trained from vehicle speed, acceleration, engine, temperature, fuel, and pressure measurements.

## Project structure

```text
Autonomus-Vehicle-Project/
├── app/                         # Flask application package
│   ├── services/predictor.py     # Model loading and prediction logic
│   ├── static/css/               # Front-end static assets
│   ├── templates/                # Flask HTML templates
│   ├── __init__.py               # Application factory
│   └── routes.py                 # Web routes and form validation
├── data/
│   ├── raw/                      # Source telemetry CSV files (local)
│   └── processed/                # Derived CSV files (local)
├── models/                       # Generated .sav models (local)
├── scripts/
│   ├── train_models.py           # Main model-training command
│   ├── experiments/              # Optional research scripts
│   └── legacy/                   # Preserved legacy scripts; not used by the app
├── run.py                        # Flask development-server entry point
├── requirements.txt              # Python dependencies
└── PROJECT_README.md             # This guide
```

`data/` and `models/` are local working directories. CSV data and generated model files are excluded from Git through `.gitignore`; the `.gitkeep` files preserve their directory structure.

## Prerequisites

- Python 3.13 or another recent Python version supported by the packages in `requirements.txt`
- A virtual environment (you have already created `.venv`)

## Run the project

Run all commands from the project root:

```powershell
cd "D:\projects\Autonomous vehicle Risk prediction\Autonomus-Vehicle-Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run this once for the current terminal session and then activate the environment again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 1. Confirm the raw datasets

The following files must be present in `data/raw/`:

```text
opel_corsa_01.csv
opel_corsa_02.csv
peugeot_207_01.csv
peugeot_207_02.csv
```

They were moved there during the project reorganization. If you clone the project later, copy the source files into `data/raw/` before training.

### Demo data when the original dataset is unavailable

For local development and UI testing only, generate a deterministic synthetic dataset:

```powershell
python scripts/generate_demo_data.py
python scripts/train_models.py
```

The generated files have the expected schema and labels, but they are simulated data. Models trained from them are not valid for real vehicle-risk, research, or safety decisions.

### 2. Train the models

```powershell
python scripts/train_models.py
```

The script cleans the raw telemetry data, trains three Random Forest classifiers, prints accuracy/classification reports, and writes:

```text
models/traffic_model.sav
models/driving_model.sav
models/road_model.sav
```

### 3. Start the web application

```powershell
python run.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser.

Use `Ctrl+C` in the terminal to stop the server.

## Application pages

| URL | Page |
| --- | --- |
| `/` | Landing page |
| `/traffic` | Traffic-congestion prediction form |
| `/driverstyle` | Driving-style prediction form |
| `/roadsurface` | Road-surface prediction form |
| `/cm` | Project information |

The prediction endpoints validate numeric form inputs. If models are missing, the page shows an instruction to run the training command.

## Development notes

- Run `python run.py`, not the legacy root `app.py`; the Flask code now lives in the `app` package.
- Run `python scripts/train_models.py`, not the legacy `demo.py` script.
- `scripts/experiments/` and `scripts/legacy/` are not required to train or run the website.
- This is an educational/research project. It is not validated for safety-critical driving decisions.

## Troubleshooting

**`Model file not found`**

Run `python scripts/train_models.py`, then restart `python run.py`.

**`Missing raw data files`**

Copy the four CSV source files into `data/raw/`, then run training again.

**Port 5000 is already in use**

Stop the other running Flask process with `Ctrl+C`, or update `port=5000` in `run.py`.


SAMPLE TEST DATA

Use these verified demo inputs.
Traffic page:
Field	High congestion	Low congestion
Average vehicle speed	22	90
Engine coolant temperature	88	88
Engine RPM	1650	3500
Average fuel consumption	4.8	8.2
Longitudinal acceleration	0.3	0.3
Vehicle speed variance	7	7


Driving Style page:
Field	Even pace	Aggressive
Average vehicle speed	55	55
Vehicle speed variance	6	25
Average fuel consumption	6.2	7.2
Vertical acceleration	0.2	0.8
Longitudinal acceleration	0.25	1.3
Engine RPM	2500	3100


Road Surface page:
Field	Smooth	Full of holes
Average vehicle speed	55	49
Engine coolant temperature	86	93
Engine RPM	2500	3100
Intake-air temperature	19	24
Average fuel consumption	6.1	7.5
Manifold absolute pressure	68	90
