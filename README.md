# EV Charging Demand Prediction

End-to-end ML project: data cleaning, feature engineering, EDA, statistical analysis, regression, classification
(with class-imbalance handling), SHAP/LIME explainability, demand forecasting and a Streamlit dashboard.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Uses data/raw/ChargingRecordsCleaned.csv (your dataset)
python main.py

streamlit run app/streamlit_app.py
```
Run a single step: `python src/eda.py`, `python src/statistical_analysis.py`, `python src/train_regression.py`,
`python src/train_classification.py`, `python src/explain.py`, `python src/forecasting.py`.
Skip steps: `python main.py --skip eda stats`. Quick smoke test: `EV_FAST=1 python main.py`.

## About ChargingRecordsCleaned.csv
- 72,843 sessions, 2,119 chargers, 14 location types, 2 companies, 2 charger types, 2021-09-30 to 2022-09-30.
- `StartTime` / `EndTime` hold a wrong placeholder date (2026-12-18); only the time of day is valid. The pipeline drops them and uses `StartDatetime` / `EndDatetime`.
- Demand (kWh) is capped at 46.705 (about 4.7% of rows) and Duration at 448.5 min, so these are censored values.
- `Duration` is NOT a model input: it is only known after the session ends and is strongly tied to demand.
- `UserID` 0 (43% of rows) is treated as an anonymous user; user-history features use only identified users.
- Charger-level history is built per `ChargerID`, plus location-level activity in the previous hour and day.

## Column mapping (other datasets)
Required columns (names are auto-mapped, see COLUMN_ALIASES in `src/config.py`):
`start_time`, `charger_type`, `location`, `company`, and either `energy_kwh` or `duration_min`
(or `end_time` so duration can be derived). Optional: `charger_power_kw`, `session_id`, `end_time`.
Demand = `energy_kwh` if present, otherwise `duration_min`.

## Method
- Raw data, duplicates and invalid times removed. IQR outliers in Demand and Duration are removed (limits from training rows); forecasts use all sessions.
- Duration and end time are excluded from features (unknown at session start).
- History features use only sessions finished before the current start.
- Time split: 70% train, 10% validation, 20% test.
- High demand: Demand >= median of the training data.
- SVM trains on the latest 8,000 training rows for speed.


# Add-on: modeling, explainability, forecast and dashboard

Copy `src/features_extra.py`, `src/train_models.py` and `src/app.py` into your project's `src/` folder
(src/app.py is currently empty). Install `requirements_additions.txt`.

Run from the project root:
    python src/train_models.py            # trains everything, writes models/ and outputs/
    streamlit run src/app.py

Needs dataset/cleaned/ChargingRecordsFutureEngineered.csv and dataset/cleaned/ChargingRecordsCleaned.csv
(the second one is only used to bring UserID back for user-history features).
Options: --fast (quick test), --no-tune, --skip-explain.

Fix in your feature notebook: the last cell saves `data` to BOTH files, so ChargingRecordsForecastData.csv
is a copy of the session data, not the daily forecast table. Change the last line to
    update_dataset(forecast_data, forecast_path)
(train_models.py builds its own daily series, so it does not depend on that file.)
