# EV Charging Demand Prediction

Regression, high/normal classification, statistical tests, SHAP/LIME, daily forecasting and a Streamlit dashboard.

## Run
    pip install -r requirements.txt
    python src/train.py        # a few minutes; writes models/artifacts.joblib
    streamlit run src/app.py

## Method
- Raw data, duplicates and invalid times removed. IQR outliers in Demand and Duration are removed (limits from training rows); forecasts use all sessions.
- Duration and end time are excluded from features (unknown at session start).
- History features use only sessions finished before the current start.
- Time split: 70% train, 10% validation, 20% test.
- High demand: Demand >= median of the training data.
- SVM trains on the latest 8,000 training rows for speed.
