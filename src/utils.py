import pandas as pd
import numpy
import seaborn as sns
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "cleaned" / "ChargingRecordsFutureEngineered.csv"
OUT = ROOT / "outputs"
EXPLAIN, REPORTS = OUT / "explain", OUT / "reports"

UNIT, CURRENCY = "kWh", "₹"                    # CHANGE if your Demand unit/currency differs
HIGH, NORMAL = "High Demand", "Normal Demand"  # DemandType 1 / 0
LBL = {"_loc": "Location", "_type": "Charger type", "_comp": "Company"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


# Below fuction updates the cleaned dataset
def update_dataset(dataset, path):
    dataset.to_csv(f'{path}', index = False)
    return "Done"


def save_fig(name):
    output = r"C:\Users\Aswin\GUVI\EV Charging Demand Prediction\notebook\output"

    # Ensure .png extension only once
    if not name.endswith(".png"):
        name = name + ".png"

    save_path = os.path.join(output, name)

    plt.tight_layout()

    # Skip saving if file already exists
    if os.path.exists(save_path):
        print(f"File exists, skipping: {save_path}")
        return

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    
    print(f"Saved: {save_path}")


@st.cache_data(show_spinner="Loading data...")
def load_data():
    d = pd.read_csv(DATA_PATH, low_memory=False)
    d["StartDatetime"] = pd.to_datetime(d["StartDatetime"], errors="coerce")
    d = (d.dropna(subset=["StartDatetime", "Demand", "DemandType"])
          .sort_values("StartDatetime", kind="stable").reset_index(drop=True))
    d["DemandType"] = d["DemandType"].astype(int)
    d["Hour"] = d["StartDatetime"].dt.hour
    d["Weekday"] = d["StartDatetime"].dt.day_name()
    d["_loc"] = d["Location"].astype(str)
    d["_type"] = d["ChargerType"].astype(str)
    d["_comp"] = d["ChargerCompany"].astype(str)
    return d


@st.cache_data
def load_csv(name):
    p = REPORTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_summary():
    p = REPORTS / "metrics_summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _find(*names):
    for n in names:
        if (OUT / n).exists():
            return OUT / n
    raise FileNotFoundError(f"None of {names} found in {OUT}")


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    with open(_find("final_regression_model.pkl", "final_regression_pipeline.pkl"), "rb") as f:
        reg = pickle.load(f)
    with open(_find("final_classification_model.pkl", "final_classification_pipeline.pkl"), "rb") as f:
        cls = pickle.load(f)
    return reg, cls


def build_row(full, feats, loc, ctype, comp, ts, holiday):
    """One model-input row: calendar features from the chosen time, history from the latest matching session."""
    sub = full[(full["Location"] == loc) & (full["ChargerType"] == ctype) & (full["ChargerCompany"] == comp)]
    if sub.empty:
        sub = full[full["Location"] == loc]
    if sub.empty:
        sub = full
    row = sub.sort_values("StartDatetime").iloc[-1][feats].to_dict()
    row.update({"Location": loc, "ChargerType": ctype, "ChargerCompany": comp})
    h, dow = ts.hour, ts.dayofweek
    calc = {"day": ts.day, "dayofweek": dow, "dayofyear": ts.dayofyear, "weekofyear": int(ts.isocalendar().week),
            "month": ts.month, "quarter": ts.quarter, "year": ts.year, "isweekend": int(dow >= 5),
            "ismonthstart": int(ts.is_month_start), "ismonthend": int(ts.is_month_end), "isholiday": int(holiday),
            "hoursin": np.sin(2 * np.pi * h / 24), "hourcos": np.cos(2 * np.pi * h / 24),
            "dowsin": np.sin(2 * np.pi * dow / 7), "dowcos": np.cos(2 * np.pi * dow / 7)}
    for col in feats:
        k = norm(col)
        if k in calc:
            row[col] = calc[k]
        elif k in ("peakhour", "timeperiod"):
            mp = full.groupby("Hour")[col].agg(lambda s: s.mode().iloc[0])
            row[col] = mp.get(h, row[col])
    return pd.DataFrame([row])[feats].astype(full[feats].dtypes.to_dict())


def local_shap(pipe, X, top=10):
    import shap
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    Xt = pd.DataFrame(prep.transform(X), columns=names)
    sv = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    s = pd.Series(sv[0], index=names)
    return s.reindex(s.abs().sort_values(ascending=False).index).head(top)


def local_lime(pipe, X, task, full, top=10):
    from lime.lime_tabular import LimeTabularExplainer
    feats = list(pipe.feature_names_in_)
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    bg = load_csv("background_sample.csv")[feats].astype(full[feats].dtypes.to_dict())
    ex = LimeTabularExplainer(prep.transform(bg), feature_names=names, random_state=42,
                              mode="regression" if task == "reg" else "classification")
    fn = model.predict if task == "reg" else model.predict_proba
    exp = ex.explain_instance(prep.transform(X)[0], fn, num_features=top)
    return pd.DataFrame(exp.as_list(), columns=["Condition", "Weight"])


def business_gain(f, summary, a):
    """Scenario estimate of annual gain. `a` holds the user's editable assumptions."""
    days = max((f["StartDatetime"].max() - f["StartDatetime"].min()).days + 1, 1)
    ann = 365 / days
    hourly = f.groupby("Hour")["Demand"].sum()
    peak_hours = hourly[hourly >= hourly.quantile(0.75)].index
    peak_energy = f.loc[f["Hour"].isin(peak_hours), "Demand"].sum()
    ls = f.groupby("_loc").agg(demand=("Demand", "sum"), chargers=("ChargerID", "nunique"))
    ls["per_charger"] = ls["demand"] / ls["chargers"]
    low = ls[ls["per_charger"] < ls["per_charger"].median()]
    g1 = peak_energy * a["shift"] / 100 * (a["peak_cost"] - a["off_cost"]) * ann
    g2 = low["demand"].sum() * a["uplift"] / 100 * (a["price"] - a["cost"]) * ann
    mm, mb = summary.get("test_mae"), summary.get("baseline_test_mae")
    g3 = len(f) * max(mb - mm, 0) * a["penalty"] * ann if mm is not None and mb is not None else 0.0
    top = ls["demand"].sort_values(ascending=False)
    return {"g1": g1, "g2": g2, "g3": g3, "total": g1 + g2 + g3, "peak_hours": sorted(peak_hours),
            "peak_share": peak_energy / f["Demand"].sum(), "n_low": len(low),
            "top_loc": top.index[0], "top_share": top.iloc[0] / top.sum()}
