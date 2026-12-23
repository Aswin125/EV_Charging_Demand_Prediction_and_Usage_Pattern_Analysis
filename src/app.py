"""Streamlit dashboard. Run: streamlit run src/app.py"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_curve, roc_curve)
from lime.lime_tabular import LimeTabularExplainer

ART = Path(__file__).resolve().parents[1] / "models" / "artifacts.joblib"
st.set_page_config(page_title="EV Charging Demand", page_icon="⚡", layout="wide")
if not ART.exists():
    st.error("Run `python src/train.py` first.")
    st.stop()


@st.cache_resource
def load():
    return joblib.load(ART)


art = load()
if not {"forecast", "quality", "removed", "outliers", "test"} <= art.keys():
    st.error("The saved model file is out of date. Run `python src/train.py`, then restart the app.")
    st.stop()
df, x, models = art["data"], art["x"], art["models"]
page = st.sidebar.radio("Page", ["Overview", "Data & EDA", "Statistical tests", "Regression",
                                 "Classification", "Explainability", "Forecast", "New prediction"])
st.title(f"⚡ {page}")

view, test_ids = df, []
if page not in ("Statistical tests", "Forecast", "New prediction"):
    for col in ("Location", "ChargerType", "ChargerCompany"):
        picked = st.sidebar.multiselect(col, sorted(df[col].unique()))
        if picked:
            view = view[view[col].isin(picked)]
    first, last = df.StartDatetime.min().date(), df.StartDatetime.max().date()
    dates = st.sidebar.date_input("Date range", (first, last), first, last)
    if len(dates) == 2:
        view = view[view.StartDatetime.dt.date.between(*dates)]
    if view.empty:
        st.warning("No sessions match these filters.")
        st.stop()
    test_ids = [i - art["test_start"] for i in view.index if i >= art["test_start"]]
else:
    st.sidebar.caption("This page uses all the data; filters don't apply.")

if page in ("Overview", "Data & EDA"):
    for box, label, value in zip(st.columns(4), ["Sessions", "Total demand", "Mean demand", "Users"],
                                 [f"{len(view):,}", f"{view.Demand.sum():,.0f}",
                                  f"{view.Demand.mean():.2f}", f"{view.UserID.nunique():,}"]):
        box.metric(label, value)
if page == "Overview":
    st.caption("Totals and revenue exclude outlier sessions. Forecasts include all sessions.")
    st.subheader("Business value")
    by_hour = view.groupby("hour").Demand.sum()
    by_place = view.groupby("Location").Demand.sum()
    st.write(f"In this selection, the three busiest start hours are "
             f"{', '.join(f'{h}:00' for h in by_hour.nlargest(3).index)}, and "
             f"**{by_place.idxmax()}** has the most demand ({by_place.max() / by_place.sum():.0%}).")
    st.table(pd.DataFrame([
        ("Demand forecasting", "Plan capacity and staff for busy days", "Fewer lost sessions"),
        ("Station planning", "Add chargers where demand stays high", "New sales from new capacity"),
        ("Peak management", "Time-of-use pricing and off-peak offers", "Better use of idle hours, lower peak cost"),
        ("Utilization analysis", "Move or promote underused chargers", "More sales per charger"),
        ("Maintenance timing", "Service chargers in quiet periods", "Less downtime when demand is high"),
    ], columns=["Use", "Action", "How it can raise revenue or margin"]).set_index("Use"))
    st.subheader("Revenue scenario")
    st.caption("The data has no price or cost fields, so this is a what-if based on your "
               "assumptions, not a measured result. Demand is assumed to be in kWh.")
    left, right = st.columns(2)
    price = left.number_input("Selling price per kWh (₹)", 1.0, 100.0, 18.0)
    uplift = right.slider("Extra energy sold through these actions (%)", 0, 20, 5)
    days = (df.StartDatetime.max() - df.StartDatetime.min()).days + 1
    yearly = view.Demand.sum() * 365 / days * price
    a, b = st.columns(2)
    a.metric("Estimated yearly revenue", f"₹{yearly:,.0f}")
    b.metric("Extra revenue in this scenario", f"₹{yearly * uplift / 100:,.0f}")

elif page == "Data & EDA":
    st.write("Cleaning: duplicates and invalid times are removed. Features: hour, day, month, "
             "weekday, weekend, peak hour and past usage.")
    st.dataframe(view.head(100), hide_index=True)
    st.subheader("Data quality (raw file)")
    st.dataframe(art["quality"])
    st.subheader("Cleaning rules and rows removed (rules can overlap)")
    st.dataframe(art["removed"])
    st.subheader("Outliers and skew")
    for col in ("Demand", "Duration"):
        st.plotly_chart(px.box(view, x="ChargerType", y=col, title=f"{col} by charger type"))
    st.write(f"Demand skew: {view.Demand.skew():.2f}. IQR outliers in Demand and Duration are removed.")
    st.write("Effect of removing outliers (LightGBM, validation data):")
    st.dataframe(art["outliers"], hide_index=True)
    st.subheader("Imbalance")
    st.write("The High/Normal target is split at the median, so it is nearly balanced. "
             "Charger type, company and location are uneven, which oversampling the target "
             "would not fix.")
    for col in ("ChargerType", "ChargerCompany", "Location"):
        st.plotly_chart(px.bar(view[col].astype(str).value_counts(), title=f"Sessions by {col}"))
    test = df.iloc[art["test_start"]:]
    err = (test.Demand - models["reg"].predict(x.iloc[art["test_start"]:])).abs()
    for col in ("ChargerType", "Location"):
        st.write(f"Test error by {col}:")
        st.dataframe(err.groupby(test[col]).agg(MAE="mean", sessions="count"))
    st.subheader("Charger utilization")
    use = view.groupby(["Location", "ChargerID"]).Demand.agg(["count", "sum"]).reset_index()
    st.dataframe(use.sort_values("count"), hide_index=True)
    method = st.radio("Correlation", ["pearson", "spearman"], horizontal=True)
    nums = view[["Demand", "hour", "dayofweek", "month", "UserID_mean", "ChargerID_mean", "Location_mean"]]
    st.plotly_chart(px.imshow(nums.corr(method=method), text_auto=".2f"))
    st.subheader("Variance inflation factor (training data)")
    st.dataframe(art["vif"])
    for col in ("Location", "ChargerType", "ChargerCompany", "hour", "dayofweek"):
        g = view.groupby(col).Demand.agg(["mean", "sum", "count"]).reset_index()
        if col.startswith("Charger"):
            g[col] = g[col].astype(str)
        st.plotly_chart(px.bar(g, x=col, y="mean", hover_data=["sum", "count"],
                               title=f"Mean demand by {col}"))
    st.plotly_chart(px.line(view.set_index("StartDatetime").Demand.resample("W").sum(),
                            title="Weekly total demand"))

elif page == "Statistical tests":
    st.write("H0: no difference between groups (t-test, ANOVA) or no association "
             f"(chi-square, High = Demand ≥ {art['threshold']:.2f}). Significance level 0.05.")
    st.caption("With about 72,000 rows, tiny differences can be significant, so read the "
               "effect size. Sessions repeat by user, so p-values are optimistic.")
    names = {"ChargerType": "charger type", "ChargerCompany": "charger company",
             "weekend": "weekend vs weekday", "Location": "location",
             "daypart": "time of day", "dayofweek": "day of week", "month": "month"}
    purpose = {
        "Two-sample (Welch t)": "whether mean demand differs between the two groups of {}",
        "Mann-Whitney U": "whether demand tends to be higher in one group of {} (no normality assumed)",
        "One-way ANOVA": "whether mean demand differs across the categories of {}",
        "Kruskal-Wallis": "whether the demand distribution differs across {} (no normality assumed)",
        "Chi-square": "whether being a high-demand session is associated with {}"}
    table = art["stats"].copy()
    table.insert(2, "what_we_test", [purpose[t].format(names[f]).capitalize()
                                     for t, f in zip(table.test, table.factor)])
    table["reject_H0"] = table.p_value < 0.05
    st.dataframe(table, hide_index=True,
                 column_config={"p_value": st.column_config.NumberColumn(format="%.2e")})
    one = table.iloc[st.selectbox(
        "Explain one test", range(len(table)),
        format_func=lambda i: f"{table.test[i]}: {names[table.factor[i]]}")]
    st.info(f"**What we test:** {one.what_we_test}.\n\n"
            f"**H0:** no difference or association. **H1:** there is one.\n\n"
            f"**Result:** p = {one.p_value:.2g}, so we "
            f"{'reject' if one.reject_H0 else 'fail to reject'} H0. "
            f"{one.effect} = {one.effect_size:.3f} shows how strong it is.")
    factor = st.selectbox("Inspect a factor", table.factor.unique())
    st.plotly_chart(px.box(df, x=factor, y="Demand"))

elif page in ("Regression", "Classification"):
    task, metric = ("reg", "RMSE") if page == "Regression" else ("cls", "ROC_AUC")
    res = art["results"][task]
    st.dataframe(res, hide_index=True)
    st.plotly_chart(px.bar(res, x="model", y=metric, color="split", barmode="group",
                           title=f"Training vs validation {metric}"))
    st.caption("Models are tuned and chosen on validation data. Training scores show overfitting.")
    st.subheader(f"Final test result: {art['chosen'][task]}")
    st.dataframe(pd.DataFrame([art["test"][task]]), hide_index=True)
    imp = pd.Series(models[task].feature_importances_, index=x.columns).nlargest(10)
    st.plotly_chart(px.bar(imp[::-1], orientation="h",
                           title=f"Feature importance ({art['chosen'][task]})"))
    if task == "cls":
        st.subheader("Class imbalance (logistic regression, validation)")
        st.write("Training class shares:", art["class_share"])
        st.dataframe(art["balance"])
    model, xt = models[task], x.iloc[art["test_start"]:]
    y = df.Demand.iloc[art["test_start"]:]
    if task == "reg":
        pred = model.predict(xt)
        st.plotly_chart(px.scatter(x=y, y=pred, opacity=0.2, title="Actual vs predicted (test)",
                                   labels={"x": "Actual", "y": "Predicted"}))
        st.plotly_chart(px.scatter(x=pred, y=y - pred, opacity=0.2, title="Residuals",
                                   labels={"x": "Predicted", "y": "Residual"}))
        st.plotly_chart(px.histogram(x=y - pred, title="Error distribution"))
    else:
        true = (y >= art["threshold"]).astype(int)
        prob = model.predict_proba(xt)[:, 1]
        label = (prob >= 0.5).astype(int)
        st.plotly_chart(px.imshow(confusion_matrix(true, label), text_auto=True, title="Confusion matrix",
                                  x=["Normal", "High"], y=["Normal", "High"],
                                  labels={"x": "Predicted", "y": "Actual"}))
        st.code(classification_report(true, label, target_names=["Normal", "High"]))
        fpr, tpr, _ = roc_curve(true, prob)
        st.plotly_chart(px.line(x=fpr, y=tpr, title="ROC curve",
                                labels={"x": "False positive rate", "y": "True positive rate"}))
        prec, rec, _ = precision_recall_curve(true, prob)
        st.plotly_chart(px.line(x=rec, y=prec, title="Precision-recall curve",
                                labels={"x": "Recall", "y": "Precision"}))
    st.subheader("Predict a test-period session")
    if not test_ids:
        st.info("No test-period sessions match these filters. Widen the date range.")
        st.stop()
    idx = st.selectbox("Test session number (filtered)", test_ids)
    i = art["test_start"] + idx
    st.write(df.iloc[i][["StartDatetime", "Location", "ChargerType", "ChargerCompany"]].astype(str))
    if task == "reg":
        a, b = st.columns(2)
        a.metric("Predicted demand", f"{models[task].predict(x.iloc[[i]])[0]:.2f}")
        b.metric("Actual demand", f"{df.Demand.iloc[i]:.2f}")
    else:
        a, b = st.columns(2)
        a.metric("Probability of high demand", f"{models[task].predict_proba(x.iloc[[i]])[0, 1]:.0%}")
        b.metric("Actual class", "High" if df.Demand.iloc[i] >= art["threshold"] else "Normal")

elif page == "Explainability":
    st.write("SHAP and LIME show which features push a prediction up or down.")
    if not test_ids:
        st.info("No test-period sessions match these filters. Widen the date range.")
        st.stop()
    idx = st.selectbox("Test session number (filtered)", test_ids)
    row = x.iloc[[art["test_start"] + idx]]
    choice = st.radio("Explain", ["Demand", "High-demand class"], horizontal=True)
    task = "reg" if choice == "Demand" else "cls"
    model = models[task]
    explainer = shap.TreeExplainer(model)
    def shap_for(data):
        v = np.asarray(explainer.shap_values(data))
        return v[..., 1] if v.ndim == 3 else v  # forests return one set per class

    values = shap_for(row)[0]
    top = pd.Series(values, index=x.columns).sort_values(key=abs).tail(10)
    st.plotly_chart(px.bar(top, orientation="h", title="SHAP: this session"))
    sample = x.iloc[art["test_start"]:].sample(500, random_state=42)
    overall = pd.DataFrame(shap_for(sample), columns=x.columns).abs().mean()
    st.plotly_chart(px.bar(overall.nlargest(10)[::-1], orientation="h", title="SHAP: overall"))
    lime = LimeTabularExplainer(
        x.iloc[:art["train_end"]].to_numpy(float), feature_names=list(x.columns),
        mode="regression" if task == "reg" else "classification", random_state=42)

    def predict(a):
        frame = pd.DataFrame(a, columns=x.columns)
        return model.predict(frame) if task == "reg" else model.predict_proba(frame)

    exp = lime.explain_instance(row.to_numpy(float)[0], predict, num_features=10)
    st.subheader("SHAP summary and waterfall")
    shap.summary_plot(shap_for(sample), sample, show=False, max_display=10)
    st.pyplot(plt.gcf())
    plt.close("all")
    one = explainer(row)
    shap.plots.waterfall(one[0, :, 1] if one.values.ndim == 3 else one[0], show=False)
    st.pyplot(plt.gcf())
    plt.close("all")
    st.subheader("Permutation importance (2,000 test sessions)")
    ids = x.iloc[art["test_start"]:].sample(2000, random_state=1).index
    target = df.Demand[ids] if task == "reg" else df.Demand[ids] >= art["threshold"]
    perm = permutation_importance(model, x.loc[ids], target, n_repeats=3, random_state=42)
    st.bar_chart(pd.Series(perm.importances_mean, index=x.columns).nlargest(10))
    st.subheader("LIME")
    st.dataframe(pd.DataFrame(exp.as_list(), columns=["condition", "weight"]), hide_index=True)

elif page == "Forecast":
    name = st.selectbox("Segment", list(art["forecast"]))
    days = st.radio("Horizon (days)", [7, 14, 30], horizontal=True)
    f = art["forecast"][name]
    future = f["future"].iloc[:days]
    chart = future.join(f["history"].iloc[-120:].rename("Actual"), how="outer")
    st.plotly_chart(px.line(chart, title="Daily total demand (Low/High: 10-90% backtest errors)"))
    st.write(f"Model: {f['best']}. Peak day: {future.Forecast.idxmax():%d %b %Y}. "
             f"Days with no sessions, counted as zero: {f['missing']}.")
    st.write("Models are chosen on two validation windows; the test window is the last 30 days.")
    st.dataframe(f["scores"][f["scores"].horizon == days], hide_index=True)

else:
    st.write("Demand for a session that hasn't started, using only earlier sessions.")
    location = st.selectbox("Location", sorted(df.Location.unique()))
    company = st.selectbox("Charger company", sorted(df.ChargerCompany.unique()))
    ctype = st.selectbox("Charger type", sorted(df.ChargerType.unique()))
    charger = st.number_input("Charger ID (0 if unknown)", 0)
    user = st.number_input("User ID (-1 if new)", -1)
    default = df.StartDatetime.max()
    when = pd.Timestamp.combine(st.date_input("Date", default.date()),
                                st.time_input("Start time", default.time()))
    row = dict.fromkeys(x.columns, 0.0)
    done = df[df.EndDatetime < when]
    mean = df.Demand.iloc[:art["train_end"]].mean()
    keys = {"UserID": user, "ChargerID": charger, "Location": location, "ChargerCompany": company}
    for key, value in keys.items():
        past = done[done[key] == value].sort_values("EndDatetime")
        row[f"{key}_count"] = len(past)
        row[f"{key}_mean"] = past.Demand.mean() if len(past) else mean
        if key == "ChargerID":
            row["ChargerID_prev"] = past.Demand.iloc[-1] if len(past) else mean
            row["gap_hours"] = ((when - past.EndDatetime.iloc[-1]).total_seconds() / 3600
                                if len(past) else -1)
    row.update(ChargerCompany=company, ChargerType=ctype, hour=when.hour, dayofweek=when.day_of_week,
               day=when.day, month=when.month, quarter=when.quarter,
               weekend=int(when.day_of_week >= 5), month_start=int(when.is_month_start),
               month_end=int(when.is_month_end),
               peak_hour=int(7 <= when.hour <= 10 or 17 <= when.hour <= 22))
    row["Location_" + location.replace(" ", "_")] = 1
    frame = pd.DataFrame([row])[list(x.columns)]
    a, b = st.columns(2)
    a.metric("Predicted demand", f"{models['reg'].predict(frame)[0]:.2f}")
    b.metric("Probability of high demand", f"{models['cls'].predict_proba(frame)[0, 1]:.0%}")
