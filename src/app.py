import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from utils import (CURRENCY, DAYS, EXPLAIN, HIGH, LBL, NORMAL, UNIT, build_row, business_gain,
                   load_csv, load_data, load_models, load_summary, local_lime, local_shap)

st.set_page_config(page_title="EV Charging Demand Intelligence", page_icon="⚡", layout="wide")


def apply_filters(full):
    sb = st.sidebar
    sb.header("Filters")
    dmin, dmax = full["StartDatetime"].min().date(), full["StartDatetime"].max().date()
    rng = sb.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    if not isinstance(rng, (tuple, list)) or len(rng) != 2:
        st.info("Select both a start and an end date.")
        st.stop()
    mask = full["StartDatetime"].dt.date.between(rng[0], rng[1])
    for col, label in [("_loc", "Location"), ("_type", "Charger type"), ("_comp", "Charger company")]:
        opts = sorted(full[col].unique())
        mask &= full[col].isin(sb.multiselect(label, opts, default=opts))
    out = full[mask]
    if out.empty:
        st.warning("No sessions match the current filters.")
        st.stop()
    return out


def kpis(f):
    c = st.columns(6)
    c[0].metric("Charging sessions", f"{len(f):,}")
    c[1].metric(f"Total demand ({UNIT})", f"{f['Demand'].sum():,.0f}")
    c[2].metric("Avg demand / session", f"{f['Demand'].mean():.2f}")
    c[3].metric("High-demand share", f"{(f['DemandType'] == 1).mean():.1%}")
    c[4].metric("Active chargers", f"{f['ChargerID'].nunique():,}")
    c[5].metric("Unique users", f"{f['UserID'].nunique():,}")


def page_overview(f, summary):
    st.title("⚡ EV Charging Demand Intelligence")
    st.caption("From raw charging sessions to demand forecasts, high-demand alerts and explainable decisions.")
    kpis(f)
    st.subheader("How this app creates business value")
    st.markdown(
        "- **Predict demand** per location, charger type and time slot, so energy can be bought and staffed ahead of time.\n"
        "- **Flag high-demand sessions** early, so peak load can be managed through pricing, queueing or load shifting.\n"
        "- **Find under-used sites** and over-loaded sites, so new chargers go where they earn the most.\n"
        "- **Explain every prediction** with SHAP and LIME, so operations teams can trust and act on the model.")

    st.subheader("Estimated annual gain (scenario calculator)")
    st.caption("Edit the assumptions to match your business. Results are scenario estimates, not measured profit.")
    with st.expander("Assumptions", expanded=True):
        c = st.columns(3)
        a = {"price": c[0].number_input(f"Selling price ({CURRENCY}/{UNIT})", 0.0, 500.0, 20.0, 0.5),
             "cost": c[0].number_input(f"Energy cost ({CURRENCY}/{UNIT})", 0.0, 500.0, 12.0, 0.5),
             "peak_cost": c[1].number_input(f"Peak-hour energy cost ({CURRENCY}/{UNIT})", 0.0, 500.0, 14.0, 0.5),
             "off_cost": c[1].number_input(f"Off-peak energy cost ({CURRENCY}/{UNIT})", 0.0, 500.0, 8.0, 0.5),
             "shift": c[2].slider("Peak energy shifted to off-peak (%)", 0, 50, 10),
             "uplift": c[2].slider("Demand uplift at under-used sites (%)", 0, 50, 10),
             "penalty": c[0].number_input(f"Cost of each {UNIT} of forecast error ({CURRENCY})", 0.0, 100.0, 3.0, 0.5)}
    g = business_gain(f, summary, a)
    m = st.columns(4)
    m[0].metric("Peak-load shifting", f"{CURRENCY}{g['g1']:,.0f}")
    m[1].metric("Better site utilisation", f"{CURRENCY}{g['g2']:,.0f}")
    m[2].metric("Lower forecast-error cost", f"{CURRENCY}{g['g3']:,.0f}")
    m[3].metric("Total / year", f"{CURRENCY}{g['total']:,.0f}")
    st.plotly_chart(px.bar(x=["Peak-load shifting", "Site utilisation", "Forecast accuracy"],
                           y=[g["g1"], g["g2"], g["g3"]], labels={"x": "", "y": f"{CURRENCY} / year"},
                           title="Estimated gain by lever"))
    st.subheader("What the data and models show")
    i = st.columns(3)
    i[0].info(f"**Peak hours:** {', '.join(f'{h}:00' for h in g['peak_hours'])} carry {g['peak_share']:.0%} of demand.")
    i[1].info(f"**Top location:** {g['top_loc']} holds {g['top_share']:.0%} of demand; "
              f"{g['n_low']} location(s) sit below the median demand per charger.")
    if summary:
        i[2].info(f"**Model quality:** test MAE {summary['test_mae']:.2f} vs {summary['baseline_test_mae']:.2f} "
                  f"for a median baseline; classifier F1 {summary['test_f1']:.2f}.")


def page_location(f):
    st.header("Charging demand by location and charger type")
    kpis(f)
    c1, c2 = st.columns(2)
    by_loc = f.groupby("_loc").agg(total=("Demand", "sum"), avg=("Demand", "mean"), sessions=("Demand", "size")).reset_index()
    c1.plotly_chart(px.bar(by_loc.sort_values("total"), x="total", y="_loc", orientation="h",
                           labels={**LBL, "total": f"Total demand ({UNIT})"}, title="Total demand by location"))
    by_type = f.groupby("_type")["Demand"].mean().reset_index()
    c2.plotly_chart(px.bar(by_type, x="_type", y="Demand", labels={**LBL, "Demand": f"Avg demand ({UNIT})"},
                           title="Average demand by charger type"))
    c3, c4 = st.columns(2)
    by_comp = f.groupby("_comp")["Demand"].sum().reset_index()
    c3.plotly_chart(px.bar(by_comp, x="_comp", y="Demand", labels={**LBL, "Demand": f"Total demand ({UNIT})"},
                           title="Demand by company"))
    heat = f.pivot_table(index="_loc", columns="_type", values="Demand", aggfunc="mean")
    c4.plotly_chart(px.imshow(heat, text_auto=".1f", aspect="auto",
                              labels={"x": "Charger type", "y": "Location", "color": "Avg demand"},
                              title="Avg demand: location × charger type"))
    share = f.groupby("_loc")["DemandType"].mean().reset_index()
    st.plotly_chart(px.bar(share.sort_values("DemandType"), x="DemandType", y="_loc", orientation="h",
                           labels={**LBL, "DemandType": "High-demand share"}, title="High-demand share by location"))
    st.plotly_chart(px.box(f, x="_loc", y="Demand", labels={**LBL, "Demand": f"Demand ({UNIT})"},
                           title="Demand distribution and outliers by location"))
    st.dataframe(by_loc.sort_values("total", ascending=False), hide_index=True)


def page_time(f):
    st.header("Time-based demand trends")
    c = st.columns(2)
    gran = c[0].radio("Granularity", ["Daily", "Weekly", "Monthly"], horizontal=True)
    metric = c[1].radio("Metric", ["Total demand", "Sessions", "Avg demand"], horizontal=True)
    rule = {"Daily": "D", "Weekly": "W", "Monthly": "MS"}[gran]
    ts = f.set_index("StartDatetime")["Demand"].resample(rule).agg(["sum", "count", "mean"])
    col = {"Total demand": "sum", "Sessions": "count", "Avg demand": "mean"}[metric]
    st.plotly_chart(px.line(ts.reset_index(), x="StartDatetime", y=col, labels={"StartDatetime": "", col: metric},
                            title=f"{gran} {metric.lower()}"))
    c1, c2 = st.columns(2)
    hr = f.groupby("Hour")["Demand"].sum().reset_index()
    c1.plotly_chart(px.bar(hr, x="Hour", y="Demand", labels={"Demand": f"Total demand ({UNIT})"}, title="Demand by hour"))
    wd = f.groupby("Weekday")["Demand"].mean().reindex(DAYS).reset_index()
    c2.plotly_chart(px.bar(wd, x="Weekday", y="Demand", labels={"Demand": f"Avg demand ({UNIT})"}, title="Avg demand by weekday"))
    heat = f.pivot_table(index="Weekday", columns="Hour", values="Demand", aggfunc="mean").reindex(DAYS)
    st.plotly_chart(px.imshow(heat, aspect="auto", labels={"color": "Avg demand"}, title="Weekday × hour heatmap"))

    st.subheader("7-day demand outlook (weekday-average baseline)")
    daily = f.set_index("StartDatetime")["Demand"].resample("D").sum()
    recent = daily[daily.index > daily.index.max() - pd.Timedelta(weeks=8)]
    prof = recent.groupby(recent.index.day_name()).mean()
    idx = pd.date_range(daily.index.max() + pd.Timedelta(days=1), periods=7)
    fut = pd.Series([prof.get(d.day_name(), np.nan) for d in idx], index=idx)
    fig = go.Figure()
    fig.add_scatter(x=recent.index, y=recent.values, name="Last 8 weeks (actual)")
    fig.add_scatter(x=fut.index, y=fut.values, name="Outlook", line=dict(dash="dash"))
    fig.update_layout(yaxis_title=f"Daily demand ({UNIT})")
    st.plotly_chart(fig)
    st.caption("Baseline from the last 8 weeks of filtered data. Use the prediction pages for model-based estimates.")


def input_form(full, key):
    with st.form(key):
        c = st.columns(3)
        loc = c[0].selectbox("Location", sorted(full["Location"].unique()))
        ctype = c[1].selectbox("Charger type", sorted(full["ChargerType"].unique()))
        comp = c[2].selectbox("Charger company", sorted(full["ChargerCompany"].unique()))
        d = c[0].date_input("Date", dt.date.today())
        t = c[1].time_input("Start time", dt.time(18, 0))
        hol = c[2].checkbox("Public holiday")
        ok = st.form_submit_button("Predict", type="primary")
    return ok, loc, ctype, comp, pd.Timestamp(dt.datetime.combine(d, t)), hol


def explain_block(pipe, X, task, full):
    c = st.columns(2)
    if c[0].button("Explain with SHAP", key=f"shap_{task}"):
        try:
            s = local_shap(pipe, X).iloc[::-1]
            st.plotly_chart(px.bar(x=s.values, y=s.index, orientation="h", color=(s.values > 0).astype(str),
                                   labels={"x": "SHAP value (impact on prediction)", "y": ""},
                                   title="Top features driving this prediction"))
        except Exception as e:
            st.warning(f"SHAP is not available for this model type: {e}")
    if c[1].button("Explain with LIME", key=f"lime_{task}"):
        try:
            st.dataframe(local_lime(pipe, X, task, full), hide_index=True)
        except Exception as e:
            st.warning(f"LIME could not run: {e}")


def batch_block(pipe, task):
    with st.expander("Batch scoring (upload CSV)"):
        feats = list(pipe.feature_names_in_)
        up = st.file_uploader("CSV containing the model's input columns", type="csv", key=f"up_{task}")
        if up:
            b = pd.read_csv(up)
            miss = [c for c in feats if c not in b.columns]
            if miss:
                st.error(f"Missing columns: {miss}")
            else:
                b["prediction"] = pipe.predict(b[feats])
                st.dataframe(b.head(200))
                st.download_button("Download predictions", b.to_csv(index=False), "predictions.csv")


def page_predict(full, models, task, summary):
    pipe = models[0] if task == "reg" else models[1]
    st.header("Predicted charging demand (regression)" if task == "reg"
              else "High-demand session prediction (classification)")
    st.caption("Calendar features come from the date and time you pick; lag, rolling and historical features come "
               "from the latest recorded session for that location, charger type and company.")
    ok, *args = input_form(full, f"form_{task}")
    if ok:
        st.session_state[f"X_{task}"] = (build_row(full, list(pipe.feature_names_in_), *args), args[0])
    if f"X_{task}" not in st.session_state:
        st.info("Choose the session details and press Predict.")
        return
    X, loc = st.session_state[f"X_{task}"]
    if task == "reg":
        pred = max(float(pipe.predict(X)[0]), 0.0)
        hist = full.loc[full["Location"] == loc, "Demand"].mean()
        c = st.columns(3)
        c[0].metric(f"Predicted demand ({UNIT})", f"{pred:.2f}")
        c[1].metric("Location historical average", f"{hist:.2f}", f"{pred - hist:+.2f} vs avg")
        if summary:
            c[2].metric("Typical error (test MAE)", f"± {summary['test_mae']:.2f}")
    else:
        thr = st.slider("Decision threshold for 'High Demand'", 0.1, 0.9, 0.5, 0.05)
        if hasattr(pipe, "predict_proba"):
            p = float(pipe.predict_proba(X)[0, 1])
            c = st.columns(2)
            c[0].metric("Predicted class", HIGH if p >= thr else NORMAL)
            c[1].metric("Probability of high demand", f"{p:.1%}")
            st.progress(min(max(p, 0.0), 1.0))
        else:
            st.metric("Predicted class", HIGH if int(pipe.predict(X)[0]) == 1 else NORMAL)
    explain_block(pipe, X, task, full)
    batch_block(pipe, task)


def page_explain():
    st.header("Feature importance and explainability")
    c = st.columns(2)
    for col, name, title in [(c[0], "importance_reg.csv", "Regression: top features"),
                             (c[1], "importance_cls.csv", "Classification: top features")]:
        imp = load_csv(name)
        if imp is not None and len(imp):
            col.plotly_chart(px.bar(imp.head(15).sort_values("importance"), x="importance", y="feature",
                                    orientation="h", title=title))
    st.subheader("SHAP summary plots")
    c = st.columns(2)
    for col, fn, cap in [(c[0], "shap_regression.png", "Regression"), (c[1], "shap_classification.png", "Classification")]:
        if (EXPLAIN / fn).exists():
            col.image(str(EXPLAIN / fn), caption=cap)
    st.subheader("LIME explanation of a sample test session")
    t1, t2 = st.tabs(["Regression", "Classification"])
    for tab, fn in [(t1, "lime_regression.html"), (t2, "lime_classification.html")]:
        if (EXPLAIN / fn).exists():
            with tab:
                components.html((EXPLAIN / fn).read_text(encoding="utf-8"), height=520, scrolling=True)
    st.info("For a live SHAP or LIME explanation of your own inputs, use the two prediction pages.")


def main():
    try:
        full, summary = load_data(), load_summary()
    except FileNotFoundError:
        st.error("dataset/cleaned/ChargingRecordsFutureEngineered.csv not found.")
        st.stop()
    pages = ["Overview & Business Value", "Demand by Location & Charger", "Time-Based Trends",
             "Predict Demand (Regression)", "High-Demand Prediction (Classification)", "Feature Importance & Explainability"]
    page = st.sidebar.radio("Navigate", pages)
    if page in pages[:3]:
        f = apply_filters(full)
        if page == pages[0]:
            page_overview(f, summary)
        elif page == pages[1]:
            page_location(f)
        else:
            page_time(f)
    elif page in pages[3:5]:
        try:
            models = load_models()
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        page_predict(full, models, "reg" if page == pages[3] else "cls", summary)
    else:
        page_explain()


main()