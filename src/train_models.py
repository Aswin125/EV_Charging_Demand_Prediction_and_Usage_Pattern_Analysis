"""Regression + classification + explainability + forecast for the EV charging project.
Run from the project root:  python src/train_models.py          (add --fast for a quick test, --skip-explain to skip SHAP/LIME)"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).parent))
from features_extra import CAT, FEATURES, NUM, ROOT, TARGET, build_model_frame

warnings.filterwarnings("ignore")
MODELS, OUT = ROOT / "models", ROOT / "outputs"
EXPL = OUT / "explain"
for d in (MODELS, OUT, EXPL):
    d.mkdir(parents=True, exist_ok=True)
SEED = 42
ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true")
ap.add_argument("--skip-explain", action="store_true")
ap.add_argument("--no-tune", action="store_true")
ARGS, _ = ap.parse_known_args()
N_EST = 60 if ARGS.fast else 300
SVM_ROWS = 6000


def preprocessor():
    num = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())])
    cat = Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                    ("e", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False))])
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)], sparse_threshold=0, verbose_feature_names_out=False)


def regressors():
    m = {"Linear Regression": LinearRegression(),
         "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=SEED),
         "Random Forest": RandomForestRegressor(n_estimators=N_EST, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
         "Gradient Boosting": GradientBoostingRegressor(n_estimators=N_EST, learning_rate=0.05, max_depth=4, random_state=SEED),
         "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=N_EST, learning_rate=0.05, random_state=SEED)}
    try:
        from xgboost import XGBRegressor
        m["XGBoost"] = XGBRegressor(n_estimators=N_EST, learning_rate=0.05, max_depth=6, subsample=0.9,
                                    colsample_bytree=0.9, n_jobs=-1, random_state=SEED)
    except Exception:
        print("XGBoost not installed - skipped")
    try:
        from lightgbm import LGBMRegressor
        m["LightGBM"] = LGBMRegressor(n_estimators=N_EST, learning_rate=0.05, num_leaves=31, subsample=0.9,
                                      colsample_bytree=0.9, n_jobs=-1, random_state=SEED, verbose=-1)
    except Exception:
        print("LightGBM not installed - skipped")
    return m


def classifiers(names=None):
    m = {"Logistic Regression": LogisticRegression(max_iter=3000, random_state=SEED),
         "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, random_state=SEED),
         "Random Forest": RandomForestClassifier(n_estimators=N_EST, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
         "KNN": KNeighborsClassifier(n_neighbors=25),
         "SVM": SVC(C=3, probability=True, random_state=SEED)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=N_EST, learning_rate=0.05, max_depth=6, subsample=0.9,
                                     colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1, random_state=SEED)
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=N_EST, learning_rate=0.05, num_leaves=31, subsample=0.9,
                                       colsample_bytree=0.9, n_jobs=-1, random_state=SEED, verbose=-1)
    except Exception:
        pass
    return {k: v for k, v in m.items() if names is None or k in names}


def samplers():
    s = {"NoSampling": None, "ClassWeight": "cw"}
    try:
        from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
        s.update(RandomOverSampler=RandomOverSampler(random_state=SEED), SMOTE=SMOTE(random_state=SEED),
                 ADASYN=ADASYN(random_state=SEED))
    except Exception:
        print("imbalanced-learn not installed - resampling skipped")
    return s


GRIDS = {"Random Forest": {"model__n_estimators": [200, 400], "model__max_depth": [None, 15, 25],
                           "model__min_samples_leaf": [3, 5, 10], "model__max_features": ["sqrt", 0.5]},
         "Gradient Boosting": {"model__n_estimators": [200, 400], "model__learning_rate": [0.03, 0.05, 0.1],
                               "model__max_depth": [3, 4, 5]},
         "HistGradientBoosting": {"model__max_iter": [200, 400], "model__learning_rate": [0.03, 0.05, 0.1],
                                  "model__max_leaf_nodes": [15, 31, 63]},
         "XGBoost": {"model__n_estimators": [300, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                     "model__max_depth": [4, 6, 8], "model__subsample": [0.8, 1.0]},
         "LightGBM": {"model__n_estimators": [300, 600], "model__learning_rate": [0.03, 0.05, 0.1],
                      "model__num_leaves": [15, 31, 63], "model__subsample": [0.8, 1.0]}}


def reg_metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, p)}


def clf_metrics(y, pred, prob):
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, prob), "PR_AUC": average_precision_score(y, prob)}


def importance(pipe, X, y, scoring):
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        return (pd.DataFrame({"feature": pipe.named_steps["prep"].get_feature_names_out(),
                              "importance": model.feature_importances_}).sort_values("importance", ascending=False))
    Xs = X.sample(min(3000, len(X)), random_state=0)
    r = permutation_importance(pipe, Xs, y.loc[Xs.index], n_repeats=3, random_state=0, scoring=scoring, n_jobs=1)
    return pd.DataFrame({"feature": X.columns, "importance": r.importances_mean}).sort_values("importance", ascending=False)


def plot_importance(imp, title, path):
    top = imp.head(20).iloc[::-1]
    plt.figure(figsize=(9, 7)); plt.barh(top["feature"], top["importance"], color="teal")
    plt.title(title); plt.tight_layout(); plt.savefig(path, dpi=140); plt.close()


def train_regression(df, n, X_tr, X_te):
    y_tr, y_te = df[TARGET].iloc[:n], df[TARGET].iloc[n:]
    rows = [{"Model": "Baseline: charger average", **reg_metrics(y_te, df["ChargerAvgDemand"].iloc[n:])}]
    fitted = {}
    for name, model in regressors().items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)]).fit(X_tr, np.log1p(y_tr))
        pred = np.expm1(pipe.predict(X_te))
        m = reg_metrics(y_te, pred); rows.append({"Model": name, **m}); fitted[name] = (pipe, pred)
        print(f"  {name:22s} MAE={m['MAE']:.3f} RMSE={m['RMSE']:.3f} R2={m['R2']:.4f}")
    res = pd.DataFrame(rows)
    ml = res.iloc[1:].sort_values("RMSE")
    best = ml.iloc[0]["Model"]; pipe, pred = fitted[best]; final = best
    if not (ARGS.fast or ARGS.no_tune) and best in GRIDS:
        print(f"  tuning {best} ...")
        s = RandomizedSearchCV(clone(pipe), GRIDS[best], n_iter=10, cv=TimeSeriesSplit(3),
                               scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=1)
        s.fit(X_tr, np.log1p(y_tr)); tp = np.expm1(s.predict(X_te)); tm = reg_metrics(y_te, tp)
        res = pd.concat([res, pd.DataFrame([{"Model": f"{best} (tuned)", **tm}])], ignore_index=True)
        if tm["RMSE"] < ml.iloc[0]["RMSE"]:
            pipe, pred, final = s.best_estimator_, tp, f"{best} (tuned)"
    res.sort_values("RMSE").to_csv(OUT / "regression_results.csv", index=False)
    joblib.dump(pipe, MODELS / "regression_best.joblib")
    json.dump({"best_model": final, "features": FEATURES, "numeric": NUM, "categorical": CAT, "log_target": True,
               "test_metrics": reg_metrics(y_te, pred)}, open(MODELS / "regression_metadata.json", "w"), indent=2)
    imp = importance(pipe, X_te, np.log1p(y_te), "neg_root_mean_squared_error")
    imp.to_csv(OUT / "regression_feature_importance.csv", index=False)
    plot_importance(imp, f"Regression feature importance ({final})", OUT / "regression_feature_importance.png")
    resid = y_te.values - pred
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].scatter(y_te, pred, s=4, alpha=0.25); ax[0].plot([0, 47], [0, 47], "r--"); ax[0].set(title="Actual vs predicted")
    ax[1].hist(resid, bins=50); ax[1].set(title="Residuals")
    e = pd.Series(np.abs(resid)).groupby(df["Hour"].iloc[n:].values).mean(); ax[2].bar(e.index, e.values); ax[2].set(title="MAE by hour")
    plt.tight_layout(); plt.savefig(OUT / "regression_diagnostics.png", dpi=140); plt.close()
    print(f"  best regression: {final}")


def build_clf(model, sampler):
    model = clone(model); steps = [("prep", preprocessor())]
    if sampler == "cw":
        if "class_weight" in model.get_params():
            model.set_params(class_weight="balanced")
        sampler = None
    if sampler is not None:
        from imblearn.pipeline import Pipeline as IPipe
        return IPipe(steps + [("sampler", clone(sampler)), ("model", model)])
    return Pipeline(steps + [("model", model)])


def run_clf_experiment(label, y_tr, y_te, X_tr, X_te, names=None):
    print(f"  == {label} | positive rate train {y_tr.mean():.1%}, test {y_te.mean():.1%}")
    rows, best, smp = [], {"F1": -1}, samplers()
    for mname, model in classifiers(names).items():
        for sname, s in smp.items():
            if mname == "SVM" and sname != "NoSampling":
                continue
            Xa, ya = (X_tr.iloc[-SVM_ROWS:], y_tr.iloc[-SVM_ROWS:]) if mname == "SVM" else (X_tr, y_tr)
            pipe = build_clf(model, s)
            try:
                pipe.fit(Xa, ya)
            except Exception as ex:
                print(f"     skip {mname}+{sname}: {str(ex)[:60]}"); continue
            prob = pipe.predict_proba(X_te)[:, 1]; pred = (prob >= 0.5).astype(int)
            m = clf_metrics(y_te, pred, prob); rows.append({"Scenario": label, "Model": mname, "Sampler": sname, **m})
            light = mname in ("LightGBM", "XGBoost"); was_light = best.get("model") in ("LightGBM", "XGBoost")
            if m["F1"] > best["F1"] + 0.003 or (abs(m["F1"] - best["F1"]) <= 0.003 and light and not was_light):
                best = {"F1": m["F1"], "pipe": pipe, "model": mname, "sampler": sname, "prob": prob, "pred": pred}
        print(f"     {mname}: done")
    return pd.DataFrame(rows), best


def train_classification(df, n, thr, X_tr, X_te):
    y = df[TARGET]
    y_tr, y_te = (y.iloc[:n] >= thr).astype(int), (y.iloc[n:] >= thr).astype(int)
    print(f"  class balance (train): {y_tr.value_counts().to_dict()} (threshold = median {thr:.2f} kWh)")
    r1, best = run_clf_experiment("Median split (balanced)", y_tr, y_te, X_tr, X_te)
    t2 = y.iloc[:n].quantile(0.8)
    r2, _ = run_clf_experiment("Top 20% (imbalanced)", (y.iloc[:n] >= t2).astype(int), (y.iloc[n:] >= t2).astype(int),
                               X_tr, X_te, names=["Logistic Regression", "Random Forest", "LightGBM", "XGBoost"])
    pd.concat([r1, r2]).sort_values(["Scenario", "F1"], ascending=[True, False]).to_csv(OUT / "classification_results.csv", index=False)
    joblib.dump(best["pipe"], MODELS / "classification_best.joblib")
    json.dump({"best_model": best["model"], "best_sampler": best["sampler"], "threshold": thr, "decision_threshold": 0.5,
               "features": FEATURES, "numeric": NUM, "categorical": CAT,
               "test_metrics": clf_metrics(y_te, best["pred"], best["prob"])},
              open(MODELS / "classification_metadata.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_te, best["pred"], display_labels=["Normal", "High"], ax=ax[0], colorbar=False)
    ax[0].set_title(f"{best['model']} + {best['sampler']}")
    fpr, tpr, _ = roc_curve(y_te, best["prob"]); ax[1].plot(fpr, tpr); ax[1].plot([0, 1], [0, 1], "r--"); ax[1].set(title="ROC curve")
    plt.tight_layout(); plt.savefig(OUT / "classification_diagnostics.png", dpi=140); plt.close()
    imp = importance(best["pipe"], X_te, y_te, "roc_auc")
    imp.to_csv(OUT / "classification_feature_importance.csv", index=False)
    plot_importance(imp, f"Classification feature importance ({best['model']})", OUT / "classification_feature_importance.png")
    print(f"  best classifier: {best['model']} + {best['sampler']} (F1 {best['F1']:.3f})")


def explain(kind, df, n, thr, rows=300):
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    pipe = joblib.load(MODELS / f"{kind}_best.joblib"); prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    X = df[FEATURES].iloc[n:].sample(rows, random_state=SEED); Xt = prep.transform(X)
    names = list(prep.get_feature_names_out())
    if hasattr(model, "feature_importances_"):
        ex = shap.TreeExplainer(model)
        try:
            sv = ex.shap_values(Xt, check_additivity=False, approximate=True)
        except TypeError:
            sv = ex.shap_values(Xt, check_additivity=False)
    elif hasattr(model, "coef_"):
        sv = shap.LinearExplainer(model, shap.sample(Xt, 200, random_state=0)).shap_values(Xt)
    else:
        f = model.predict_proba if kind == "classification" else model.predict
        sv = shap.KernelExplainer(f, shap.sample(Xt, 50, random_state=0)).shap_values(Xt[:100], nsamples=100); Xt = Xt[:100]
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv); sv = sv[:, :, 1] if sv.ndim == 3 else sv
    for typ, tag in [(None, "summary"), ("bar", "bar")]:
        plt.figure(); shap.summary_plot(sv, Xt, feature_names=names, plot_type=typ, show=False, max_display=20)
        plt.tight_layout(); plt.savefig(EXPL / f"{kind}_shap_{tag}.png", dpi=140, bbox_inches="tight"); plt.close()
    imp = pd.Series(np.abs(sv).mean(0), index=names); grouped = {}
    for k, v in imp.items():
        base = next((c for c in CAT if k.startswith(c + "_")), k); grouped[base] = grouped.get(base, 0) + v
    g = pd.Series(grouped).sort_values(ascending=False); g.rename("mean_abs_shap").to_csv(EXPL / f"{kind}_shap_grouped.csv")
    plt.figure(figsize=(8, 6)); g.head(15).iloc[::-1].plot.barh(color="darkcyan"); plt.title(f"{kind}: mean |SHAP| (grouped)")
    plt.tight_layout(); plt.savefig(EXPL / f"{kind}_shap_grouped.png", dpi=140); plt.close()
    full = prep.transform(df[FEATURES].iloc[:n]); full = full[np.random.default_rng(0).choice(len(full), 5000, replace=False)]
    if kind == "classification":
        lime = LimeTabularExplainer(full, feature_names=names, class_names=["Normal", "High"], mode="classification", random_state=SEED)
        fn = model.predict_proba; p = fn(Xt)[:, 1]; picks = {"high_demand": int(np.argmax(p)), "normal_demand": int(np.argmin(p))}
    else:
        lime = LimeTabularExplainer(full, feature_names=names, mode="regression", random_state=SEED)
        fn = model.predict; p = fn(Xt); picks = {"highest": int(np.argmax(p)), "lowest": int(np.argmin(p)), "median": int(np.argsort(p)[len(p) // 2])}
    for label, i in picks.items():
        lime.explain_instance(Xt[i], fn, num_features=12, num_samples=1000).save_to_file(str(EXPL / f"{kind}_lime_{label}.html"))
    print(f"  {kind}: SHAP/LIME saved. Top drivers: {list(g.index[:3])}")


def forecast(df, test_days=28, horizon=30):
    daily = df.set_index("StartDatetime")[TARGET].resample("D").sum().replace(0, np.nan).interpolate().dropna()
    lags = [1, 2, 3, 7, 14]

    def row(h, d):
        r = {f"lag_{l}": h[-l] for l in lags}
        r.update(roll_7=float(np.mean(h[-7:])), roll_28=float(np.mean(h[-28:])), dow=d.dayofweek, month=d.month)
        return r

    def sup(s):
        v = s.values.tolist(); X = pd.DataFrame([row(v[:i], s.index[i]) for i in range(28, len(s))]); return X, np.array(v[28:])

    def rec(m, s, k):
        h, d, out = s.values.tolist(), s.index[-1], {}
        for _ in range(k):
            d = d + pd.Timedelta(days=1); p = max(float(m.predict(pd.DataFrame([row(h, d)]))[0]), 0); out[d] = p; h.append(p)
        return pd.Series(out)

    tr, te = daily.iloc[:-test_days], daily.iloc[-test_days:]
    X, y = sup(tr); m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED).fit(X, y)
    pred = rec(m, tr, test_days)
    naive = pd.Series([tr[tr.index.dayofweek == d.dayofweek].iloc[-4:].mean() for d in te.index], index=te.index)
    res = pd.DataFrame([{"Model": "Seasonal naive", **reg_metrics(te, naive)}, {"Model": "HistGradientBoosting", **reg_metrics(te, pred)}])
    res.to_csv(OUT / "forecast_metrics.csv", index=False)
    X, y = sup(daily); fm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED).fit(X, y)
    fut = rec(fm, daily, horizon)
    pd.concat([daily.rename("demand").to_frame().assign(kind="actual"), fut.rename("demand").to_frame().assign(kind="forecast")]
              ).rename_axis("date").to_csv(OUT / "forecast.csv")
    print(f"  forecast saved. Backtest MAPE: naive {np.mean(np.abs((te - naive) / te)):.1%} | model {np.mean(np.abs((te - pred) / te)):.1%}")


if __name__ == "__main__":
    print("Building features ...")
    df, n, thr = build_model_frame()
    X_tr, X_te = df[FEATURES].iloc[:n], df[FEATURES].iloc[n:]
    print(f"  {len(df):,} sessions | train {n:,} | test {len(df) - n:,} | high-demand threshold {thr:.2f} kWh")
    print("Regression"); train_regression(df, n, X_tr, X_te)
    print("Classification"); train_classification(df, n, thr, X_tr, X_te)
    print("Forecast"); forecast(df)
    if not ARGS.skip_explain:
        print("Explainability")
        for kind in ("regression", "classification"):
            try:
                explain(kind, df, n, thr)
            except Exception as ex:
                print(f"  {kind} explainability skipped: {ex}")
    print("Done.")
