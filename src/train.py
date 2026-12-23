"""Clean data, engineer features, run statistics, train and save all results."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from imblearn.over_sampling import ADASYN, SMOTE, RandomOverSampler
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, Ridge, LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from extras import forecast_all, invalid_rules, quality, tune, vif

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_clean():
    df = pd.read_csv(ROOT / "dataset" / "raw" / "ChargingRecords.csv").drop_duplicates()
    for col in ("StartDatetime", "EndDatetime"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df = df.dropna(subset=["StartDatetime", "EndDatetime", "Demand"])
    df = df[(df.Demand >= 0) & (df.EndDatetime >= df.StartDatetime)]
    for mask in invalid_rules(df).values():
        df = df[~mask.reindex(df.index)]
    return df.sort_values("StartDatetime").reset_index(drop=True)


def add_history(df, key):
    """Mean demand and count of this key's sessions that ended before the start."""
    done = df[[key, "EndDatetime", "Demand"]].sort_values("EndDatetime")
    group = done.groupby(key).Demand
    done[f"{key}_count"] = group.cumcount() + 1
    done[f"{key}_mean"] = group.cumsum() / done[f"{key}_count"]
    done[f"{key}_prev"] = done.Demand
    done[f"{key}_end"] = done.EndDatetime
    return pd.merge_asof(df, done.drop(columns="Demand"), by=key,
                         left_on="StartDatetime", right_on="EndDatetime",
                         suffixes=("", "_past"), allow_exact_matches=False
                         ).drop(columns="EndDatetime_past")


def engineer(df):
    for key in ("UserID", "ChargerID", "Location", "ChargerCompany"):
        df = add_history(df, key)
    start = df.StartDatetime
    df["gap_hours"] = (start - df.ChargerID_end).dt.total_seconds() / 3600
    df["quarter"] = start.dt.quarter
    df["month_start"] = start.dt.is_month_start.astype(int)
    df["month_end"] = start.dt.is_month_end.astype(int)
    df["hour"] = start.dt.hour
    df["dayofweek"] = start.dt.day_of_week
    df["day"] = start.dt.day
    df["month"] = start.dt.month
    df["weekend"] = (df.dayofweek >= 5).astype(int)
    df["peak_hour"] = (df.hour.between(7, 10) | df.hour.between(17, 22)).astype(int)
    df["daypart"] = pd.cut(df.hour, [-1, 5, 11, 17, 23],
                           labels=["Night", "Morning", "Afternoon", "Evening"]).astype(str)
    return df


def statistics(df, threshold):
    rows = []
    for col in ("ChargerType", "ChargerCompany", "weekend"):
        a, b = (g.Demand.to_numpy() for _, g in df.groupby(col))
        welch = stats.ttest_ind(a, b, equal_var=False)
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append(("Two-sample (Welch t)", col, welch.statistic, welch.pvalue,
                     "Cohen's d", (a.mean() - b.mean()) / pooled))
        mw = stats.mannwhitneyu(a, b)
        rows.append(("Mann-Whitney U", col, mw.statistic, mw.pvalue,
                     "rank-biserial", 2 * mw.statistic / (len(a) * len(b)) - 1))
    for col in ("Location", "daypart", "dayofweek", "month"):
        groups = [g.Demand.to_numpy() for _, g in df.groupby(col)]
        f, p = stats.f_oneway(*groups)
        between = sum(len(g) * (g.mean() - df.Demand.mean()) ** 2 for g in groups)
        total = ((df.Demand - df.Demand.mean()) ** 2).sum()
        rows.append(("One-way ANOVA", col, f, p, "eta squared", between / total))
        h, p = stats.kruskal(*groups)
        rows.append(("Kruskal-Wallis", col, h, p, "epsilon squared",
                     (h - len(groups) + 1) / (len(df) - len(groups))))
    high = df.Demand >= threshold
    for col in ("Location", "ChargerType", "ChargerCompany", "weekend", "daypart"):
        table = pd.crosstab(df[col], high)
        chi, p, _, _ = stats.chi2_contingency(table, correction=False)
        rows.append(("Chi-square", col, chi, p, "Cramer's V",
                     np.sqrt(chi / (len(df) * (min(table.shape) - 1)))))
    return pd.DataFrame(rows, columns=["test", "factor", "statistic", "p_value",
                                       "effect", "effect_size"])


def reg_scores(y, pred):
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse,
            "RMSE": mse ** 0.5, "R2": r2_score(y, pred)}


def cls_scores(model, x, y):
    pred = model.predict(x)
    score = (model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba")
             else model.decision_function(x))
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred),
            "Recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC_AUC": roc_auc_score(y, score)}


def main():
    df = engineer(load_clean())
    n = len(df)
    i, j = int(n * 0.7), int(n * 0.8)
    threshold = df.Demand[:i].median()
    base = ["ChargerCompany", "ChargerType", "hour", "dayofweek", "day", "month",
            "weekend", "peak_hour"] + [f"{k}_{s}" for k in ("UserID", "ChargerID", "Location")
                          for s in ("count", "mean")]
    base += ["ChargerID_prev", "ChargerCompany_mean", "ChargerCompany_count",
             "gap_hours", "quarter", "month_start", "month_end"]
    x = pd.get_dummies(df[base + ["Location"]], columns=["Location"], dtype=int)
    x.columns = x.columns.str.replace(" ", "_")
    fill = df.Demand[:i].mean()
    x = x.fillna({c: fill if c.endswith(("mean", "prev")) else -1 if c == "gap_hours" else 0 for c in x.columns})

    # Remove IQR outliers, with limits learned from the training rows only
    keep = pd.Series(True, index=df.index)
    for col in ("Demand", "Duration"):
        q1, q3 = df[col][:i].quantile([0.25, 0.75])
        keep &= df[col] <= q3 + 1.5 * (q3 - q1)
    full, full_x, full_i, full_j = df, x, i, j
    i, j = int(keep[:i].sum()), int(keep[:j].sum())
    df, x = df[keep].reset_index(drop=True), x[keep].reset_index(drop=True)
    n, threshold = len(df), df.Demand[:i].median()
    impact = []
    for name, xt, yt, xv, yv in (
            ("Outliers kept, scored on all sessions", full_x[:full_i], full.Demand[:full_i],
             full_x[full_i:full_j], full.Demand[full_i:full_j]),
            ("Outliers removed, scored without them", x[:i], df.Demand[:i], x[i:j], df.Demand[i:j]),
            ("Outliers removed, scored on all sessions", x[:i], df.Demand[:i],
             full_x[full_i:full_j], full.Demand[full_i:full_j])):
        model = LGBMRegressor(n_estimators=300, learning_rate=0.03, verbose=-1).fit(xt, yt)
        impact.append({"case": name, **reg_scores(yv, model.predict(xv))})
    y, high = df.Demand, (df.Demand >= threshold).astype(int)

    regressors = {
        "Baseline (mean)": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(0.01, max_iter=5000)),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=SEED),
        "Random Forest": RandomForestRegressor(150, min_samples_leaf=10, n_jobs=-1,
                                               random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.03),
        "LightGBM": LGBMRegressor(n_estimators=300, learning_rate=0.03, verbose=-1)}
    classifiers = {
        "Logistic Regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED),
        "Random Forest": RandomForestClassifier(150, min_samples_leaf=10, n_jobs=-1,
                                                random_state=SEED),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(51)),
        "SVM": make_pipeline(StandardScaler(), SVC()),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.03),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.03, verbose=-1)}

    out, fitted = {}, {}
    for task, models, target in (("reg", regressors, y), ("cls", classifiers, high)):
        rows = {}
        if task == "reg":
            models["LightGBM tuned"] = tune(
                LGBMRegressor(verbose=-1), {"n_estimators": [150, 300, 500],
                "learning_rate": [0.01, 0.03, 0.05], "num_leaves": [15, 31, 63],
                "min_child_samples": [20, 80, 200]}, x[:j], target[:j],
                "neg_root_mean_squared_error", i)
        else:
            models["XGBoost tuned"] = tune(
                XGBClassifier(), {"n_estimators": [150, 300, 500], "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.03, 0.05], "min_child_weight": [1, 5, 20]},
                x[:j], target[:j], "roc_auc", i)
        for name, model in models.items():
            step = slice(0, i)
            if name == "SVM":  # kernel SVM scales poorly: most recent 8,000 rows
                step = slice(i - 8000, i)
            model.fit(x[step], target[step])
            for split, part in (("train", step), ("validation", slice(i, j))):
                scores = (reg_scores(target[part], model.predict(x[part]))
                          if task == "reg" else cls_scores(model, x[part], target[part]))
                rows[(name, split)] = scores
        out[task] = pd.DataFrame(rows).T.rename_axis(["model", "split"]).reset_index()
        fitted[task] = models

    balance = {}
    for name, sampler in (("None", None), ("Random Oversampling", RandomOverSampler(random_state=SEED)),
                          ("SMOTE", SMOTE(random_state=SEED)), ("ADASYN", ADASYN(random_state=SEED))):
        xs = StandardScaler().fit(x[:i])
        xt, yt = xs.transform(x[:i]), high[:i]
        if sampler:
            try:
                xt, yt = sampler.fit_resample(xt, yt)
            except ValueError:  # ADASYN: classes already balanced
                balance[name] = {}
                continue
        model = LogisticRegression(max_iter=2000).fit(xt, yt)
        balance[name] = cls_scores(model, xs.transform(x[i:j]), high[i:j])

    weighted = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    balance["Class weighting"] = cls_scores(weighted.fit(x[:i], high[:i]), x[i:j], high[i:j])

    chosen = {}
    for task, metric, lower in (("reg", "RMSE", True), ("cls", "ROC_AUC", False)):
        val = out[task].query("split == 'validation'").set_index("model")[metric]
        # tree models only, so SHAP and feature importance work
        boosted = val[[m for m in val.index if hasattr(fitted[task][m], "feature_importances_")]]  # explainable tree models
        chosen[task] = boosted.idxmin() if lower else boosted.idxmax()

    test = {"reg": reg_scores(y[j:], fitted["reg"][chosen["reg"]].predict(x[j:])),
            "cls": cls_scores(fitted["cls"][chosen["cls"]], x[j:], high[j:])}

    raw = pd.read_csv(ROOT / "dataset" / "raw" / "ChargingRecords.csv")
    joblib.dump({
        "data": df, "x": x, "train_end": i, "test_start": j, "threshold": threshold,
        "results": out, "test": test, "balance": pd.DataFrame(balance).T,
        "class_share": high[:i].value_counts(normalize=True),
        "models": {t: fitted[t][chosen[t]] for t in chosen}, "chosen": chosen,
        "stats": statistics(df, threshold), "forecast": forecast_all(full),
        "quality": quality(raw),
        "removed": pd.Series({"Exact duplicates": raw.duplicated().sum(), **{
            k: v.sum() for k, v in invalid_rules(raw.drop_duplicates()).items()},
            "IQR outliers (Demand or Duration)": int((~keep).sum()),
            "Total rows removed": len(raw) - n}, name="rows"),
        "outliers": pd.DataFrame(impact), "vif": vif(x[:i])}, ROOT / "models" / "artifacts.joblib", compress=3)
    for name in ("reg", "cls"):
        print(out[name].round(3).to_string(index=False))
    print(statistics(df, threshold).round(4).to_string(index=False))
    print(pd.DataFrame(balance).T.round(3), threshold, chosen, n)


if __name__ == "__main__":
    main()
