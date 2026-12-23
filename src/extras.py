"""Data quality, VIF, tuning and segment-level daily forecasting."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
from xgboost import XGBRegressor


def quality(raw):
    start = pd.to_datetime(raw.StartDatetime, errors="coerce")
    end = pd.to_datetime(raw.EndDatetime, errors="coerce")
    return pd.Series({
        "Rows": len(raw), "Missing values": raw.isna().sum().sum(),
        "Duplicate rows": raw.duplicated().sum(),
        "Invalid timestamps": (start.isna() | end.isna()).sum(),
        "End before start": (end < start).sum(),
        "Negative duration": (raw.Duration < 0).sum(),
        "Negative demand": (raw.Demand < 0).sum()}, name="count")


def vif(x):
    corr = x.loc[:, x.std() > 0].corr()
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=corr.columns,
                     name="VIF").sort_values(ascending=False)


def tune(model, grid, x, y, scoring, train_end):
    """Try settings fitted on training rows and scored on the validation rows after them."""
    fold = PredefinedSplit(np.r_[np.full(train_end, -1), np.zeros(len(x) - train_end)])
    search = RandomizedSearchCV(model, grid, n_iter=8, scoring=scoring, cv=fold,
                                refit=False, random_state=42).fit(x, y)
    return model.set_params(**search.best_params_)


def lags(series):
    x = pd.DataFrame({f"DemandLag{k}": series.shift(k) for k in (1, 7, 14, 28)})
    for w in (7, 14, 30):
        x[f"RollingMean{w}"] = series.shift(1).rolling(w, min_periods=1).mean()
    for w in (7, 30):
        x[f"RollingStd{w}"] = series.shift(1).rolling(w, min_periods=2).std()
    x["dayofweek"], x["month"], x["day"] = (series.index.day_of_week,
                                           series.index.month, series.index.day)
    return x


def recursive(model, history, days):
    """Fit on history, then forecast day by day using earlier forecasts as lags."""
    model.fit(lags(history).iloc[30:], history.iloc[30:])
    series = history.copy()
    for date in pd.date_range(history.index[-1] + pd.Timedelta("1D"), periods=days):
        series.loc[date] = np.nan
        series.loc[date] = max(0, model.predict(lags(series).iloc[[-1]])[0])
    return series.iloc[-days:]


class SeasonalNaive:
    def fit(self, x, y):
        return self

    def predict(self, x):
        return x.DemandLag7.to_numpy()


def forecast_all(df):
    makers = {
        "Seasonal naive": SeasonalNaive,
        "Random Forest": lambda: RandomForestRegressor(60, min_samples_leaf=3, random_state=42),
        "Gradient Boosting": lambda: GradientBoostingRegressor(random_state=42),
        "XGBoost": lambda: XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05),
        "LightGBM": lambda: LGBMRegressor(n_estimators=100, learning_rate=0.05, verbose=-1)}
    days = pd.date_range(df.StartDatetime.min().normalize(), df.StartDatetime.max().normalize())
    segments = {"All network": df}
    for col in ("Location", "ChargerCompany", "ChargerType"):
        segments.update({f"{col}: {k}": g for k, g in df.groupby(col)})
    out = {}
    for name, part in segments.items():
        daily = part.set_index("StartDatetime").Demand.resample("D").sum()
        daily = daily.reindex(days)
        missing = int(daily.isna().sum() + (daily == 0).sum())
        daily = daily.fillna(0)
        scores, errors = [], {}
        for label, make in makers.items():
            err = []
            for back in (90, 60, 30):  # rolling origins
                actual = daily.iloc[len(daily) - back:][:30]
                pred = recursive(make(), daily.iloc[:-back], 30)
                err.append(actual.to_numpy() - pred.to_numpy())
                split = "test" if back == 30 else "validation"
                for h in (7, 14, 30):
                    a, p = actual.to_numpy()[:h], pred.to_numpy()[:h]
                    e = np.abs(a - p)
                    scores.append((label, split, h, e.mean(), np.sqrt((e ** 2).mean()),
                                   200 * np.mean(e / np.maximum(a + p, 1e-9))))
            errors[label] = np.array(err[:2])
        table = pd.DataFrame(scores, columns=["model", "split", "horizon", "MAE", "RMSE", "sMAPE"])
        table = table.groupby(["model", "split", "horizon"], as_index=False).mean()
        best = table[(table.horizon == 30) & (table.split == "validation")].set_index("model").MAE.idxmin()
        table = table[(table.split == "validation") | (table.model == best)]
        future = recursive(makers[best](), daily, 30)
        low, high = np.quantile(errors[best], [0.1, 0.9], axis=0)
        out[name] = {"history": daily, "scores": table, "best": best, "missing": missing,
                     "future": pd.DataFrame({"Forecast": future, "Low": (future + low).clip(lower=0),
                                             "High": future + high})}
    return out


def invalid_rules(raw):
    """Boolean masks for records that cannot be physically right."""
    end, start = pd.to_datetime(raw.EndDatetime), pd.to_datetime(raw.StartDatetime)
    power = raw.Demand / (raw.Duration.where(raw.Duration > 0) / 60)
    return {"End before start": end < start,
            "Zero or negative duration but energy above 1": (raw.Duration <= 0) & (raw.Demand > 1),
            "Average power above 100 kW": power > 100}


def outlier_experiments(x, y, i, j):
    """Compare outlier treatments on validation; only training rows are changed."""
    q1, q3 = y[:i].quantile([0.25, 0.75])
    fence, cap = q3 + 1.5 * (q3 - q1), y[:i].quantile(0.99)
    keep = y[:i] <= fence
    runs = {"Keep all": (x[:i], y[:i]), "Cap at 99th percentile": (x[:i], y[:i].clip(upper=cap)),
            "Remove IQR outliers": (x[:i][keep], y[:i][keep]),
            "Log target": (x[:i], np.log1p(y[:i]))}
    rows = []
    for name, (xt, yt) in runs.items():
        model = LGBMRegressor(n_estimators=300, learning_rate=0.03, verbose=-1).fit(xt, yt)
        pred = model.predict(x[i:j])
        if name == "Log target":
            pred = np.expm1(pred)
        err = y[i:j] - pred
        rows.append((name, err.abs().mean(), np.sqrt((err ** 2).mean()),
                     1 - (err ** 2).sum() / ((y[i:j] - y[i:j].mean()) ** 2).sum()))
    return pd.DataFrame(rows, columns=["treatment", "MAE", "RMSE", "R2"])
