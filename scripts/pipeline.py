"""Repeatable preparation + modelling pipeline (scripts/pipeline.py).
Run from repo root: python scripts/pipeline.py   -> prints results, writes results/*.json and figures."""
import json, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans
from xgboost import XGBRegressor

SEED, DATA, OUT = 42, os.environ.get("DATA", "data/wheat_climate_merged.csv"), "results"
os.makedirs(OUT, exist_ok=True)
NUM = ["season","temp_mean_c","rain_total_mm","soil_moist_l1","soil_moist_l2","temp_marapr_c"]
CLIM = NUM[1:]
TRAIN_END, VAL_END = 2010, 2015          # train <=2010, validation 2011-2015, test 2016-2024 (locked)

def prepare(path):
    df = pd.read_csv(path, dtype={"district_code": str})
    log = {"rows_raw": len(df), "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum())}
    df = df[df.area_000ha >= 0.5].sort_values(["district","season"]).reset_index(drop=True)  # tiny-area rows unreliable
    log["rows_clean"] = len(df)
    return df, log             # production is NOT a feature: production = yield x area (leakage)

def split(df):
    return df.season <= TRAIN_END, (df.season > TRAIN_END) & (df.season <= VAL_END), df.season > VAL_END

def make_pre(scale):
    return ColumnTransformer([("num", StandardScaler() if scale else "passthrough", NUM),
                              ("prov", OneHotEncoder(handle_unknown="ignore"), ["province"])])

def models(xgb_params=None):
    xp = dict(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8)
    xp.update(xgb_params or {})
    return {"Mean baseline": None,
            "Linear Regression": Pipeline([("p", make_pre(True)), ("m", LinearRegression())]),
            "Random Forest": Pipeline([("p", make_pre(False)), ("m", RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1))]),
            "XGBoost": Pipeline([("p", make_pre(False)), ("m", XGBRegressor(random_state=SEED, n_jobs=-1, **xp))])}

def sc(y, p):
    return {"R2": r2_score(y,p), "RMSE": mean_squared_error(y,p)**.5, "MAE": mean_absolute_error(y,p)}

if __name__ == "__main__":
    df, log = prepare(DATA); y = df.yield_t_per_ha
    tr, va, te = split(df); log.update(n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()))
    X = df[NUM + ["province"]]
    # --- validation-based tuning for XGBoost (test untouched) ---
    grid, best, best_rmse = [], None, 9
    for md in (3,4,6):
        for lr in (0.03,0.05,0.1):
            for ne in (200,300,500):
                m = models(dict(max_depth=md, learning_rate=lr, n_estimators=ne))["XGBoost"].fit(X[tr], y[tr])
                r = sc(y[va], m.predict(X[va]))["RMSE"]; grid.append((md,lr,ne,r))
                if r < best_rmse: best_rmse, best = r, dict(max_depth=md, learning_rate=lr, n_estimators=ne)
    log["xgb_best_on_val"] = best; log["xgb_val_rmse"] = best_rmse
    # --- validation scores for all, then refit on train+val and score test once ---
    val, test, preds = {}, {}, {}
    trva = tr | va
    for name, m in models(best).items():
        if m is None:
            val[name] = sc(y[va], np.full(va.sum(), y[tr].mean())); preds[name] = np.full(te.sum(), y[trva].mean())
        else:
            val[name] = sc(y[va], m.fit(X[tr], y[tr]).predict(X[va]))
            preds[name] = m.fit(X[trva], y[trva]).predict(X[te])
        test[name] = sc(y[te], preds[name])
    # --- error analysis ---
    t = df[te].copy()
    for n in preds: t[n] = preds[n]
    t["err_x"] = t["XGBoost"] - t.yield_t_per_ha; t["err_l"] = t["Linear Regression"] - t.yield_t_per_ha
    byprov = t.groupby("province").apply(lambda g: pd.Series({"n": len(g), "XGB_RMSE": (g.err_x**2).mean()**.5, "LR_RMSE": (g.err_l**2).mean()**.5, "XGB_bias": g.err_x.mean(), "mean_yield": g.yield_t_per_ha.mean()}))
    byyear = t.groupby("season")[["yield_t_per_ha","XGBoost","Linear Regression"]].mean()
    hi = t.yield_t_per_ha >= 3
    log["bias_high_yield_rows"] = {"n": int(hi.sum()), "XGB_bias": float(t.err_x[hi].mean()), "LR_bias": float(t.err_l[hi].mean())}
    log["bias_low_yield_rows"] = {"n": int((~hi).sum()), "XGB_bias": float(t.err_x[~hi].mean())}
    log["within_0.5"] = {n: float(((t[n]-t.yield_t_per_ha).abs()<=.5).mean()*100) for n in ["Linear Regression","Random Forest","XGBoost"]}
    worst = t.reindex(t.err_x.abs().sort_values(ascending=False).index).head(5)[["district","fy","yield_t_per_ha","XGBoost"]]
    # timing
    import time; tm = {}
    for name, m in models(best).items():
        if m is not None:
            s = time.time(); m.fit(X[trva], y[trva]); tm[name] = time.time()-s
    log["train_seconds"] = tm
    # figures
    plt.figure(figsize=(5.5,5)); plt.scatter(t.yield_t_per_ha, t.XGBoost, s=8, alpha=.35, color="#1F4D3A")
    lim=[0,max(t.yield_t_per_ha.max(),t.XGBoost.max())+.2]; plt.plot(lim,lim,"--",color="#E0A030")
    plt.xlabel("Actual yield (t/ha)"); plt.ylabel("Predicted yield (t/ha)"); plt.title("XGBoost, test years 2016-2024"); plt.tight_layout(); plt.savefig(f"{OUT}/pred_vs_actual.png", dpi=150); plt.close()
    plt.figure(figsize=(5.5,5)); plt.scatter(t.yield_t_per_ha, t.err_x, s=8, alpha=.35, color="#4C9A6A"); plt.axhline(0,color="k",lw=1)
    plt.xlabel("Actual yield (t/ha)"); plt.ylabel("Residual: predicted - actual"); plt.title("XGBoost residuals vs actual yield"); plt.tight_layout(); plt.savefig(f"{OUT}/residuals.png", dpi=150); plt.close()
    json.dump({"log": log, "val": val, "test": test}, open(f"{OUT}/metrics.json","w"), indent=1)
    print(json.dumps(log, indent=1)); print(pd.DataFrame(val).T.round(3)); print(pd.DataFrame(test).T.round(3))
    print(byprov.round(3)); print(byyear.round(3)); print(worst.round(2))
