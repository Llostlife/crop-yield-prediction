"""Final evaluation for the CCP report. Run from the repo root:  python scripts/final_evaluation.py
Settings are chosen with expanding-window validation inside 1981-2015; 2016-2024 is only used for the final scores."""
import json, os, time, platform
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, xgboost as xgb, sklearn
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

SEED, OUT = 42, "results/final"
os.makedirs(OUT, exist_ok=True)
NUM = ["season", "temp_mean_c", "rain_total_mm", "soil_moist_l1", "soil_moist_l2", "temp_marapr_c"]
CLIM = NUM[1:]
# (last training season, first and last validation season); 2004-2008 have no records
FOLDS = [(1992, 1993, 1997), (1997, 1998, 2003), (2003, 2009, 2012), (2012, 2013, 2015)]

df = pd.read_csv("data/wheat_climate_merged.csv", dtype={"district_code": str})
df = df[df.area_000ha >= 0.5].sort_values(["district", "season"]).reset_index(drop=True)
y = df.yield_t_per_ha
prov = pd.get_dummies(df.province, prefix="prov", dtype=int)
FULL = pd.concat([df[NUM], prov], axis=1)

def scores(t, p):
    e = p - t
    return {"R2": float(1 - (e**2).sum() / ((t - t.mean())**2).sum()),
            "RMSE": float(np.sqrt((e**2).mean())), "MAE": float(e.abs().mean())}

def district_history(tr, te, n=5):
    """No machine learning: each district's average yield over its last n training seasons."""
    past = df[tr].sort_values("season").groupby("district").tail(n)
    avg = past.groupby("district").yield_t_per_ha.mean()
    return df[te].district.map(avg).fillna(y[tr].mean()).values

def history_feature(tr):
    """District's average yield over its previous (up to) five training seasons; uses no later data."""
    h = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("district"):
        for i, season in g.season.items():
            past = g[(g.season < season) & tr[g.index]].tail(5)
            if len(past):
                h[i] = past.yield_t_per_ha.mean()
    return h.fillna(y[tr].mean())

def xgb_model(p):
    return XGBRegressor(subsample=0.8, random_state=SEED, n_jobs=1, **p)

FIXED = dict(n_estimators=300, learning_rate=0.05, max_depth=4)   # dashboard settings
def make(name, p):
    return {"Linear Regression": lambda: LinearRegression(),
            "Random Forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
            "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=SEED),
            "XGBoost": lambda: xgb_model(p)}[name]()

def fit_predict(name, X, tr, te, p=FIXED):
    if name == "Mean baseline":
        return np.full(te.sum(), y[tr].mean())
    if name == "District history":
        return district_history(tr, te)
    if name.endswith("+ district history"):
        X = X.assign(district_hist=history_feature(tr))
        name = name.split(" + ")[0]
    return make(name, p).fit(X[tr], y[tr]).predict(X[te])

folds = [(df.season <= a, df.season.between(b, c)) for a, b, c in FOLDS]
def cv(name, X, p=FIXED):
    return [scores(y[va], pd.Series(fit_predict(name, X, tr, va, p), index=y[va].index)) for tr, va in folds]

# 1. XGBoost grid search
grid = []
for d in (3, 4, 6):
    for lr in (0.03, 0.05, 0.1):
        for n in (200, 300, 500):
            p = dict(max_depth=d, learning_rate=lr, n_estimators=n)
            r = [s["RMSE"] for s in cv("XGBoost", FULL, p)]
            grid.append({**p, "cv_rmse": float(np.mean(r)), "cv_std": float(np.std(r, ddof=1))})
grid.sort(key=lambda g: g["cv_rmse"])
fixed_row = next(g for g in grid if all(g[k] == v for k, v in FIXED.items()))

# 2. Cross-validation of all methods, then one scoring on 2016-2024 (fit on 1981-2015)
NAMES = ["Mean baseline", "District history", "Linear Regression", "Random Forest", "Gradient Boosting", "XGBoost",
         "XGBoost + district history", "Linear Regression + district history"]
FINAL = "Linear Regression + district history"   # lowest validation RMSE (checked below)
tr, te = df.season <= 2015, df.season >= 2016
cvres, test, preds = {}, {}, {}
for n in NAMES:
    f = cv(n, FULL)
    cvres[n] = {k: [float(np.mean([s[k] for s in f])), float(np.std([s[k] for s in f], ddof=1))] for k in ("R2", "RMSE", "MAE")}
    preds[n] = fit_predict(n, FULL, tr, te)
    test[n] = scores(y[te], pd.Series(preds[n], index=y[te].index))
    test[n]["within_0.5"] = float((np.abs(preds[n] - y[te]) <= 0.5).mean() * 100)

assert min(NAMES, key=lambda n: cvres[n]["RMSE"][0]) == FINAL

# 3. Bootstrap 95% intervals, resampling whole districts
t = df[te].reset_index(drop=True)
idx = [np.flatnonzero(t.district.values == d) for d in t.district.unique()]
rng = np.random.default_rng(SEED)
boots = [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))]) for _ in range(2000)]
yt = t.yield_t_per_ha.values
def stat(p, b, k):
    e = p[b] - yt[b]
    return np.abs(e).mean() if k == "MAE" else 1 - (e**2).sum() / ((yt[b] - yt[b].mean())**2).sum()
ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
for n in NAMES:
    for k in ("R2", "MAE"):
        test[n][k + "_ci"] = ci([stat(preds[n], b, k) for b in boots])
diff = {n: ci([stat(preds[n], b, "MAE") - stat(preds[FINAL], b, "MAE") for b in boots]) for n in NAMES if n != FINAL}
xgb_vs = {n: ci([stat(preds[n], b, "MAE") - stat(preds["XGBoost"], b, "MAE") for b in boots])
          for n in ["Linear Regression", "Random Forest", "Gradient Boosting", "District history"]}

# 4. What each group of inputs adds (XGBoost, same settings)
sets = {"Province only": prov, "Province + year": pd.concat([df[["season"]], prov], axis=1),
        "Province + climate (no year)": pd.concat([df[CLIM], prov], axis=1), "Province + year + climate (final)": FULL}
ablation = {}
for n, X in sets.items():
    p = fit_predict("XGBoost", X, tr, te)
    ablation[n] = {"cv_rmse": float(np.mean([s["RMSE"] for s in cv("XGBoost", X)])), **scores(y[te], pd.Series(p, index=y[te].index))}

def linear_steps(cols):
    def run(a, b):
        X = FULL.assign(district_hist=history_feature(a))[cols]
        return LinearRegression().fit(X[a], y[a]).predict(X[b])
    return {"cv_rmse": float(np.mean([scores(y[v], pd.Series(run(a, v), index=y[v].index))["RMSE"] for a, v in folds])),
            **scores(y[te], pd.Series(run(tr, te), index=y[te].index))}
P = list(prov.columns)
steps = {"District history + province": linear_steps(["district_hist"] + P),
         "+ year": linear_steps(["district_hist", "season"] + P),
         "+ climate (final)": linear_steps(["district_hist"] + NUM + P)}

# Coefficients and what-if response of the final model
XF = FULL.assign(district_hist=history_feature(tr))
lin = LinearRegression().fit(XF[tr], y[tr])
coef = {c: float(v) for c, v in zip(XF.columns, lin.coef_)}
response = {"+1C": coef["temp_mean_c"] + coef["temp_marapr_c"],
            "-20% rain (100 mm season)": -20 * coef["rain_total_mm"]}
# What the dashboard itself shows: walk the exported trees the same way docs/app.js does
M = json.load(open("docs/data/model.json"))
def dashboard(p, dt=0.0, rf=1.0):
    c = M["province_climate"][p]
    temp = round(c["temp_mean_c"][1], 1) + dt
    v = {"season": M["season_range"][1], "temp_mean_c": temp, "rain_total_mm": round(round(c["rain_total_mm"][1]) * rf),
         "soil_moist_l1": round(c["soil_moist_l1"][1] / 0.005) * 0.005}
    v["soil_moist_l2"] = c["soil_moist_l2"][1] + v["soil_moist_l1"] - c["soil_moist_l1"][1]
    v["temp_marapr_c"] = c["temp_marapr_c"][1] + temp - c["temp_mean_c"][1]
    row = [np.float32(v.get(f, 1 if f == "prov_" + p else 0)) for f in M["features"]]
    total = M["base_score"]
    for node in M["trees"]:
        while "v" not in node:
            node = node["y"] if row[node["f"]] < np.float32(node["t"]) else node["n"]
        total += node["v"]
    return float(total)
def normal(p):
    c = M["province_climate"][p]
    v = {"season": M["season_range"][1], **{k: c[k][1] for k in CLIM}}
    row = [np.float32(v.get(f, 1 if f == "prov_" + p else 0)) for f in M["features"]]
    total = M["base_score"]
    for node in M["trees"]:
        while "v" not in node:
            node = node["y"] if row[node["f"]] < np.float32(node["t"]) else node["n"]
        total += node["v"]
    return float(total)
dash = {}
for p in ["PUNJAB", "SINDH", "KHYBER PAKHTUNKHWA", "BALOCHISTAN"]:
    n = normal(p)
    dash[p] = {"normal": n, "+1C": dashboard(p, 1) - n, "+2C": dashboard(p, 2) - n,
               "-20% rain": dashboard(p, rf=.8) - n, "+20% rain": dashboard(p, rf=1.2) - n}

# 5. Error by group
px = preds[FINAL]
t["pred"], t["abs"], t["err"] = px, np.abs(px - yt), px - yt
overall = t["abs"].mean()
def groups(col):
    return {str(k): {"rows": len(g), "MAE": float(g["abs"].mean()), "ratio": float(g["abs"].mean() / overall),
                     "bias": float(g.err.mean()), "rel_error": float(g["abs"].mean() / g.yield_t_per_ha.mean() * 100)}
            for k, g in t.groupby(col, observed=True)}
mean_area = df[tr].groupby("district").area_000ha.mean()
t["size"] = pd.qcut(t.district.map(mean_area), 3, labels=["Small wheat area", "Medium", "Large wheat area"])
fair = {"province": groups("province"), "district_size": groups("size")}
hi = t.yield_t_per_ha >= 3
bias = {"high_n": int(hi.sum()), "high": float(t.err[hi].mean()), "low": float(t.err[~hi].mean())}

plt.figure(figsize=(4.6, 4.2)); plt.scatter(yt, px, s=8, alpha=.35, color="#1F4D3A")
plt.plot([0, 5], [0, 5], "--", color="#E0A030"); plt.xlabel("Actual yield (t/ha)"); plt.ylabel("Predicted yield (t/ha)")
plt.tight_layout(); plt.savefig(f"{OUT}/final_scatter.png", dpi=200); plt.close()

# 6. Explainability (exact TreeSHAP built into XGBoost) and compute cost
m = xgb_model(FIXED)
start = time.time(); m.fit(FULL[tr], y[tr]); train_s = time.time() - start
contrib = m.get_booster().predict(xgb.DMatrix(FULL[te]), pred_contribs=True)[:, :-1]
shap = pd.Series(np.abs(contrib).mean(0), index=FULL.columns)
shap = pd.concat([shap[NUM], pd.Series({"province": np.abs(contrib[:, 6:].sum(1)).mean()})]).sort_values()
labels = {"season": "Year", "temp_mean_c": "Season temperature", "temp_marapr_c": "Mar-Apr temperature",
          "rain_total_mm": "Season rainfall", "soil_moist_l1": "Soil moisture (top)",
          "soil_moist_l2": "Soil moisture (deeper)", "province": "Province"}
plt.figure(figsize=(6.2, 3.1)); plt.barh([labels[i] for i in shap.index], shap.values, color="#4C9A6A")
plt.xlabel("Average effect on a prediction (t/ha)"); plt.tight_layout(); plt.savefig(f"{OUT}/shap.png", dpi=200); plt.close()

yr = t.groupby("season")[["yield_t_per_ha", "pred"]].mean()
yr["District history"] = t.assign(h=preds["District history"]).groupby("season").h.mean()
plt.figure(figsize=(6.2, 3)); plt.plot(yr.index, yr.yield_t_per_ha, "-o", color="black", label="Actual")
plt.plot(yr.index, yr.pred, "-o", color="#4C9A6A", label="Final model")
plt.plot(yr.index, t.assign(x=preds["XGBoost"]).groupby("season").x.mean(), "-o", color="#8A8A8A", label="XGBoost (no history)")
plt.plot(yr.index, yr["District history"], "-o", color="#E0A030", label="District history")
plt.ylabel("Average yield (t/ha)"); plt.xlabel("Season (start year)"); plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/by_year.png", dpi=200); plt.close()

json.dump({"versions": {"python": platform.python_version(), "xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
           "grid_top": grid[:5], "grid_fixed": fixed_row, "grid_fixed_rank": grid.index(fixed_row) + 1,
           "cv": cvres, "test": test, "mae_minus_final_ci": diff, "ablation": ablation, "fairness": fair,
           "bias": bias, "xgb_minus_xgb_ci": xgb_vs, "steps": steps, "coef": coef,
           "final_response": response, "dashboard_what_if": dash, "overall_mae": float(overall), "shap": shap.to_dict(), "train_seconds": train_s},
          open(f"{OUT}/final_metrics.json", "w"), indent=1)
print(open(f"{OUT}/final_metrics.json").read())
