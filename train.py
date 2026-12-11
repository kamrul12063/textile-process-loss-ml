"""Train the process loss model on synthetic bookings and save it to models/.

    python train.py              # 60,000 synthetic orders
    python train.py --rows 100000
"""
import argparse
import json
import os

import joblib
import lightgbm as lgb
import numpy as np

from process_loss.data import CAT, NUM, make_bookings

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=60_000)
ap.add_argument("--out", default="models/process_loss_lgbm.joblib")
a = ap.parse_args()

df = make_bookings(a.rows)
X = df[CAT + NUM].copy()
cats = {c: sorted(X[c].astype(str).unique()) for c in CAT}
for c in CAT:
    X[c] = X[c].astype(str).astype("category").cat.set_categories(cats[c])
y = df["policy_pl"]
test = np.random.default_rng(7).random(len(df)) < .2

model = lgb.LGBMRegressor(objective="regression_l1", n_estimators=400, learning_rate=.08, num_leaves=63,
                          verbose=-1, random_state=42).fit(X[~test], y[~test])
e = model.predict(X[test]) - y[test]
metrics = {"rows_train": int((~test).sum()), "rows_test": int(test.sum()),
           "MAE": round(float(np.abs(e).mean()), 3),
           "exact_after_rounding": round(float((np.round(model.predict(X[test])) == y[test]).mean()), 4),
           "within_1pct": round(float((np.abs(e) <= 1).mean()), 4)}

os.makedirs(os.path.dirname(a.out), exist_ok=True)
joblib.dump({"model": model, "features": CAT + NUM, "categories": cats, "metrics": metrics}, a.out, compress=3)
json.dump(metrics, open(os.path.join(os.path.dirname(a.out), "metrics.json"), "w"), indent=2)
print(json.dumps(metrics, indent=2))
print("saved", a.out)
