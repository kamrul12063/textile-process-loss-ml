"""Predict process loss and grey fabric for one order or a whole CSV.

One order:
    python predict.py --colour "JET BLACK A996" --fabric "S/J" --fibre "100% ORGANIC COMBED COTTON" \
                      --process "SOLID,ENZYME" --finish OPEN --qty 1800

Override what the parser reads from the text (optional):
    --colour-group White|Grey Mel|Colour|Black|Y/D   --yarn Card|Combed
    --source Normal|Organic|Recycled                 --part Body|Rib/Collar

Many orders (CSV with columns colour, fabric_type, fiber_cons, process_type, finish_type, finish_qty_kg):
    python predict.py --csv orders.csv --out predictions.csv
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

from process_loss.data import RAW, features
from process_loss.policy import grey_kg, policy

HERE = os.path.dirname(os.path.abspath(__file__))
OVERRIDES = {"colour_group": "colour_group", "yarn": "yarn", "source": "source", "part": "part"}


def load(path=os.path.join(HERE, "models", "process_loss_lgbm.joblib")):
    if not os.path.exists(path):
        sys.exit("No model found. Run: python train.py")
    return joblib.load(path)


def predict(orders: pd.DataFrame, bundle=None, overrides=None) -> pd.DataFrame:
    """orders: DataFrame with the RAW columns. Returns parsed fields, policy and ML process loss, grey kg."""
    bundle = bundle or load()
    df = features(orders[RAW])
    for k, v in (overrides or {}).items():
        if v:
            df[k] = v
    X = df[bundle["features"]].copy()
    for c, cats in bundle["categories"].items():
        X[c] = pd.Categorical(X[c].astype(str), categories=cats)
    df["ml_pl"] = np.round(bundle["model"].predict(X), 1)
    pk = [policy(*a) for a in df[["family", "colour_group", "yarn", "source", "process_type", "finish_type", "part",
                                  "finish_qty_kg"]].itertuples(index=False)]
    df["policy_pl"] = [p for p, _ in pk]
    df["extra_kg"] = [k if k is not None else 0 for _, k in pk]
    # official value = policy; the model is a cross-check (and a fallback when the chart has no value)
    df["final_pl"] = df["policy_pl"].where(df["policy_pl"].notna(), df["ml_pl"].round())
    df["grey_kg"] = [round(grey_kg(q, p, k)) for q, p, k in zip(df.finish_qty_kg, df.final_pl, df.extra_kg)]
    df["check"] = np.where(df["policy_pl"].isna(), "not in chart: ML value used",
                           np.where((df.ml_pl - df.policy_pl).abs() <= 1, "ML agrees", "ML differs: review"))
    return df[RAW + ["family", "colour_group", "yarn", "source", "part", "policy_pl", "ml_pl", "final_pl",
                     "extra_kg", "grey_kg", "check"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv"), ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--colour"), ap.add_argument("--fabric", default="S/J"), ap.add_argument("--fibre")
    ap.add_argument("--process", default="SOLID"), ap.add_argument("--finish", default="OPEN")
    ap.add_argument("--qty", type=float)
    ap.add_argument("--colour-group"), ap.add_argument("--yarn"), ap.add_argument("--source"), ap.add_argument("--part")
    a = ap.parse_args()
    ov = {"colour_group": a.colour_group, "yarn": a.yarn, "source": a.source, "part": a.part}

    if a.csv:
        res = predict(pd.read_csv(a.csv), overrides=ov)
        res.to_csv(a.out, index=False)
        print(res["check"].value_counts().to_string())
        print("saved", a.out)
        return
    if not (a.colour and a.fibre and a.qty):
        ap.error("give --colour, --fibre and --qty (or --csv)")
    order = pd.DataFrame([dict(colour=a.colour, fabric_type=a.fabric, fiber_cons=a.fibre, process_type=a.process,
                               finish_type=a.finish, finish_qty_kg=a.qty)])
    r = predict(order, overrides=ov).iloc[0]
    print(f"Parsed      : {r.family} | {r.colour_group} | {r.yarn} yarn | {r.source} | {r.part}")
    print(f"Policy PL   : {r.policy_pl if pd.notna(r.policy_pl) else 'not in chart'}%")
    print(f"ML PL       : {r.ml_pl}%  ({r.check})")
    print(f"Extra fabric: {r.extra_kg} kg")
    print(f"Grey to book: {r.grey_kg:,} kg for {r.finish_qty_kg:,.0f} kg finish")


if __name__ == "__main__":
    main()
