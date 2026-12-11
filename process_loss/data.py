"""Synthetic booking data and the feature table used by the model."""
import numpy as np
import pandas as pd

from .policy import PROCESS_FLAGS, parse, policy

COLOURS = {
    "Black": ["COTTON BLACK", "JET BLACK A996", "09-090", "BLACK 001", "CAVIAR 19-4006 TCX", "PUMA BLACK"],
    "White": ["PUMA WHITE", "10-100", "OPTIC WHITE", "CLOUD DANCER 11-4201 TCX", "OFF WHITE 110", "BRIGHT WHITE 11-0601 TCX"],
    "Colour": ["NAVY 400", "BLACK IRIS 19-3921 TCX", "INTENSE RED", "SKY CAPTAIN 19-3922 TCX", "LOTUS", "WHITE CAP GREY",
               "OLIVE NIGHT", "PEONY 15-1816 TCX"],
    "Grey Mel": ["GREY MELANGE BS000089", "LT GREY MARL BC02", "MEDIUM GRAY HEATHER"],
    "Y/D": ["NAVY/WHITE Y/D STRIPE", "BLACK+WHITE YD STRIPE", "RED/NAVY Y/D CHECK"],
}
FIBRES = {
    "COTTON": ["100% COTTON", "100% ORGANIC COTTON", "100% COMBED COTTON BCI", "100% RECYCLED COTTON",
               "100% COMBED COMPACT COTTON ORGANIC"],
    "COTTON+ELASTANE": ["95% COTTON 5% ELASTANE", "95% ORGANIC COTTON 5% ELASTANE", "97% COMBED COTTON 3% ELASTANE"],
    "CVC": ["60% COTTON 40% POLYESTER", "80% COTTON 20% RECYCLED POLYESTER"],
    "PC": ["35% COTTON 65% POLYESTER"],
    "POLYESTER": ["100% POLYESTER", "100% RECYCLED POLYESTER"],
    "VISCOSE BLEND": ["95% VISCOSE 5% ELASTANE", "50% MODAL 50% POLYESTER"],
}
FABRICS = ["S/J", "L S/J", "1X1 RIB", "2X2 L RIB", "FLEECE", "FRENCH TERRY", "INTERLOCK", "PIQUE", "SLUB S/J"]
PROCS = ["SOLID", "SOLID,ENZYME", "SOLID,PLACEMENT PRINT", "AOP", "SOLID,SUEDING", "SOLID,BRUSHING",
         "SOLID,SINGEING,ENZYME", "SOLID,LABEL PRINT"]

RAW = ["colour", "fabric_type", "fiber_cons", "process_type", "finish_type", "finish_qty_kg"]
CAT = ["fabric_type", "family", "colour_group", "yarn", "source", "part"]
NUM = ["finish_qty_kg", "tube"] + ["proc_" + k.lower() for k in PROCESS_FLAGS]


def make_bookings(n=60_000, seed=42):
    """Synthetic orders with the policy process loss as target. No real factory data."""
    rng = np.random.default_rng(seed)
    fam = rng.choice(list(FIBRES), n, p=[.45, .3, .12, .04, .05, .04])
    grp = rng.choice(list(COLOURS), n, p=[.15, .16, .55, .06, .08])
    rows = []
    for f, g in zip(fam, grp):
        fab = rng.choice(FABRICS)
        tube = ("RIB" in fab and rng.random() < .8) or rng.random() < .1
        rows.append(dict(colour=rng.choice(COLOURS[g]), fabric_type=fab, fiber_cons=rng.choice(FIBRES[f]),
                         process_type="YARN DYE" if g == "Y/D" else rng.choice(PROCS),
                         finish_type="TUBE" if tube else "OPEN",
                         finish_qty_kg=int(np.clip(rng.lognormal(5.3, 1.4), 1, 30000))))
    df = features(pd.DataFrame(rows))
    pk = [policy(*a) for a in df[["family", "colour_group", "yarn", "source", "process_type", "finish_type", "part",
                                  "finish_qty_kg"]].itertuples(index=False)]
    df["policy_pl"] = [p for p, _ in pk]
    df["extra_kg"] = [k for _, k in pk]
    return df.dropna(subset=["policy_pl"]).reset_index(drop=True)


def features(df):
    """Add parsed fields and process flags to a table that has the RAW columns."""
    df = df.copy()
    df["finish_type"] = df["finish_type"].astype(str).str.upper()
    parsed = [parse(*r) for r in df[["colour", "fabric_type", "fiber_cons", "process_type", "finish_type"]].itertuples(index=False)]
    df[["family", "colour_group", "yarn", "source", "part"]] = pd.DataFrame(parsed, index=df.index)
    pt = df["process_type"].astype(str).str.upper()
    for k in PROCESS_FLAGS:
        df["proc_" + k.lower()] = pt.str.contains(k).astype(int)
    df["tube"] = (df["finish_type"] == "TUBE").astype(int)
    return df
