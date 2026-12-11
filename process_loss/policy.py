"""Process loss policy (illustrative chart + rules) and a parser for messy ERP order text."""
import re

# route: (White card, White combed, Grey melange, Colour card, Colour combed, Black card, Black combed, Yarn-dyed)
CHART = {
    "COTTON | ENZYME":                  (11, 10, 9, 11, 10, 8, 7, 11),
    "COTTON | ENZYME+SINGEING":         (13, 12, 10, 13, 12, 9, 8, 12),
    "COTTON | ENZYME+SUEDING":          (14, 13, 12, 14, 13, 11, 10, 14),
    "COTTON | BRUSHING":                (16, 15, 13, 16, 15, 12, 11, 15),
    "COTTON | TUBE":                    (8, 7, 6, 8, 7, 6, 5, 10),
    "COTTON+ELASTANE | ENZYME":         (13, 12, 11, 13, 12, 10, 9, 13),
    "COTTON+ELASTANE | ENZYME+SUEDING": (16, 15, 14, 15, 14, 12, 11, 16),
    "COTTON+ELASTANE | BRUSHING":       (18, 17, 16, 17, 16, 13, 12, 17),
    "CVC | ENZYME":                     (8, 7, 3, 8, 7, 6, 5, 10),
    "CVC | BRUSHING":                   (14, 13, 11, 13, 12, 12, 11, 15),
    "PC | ENZYME":                      (7, 6, 3, 7, 6, 5, 4, 10),
    "POLYESTER | HEAT-SET":             (7, 6, None, 7, 6, 5, 4, 9),
    "VISCOSE BLEND | HEAT-SET":         (8, 7, None, 8, 7, 6, 5, 13),
}
COL = {"White": (0, 1), "Grey Mel": (2, 2), "Colour": (3, 4), "Black": (5, 6), "Y/D": (7, 7)}
FAMILIES = ["COTTON", "COTTON+ELASTANE", "CVC", "PC", "POLYESTER", "VISCOSE BLEND"]
GROUPS = list(COL)
PROCESS_FLAGS = ["SUEDING", "BRUSHING", "SINGEING", "ENZYME", "PRINT", "AOP"]


def route(family, process, finish):
    p = str(process).upper()
    if finish == "TUBE" and family == "COTTON":
        return "COTTON | TUBE"
    if family in ("COTTON", "COTTON+ELASTANE"):
        if "BRUSHING" in p:
            return f"{family} | BRUSHING"
        if "SUEDING" in p:
            return f"{family} | ENZYME+SUEDING"
        if "SINGEING" in p and family == "COTTON":
            return "COTTON | ENZYME+SINGEING"
        return f"{family} | ENZYME"
    if family == "CVC":
        return "CVC | BRUSHING" if "BRUSHING" in p else "CVC | ENZYME"
    return {"PC": "PC | ENZYME", "POLYESTER": "POLYESTER | HEAT-SET",
            "VISCOSE BLEND": "VISCOSE BLEND | HEAT-SET"}.get(family)


def policy(family, colour_group, yarn, source, process, finish, part, qty):
    """Return (process loss %, extra kg). Process loss is None when the chart has no value."""
    r = route(family, process, finish)
    if r is None:
        return None, None
    v = CHART[r][COL[colour_group][0 if yarn == "Card" else 1]]
    if v is None:
        return None, None
    pl = v
    if part == "Body" and colour_group != "Y/D" and source != "Recycled" and "BRUSHING" not in str(process).upper():
        pl -= 3 if qty > 7000 else 2 if qty > 5000 else 1 if qty > 3000 else 0
    pl += {"Organic": 1, "Recycled": 2}.get(source, 0)
    if part == "Rib/Collar" or finish == "TUBE":
        kg = 4 if qty <= 250 else 0
    else:
        kg = 15 if qty <= 250 else 10 if qty <= 500 else 0
    return pl, kg


def grey_kg(finish_qty, pl, extra_kg):
    """Grey fabric to book: finish / (1 - PL) + extra kg."""
    return finish_qty / (1 - pl / 100) + extra_kg


def parse(colour, fabric_type, fiber_cons, process_type, finish_type):
    """Messy ERP text -> (family, colour_group, yarn, source, part)."""
    f, c, p = str(fiber_cons).upper(), str(colour).upper(), str(process_type).upper()
    has = lambda *w: any(x in f for x in w)
    if has("VISCOSE", "MODAL", "TENCEL"):
        fam = "VISCOSE BLEND"
    elif has("POLYESTER") and has("COTTON"):
        cot = sum(float(m) for m, w in re.findall(r"(\d+)%\s*([A-Z ]+)", f) if "COTTON" in w)
        fam = "CVC" if cot >= 50 else "PC"
    elif has("POLYESTER"):
        fam = "POLYESTER"
    else:
        fam = "COTTON+ELASTANE" if has("ELASTANE", "LYCRA", "SPANDEX") else "COTTON"
    yarn = "Combed" if has("COMBED", "COMPACT") else "Card"
    src = "Recycled" if has("RECYCL") else "Organic" if has("ORGANIC") else "Normal"
    if "YARN DYE" in p or re.search(r"Y/D|\bYD\b", c):
        grp = "Y/D"
    elif re.search(r"MELANGE|MARL|HEATHER", c):
        grp = "Grey Mel"
    else:
        ground = re.split(r"\s+W/\s*|\s+WITH\s+", c)[0]  # "JET BLACK W/ FROST GREY" -> ground colour
        black = re.search(r"BLACK|CAVIAR|^09-\d{3}", ground) and not re.search(r"BLACK IRIS", ground)
        white = re.search(r"WHITE|CLOUD DANCER|^1[01]-\d{3}\b", ground) and not re.search(r"WHITE CAP", ground)
        grp = "Black" if black and not white else "White" if white and not black else "Colour"
    part = "Rib/Collar" if ("RIB" in str(fabric_type).upper() and str(finish_type).upper() == "TUBE") else "Body"
    return fam, grp, yarn, src, part
