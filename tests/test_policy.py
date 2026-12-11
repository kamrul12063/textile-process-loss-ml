import pandas as pd
import pytest

from process_loss.policy import grey_kg, parse, policy


@pytest.mark.parametrize("colour,group", [
    ("JET BLACK A996", "Black"), ("09-090", "Black"), ("CAVIAR 19-4006 TCX", "Black"),
    ("PUMA WHITE", "White"), ("CLOUD DANCER 11-4201 TCX", "White"), ("10-100", "White"),
    ("BLACK IRIS 19-3921 TCX", "Colour"), ("WHITE CAP GREY", "Colour"), ("NAVY 400", "Colour"),
    ("GREY MELANGE BS000089", "Grey Mel"), ("NAVY/WHITE Y/D STRIPE", "Y/D"),
    ("JET BLACK W/ FROST GREY", "Black"),
])
def test_colour_group(colour, group):
    assert parse(colour, "S/J", "100% COTTON", "SOLID", "OPEN")[1] == group


@pytest.mark.parametrize("fibre,family,yarn,source", [
    ("100% ORGANIC COMBED COTTON", "COTTON", "Combed", "Organic"),
    ("95% COTTON 5% ELASTANE", "COTTON+ELASTANE", "Card", "Normal"),
    ("60% COTTON 40% POLYESTER", "CVC", "Card", "Normal"),
    ("35% COTTON 65% POLYESTER", "PC", "Card", "Normal"),
    ("100% RECYCLED POLYESTER", "POLYESTER", "Card", "Recycled"),
    ("95% VISCOSE 5% ELASTANE", "VISCOSE BLEND", "Card", "Normal"),
])
def test_fibre(fibre, family, yarn, source):
    f, _, y, s, _ = parse("NAVY", "S/J", fibre, "SOLID", "OPEN")
    assert (f, y, s) == (family, yarn, source)


def test_policy_rules():
    assert policy("COTTON", "Black", "Combed", "Organic", "SOLID,ENZYME", "OPEN", "Body", 1800) == (8, 0)
    assert policy("COTTON", "Colour", "Card", "Normal", "SOLID", "OPEN", "Body", 6000) == (9, 0)        # big-order discount
    assert policy("COTTON", "Colour", "Card", "Normal", "SOLID,BRUSHING", "OPEN", "Body", 6000) == (16, 0)  # no discount
    assert policy("COTTON", "Colour", "Card", "Normal", "SOLID", "OPEN", "Body", 200) == (11, 15)      # small order kg
    assert policy("COTTON+ELASTANE", "Colour", "Card", "Normal", "SOLID", "TUBE", "Rib/Collar", 120) == (13, 4)
    assert policy("POLYESTER", "Grey Mel", "Card", "Normal", "SOLID", "OPEN", "Body", 800) == (None, None)


def test_grey_kg():
    assert round(grey_kg(1800, 8, 0)) == 1957
    assert round(grey_kg(120, 13, 4)) == 142


def test_predict_end_to_end():
    from predict import predict
    orders = pd.DataFrame([dict(colour="JET BLACK A996", fabric_type="S/J", fiber_cons="100% ORGANIC COMBED COTTON",
                                process_type="SOLID,ENZYME", finish_type="OPEN", finish_qty_kg=1800)])
    r = predict(orders).iloc[0]
    assert r.policy_pl == 8 and r.grey_kg == 1957 and abs(r.ml_pl - 8) <= 1
