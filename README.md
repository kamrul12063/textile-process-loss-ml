# Textile process loss: policy engine + ML 🧵📊

[![tests](https://github.com/kamrul12063/textile-process-loss-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/kamrul12063/textile-process-loss-ml/actions/workflows/tests.yml)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kamrul12063/textile-process-loss-ml/blob/main/notebooks/process_loss_ml.ipynb)

**Problem.** In knit dyeing, planners book grey fabric as `finish ÷ (1 − process loss %)`.
The process loss comes from a policy chart (fabric route × colour group × card/combed yarn) plus rules
for order size, organic/recycled yarn and small-order kilos. Pick the wrong value and the factory
over-books yarn or runs short of fabric.

**What this project does**
1. Turns the process loss policy into code (chart + rules)
2. Parses messy ERP text (colour names like `Jet Black A996`, `09-090`, `Cloud Dancer 11-4201 TCX`; fibre strings; process lists)
3. Audits every booking against the policy: OK / over-booked / under-booked, in kg
4. Trains LightGBM models that predict the correct process loss for a new order

## Results (synthetic data, 60,000 bookings)
| | Within 1% of policy | Exact (rounded) |
|---|---|---|
| **Model A**: parsed features | **97%** | **95%** |
| Model B: raw text only (TF-IDF) | 53% | 38% |
| Planners' bookings (simulated mistakes) | 76% | 40% |

**Lesson:** domain parsing (fibre family, colour group, finishing route) matters far more than model size.

## Predict process loss for an order
A trained model is included (`models/process_loss_lgbm.joblib`). Give the order details as they appear in the ERP:

```bash
pip install -r requirements.txt
python predict.py --colour "JET BLACK A996" --fabric "S/J" --fibre "100% ORGANIC COMBED COTTON" \
                  --process "SOLID,ENZYME" --finish OPEN --qty 1800
```
```
Parsed      : COTTON | Black | Combed yarn | Organic | Body
Policy PL   : 8%
ML PL       : 8.0%  (ML agrees)
Extra fabric: 0 kg
Grey to book: 1,957 kg for 1,800 kg finish
```

| Parameter | Example | Used for |
|---|---|---|
| `--colour` | `JET BLACK A996`, `09-090`, `NAVY 400` | colour group (White / Black / Colour / Grey Mel / Y/D) |
| `--fabric` | `S/J`, `2X2 L RIB`, `FLEECE` | rib/collar vs body |
| `--fibre` | `95% ORGANIC COTTON 5% ELASTANE` | fibre family, card/combed, organic/recycled |
| `--process` | `SOLID,SUEDING` | finishing route (enzyme, singeing, sueding, brushing) |
| `--finish` | `OPEN` / `TUBE` | tube or open width |
| `--qty` | `1800` | finish kg: quantity discount and small-order kilos |

The parser reads everything from the text; you can override it with `--colour-group`, `--yarn`, `--source`, `--part`.

**Many orders at once:** `python predict.py --csv examples_orders.csv --out predictions.csv`
(columns: `colour, fabric_type, fiber_cons, process_type, finish_type, finish_qty_kg`).
Each row gets the policy PL, the ML PL, grey kg and a check: *ML agrees*, *ML differs: review*, or *not in chart: ML value used*.

**Retrain:** `python train.py` (synthetic data, about 10 seconds). Tests: `pytest`.

## Project layout
```
process_loss/policy.py   chart, rules, text parser
process_loss/data.py     synthetic bookings and features
train.py                 trains LightGBM, saves models/process_loss_lgbm.joblib
predict.py               one order (CLI) or a CSV of orders
notebooks/               Colab walkthrough with the booking audit
tests/                   21 tests, run on every push (GitHub Actions)
```

## Run the notebook
Click **Open in Colab**, then *Runtime → Run all* (about 1 minute, no GPU needed).

## Note on data
All data in this repo is **synthetic** and the chart values are **illustrative**.
The method comes from a real factory project on about 240k booking rows; no company data, chart values or results are published here.

## Next step
Train on actual grey-in vs finish-out batch data to predict the **real** dyeing loss and correct the chart itself.

---
Kamrul Hasan · Data Analyst, textile & knitting · [GitHub](https://github.com/kamrul12063)
