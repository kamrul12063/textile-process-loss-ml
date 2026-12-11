# Textile process loss: policy engine + ML 🧵📊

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

## Run it
- Click **Open in Colab**, then *Runtime → Run all* (about 1 minute, no GPU needed), or
- Locally: `pip install -r requirements.txt` and open `notebooks/process_loss_ml.ipynb`

## Note on data
All data in this repo is **synthetic** and the chart values are **illustrative**.
The method comes from a real factory project on about 240k booking rows; no company data, chart values or results are published here.

## Next step
Train on actual grey-in vs finish-out batch data to predict the **real** dyeing loss and correct the chart itself.

---
Kamrul Hasan · Data Analyst, textile & knitting · [GitHub](https://github.com/kamrul12063)
