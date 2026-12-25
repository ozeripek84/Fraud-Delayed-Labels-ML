# Model card

**Model.** LightGBM, 200 trees, trained by `uv run fraud train` as at the start of month 7 with labels one month late
(months 0 to 5). It gives the probability that an application for a bank account is fraud, and says whether it belongs to
the 6,000 riskiest of a month. A small relative with twelve inputs runs in a browser (`web/`).

**For.** Learning, and comparing ways to watch and retrain a fraud model. **Not for** decisions about real people, credit
decisions, or any commercial use: the licence of the data forbids the last one, and synthetic applications do not justify
the others. Not financial advice.

**Data.** Bank Account Fraud, base version (Feedzai, NeurIPS 2022): one million synthetic applications, about 1% fraud.

| Month 7, looked at once | Full model | Browser model |
| --- | ---: | ---: |
| Recall within 6,000 reviews | <!--=shipped/full/recall in budget:pct-->59.5%<!--/--> | <!--=shipped/browser/recall in budget:pct-->54.8%<!--/--> |
| Recall at 5% false alarms | <!--=shipped/full/recall at 5%:pct-->57.6%<!--/--> | <!--=shipped/browser/recall at 5%:pct-->52.8%<!--/--> |
| AUC | <!--=shipped/full/auc:f3-->0.897<!--/--> | <!--=shipped/browser/auc:f3-->0.883<!--/--> |
| Calibration error (ECE) | <!--=shipped/full/ece:f4-->0.0058<!--/--> | <!--=shipped/browser/ece:f4-->0.0050<!--/--> |
| Size, MB | <!--=shipped/full/size, MB:f2-->0.37<!--/--> | <!--=shipped/browser/size, MB:f2-->0.06<!--/--> |

**Groups.** Honest applicants of 50 and older are stopped more often than younger ones:

<!-- table fairness -->
| Cut | False alarms, 50 and older | False alarms, younger | Fraud caught |
| --- | ---: | ---: | ---: |
| one for all | 12.0% | 3.5% | 56.1% |
| one per group | 5.0% | 5.0% | 52.3% |
<!-- /table -->

**Known weaknesses.**

- About four of ten frauds stay among the applications that nobody reviews.
- The cut is set on the month before. When a month has fewer or safer applications, fewer are stopped: in month 7 it stopped
  <!--=shipped/monitor/stopped:n-->4,254<!--/-->, not 6,000. Setting it again every month needs no labels.
- The probabilities of the safest applications are too high; the order is what the model is good at.
- Fraudsters who adapt are not in the data.

**Watching it.** `uv run fraud monitor` reports the drift of the scores (alarm over a PSI of 0.1), the inputs that moved
(over 0.25), how many were stopped, and the recall of the newest month whose labels have arrived. The service gives the
same for what it has seen, at `/monitor`.
