# Fraud Delayed Labels ML

An independent portfolio project, not an employer's system or data. Not financial advice. The
applications are **synthetic** (made by a generator that learned from a real bank), and their time is known only by the
**month**.

## Purpose

- **The problem.** Somebody opens a bank account with a stolen identity. A small team can check only a part of the applications,
  so it needs a list with the riskiest first. The bank learns weeks later which of them were fraud.
- **The data.** One row is one application: the person, the request, the device and what the bank already knows. The target is
  whether it was fraud, and fraud is rare.
- **The method.** Models from one simple rule to boosted trees and a new foundation model, learned on past months and judged on
  later ones, as a bank would have to do it.
- **What I learned.** Late labels hurt less than I expected. How many applications are reviewed, and in which order, matters more.

[walkthrough.ipynb](walkthrough.ipynb) teaches the way there step by step: a first look at the data, preparing it, rare fraud,
models from simple to strong, and which measure to trust. `uv run --group notebook jupyter lab walkthrough.ipynb` opens it.

## The question

A bank learns weeks later which applications were fraud, and by then the data has moved. How much fraud does a model
miss because of that, which rule for retraining wins it back most cheaply, and what is it worth when a team can review
only 200 applications a day?

**The short answer, on these synthetic applications: late labels hardly matter, and neither does the retraining rule.**
Labels one month late cost nothing that could be shown; two months late cost
<!--=delays/cost of the delay/2/all:points-->-0.36 (-0.69 to -0.04)<!--/--> points of recall. Both alarms that should ask for a new training
stayed silent. A new foundation model for tables did not beat LightGBM either. How many applications the team reviews, and in which order, was worth far more. The project was built on the opposite
expectation.

![What each choice is worth](docs/levers.svg)

```mermaid
flowchart LR
  A[Month m starts] --> B[Labels known up to<br/>m - 1 - delay]
  A --> C[Applications without labels<br/>up to m - 1]
  B --> D[Train, if the rule asks]
  C --> E[Drift of inputs and scores]
  E --> D
  D --> F[Score month m]
  F --> G[Review 200 a day]
  G -- labels, 0 to 2 months later --> B
```

## Results

Months 3 to 7, <!--=applications:n-->602,961<!--/--> applications with <!--=frauds:n-->7,133<!--/--> frauds, played once after the
settings and the [plan](docs/ANALYSIS_PLAN.md) were committed. Recall is the share of the fraud among the 6,000 riskiest
applications of a month. Differences are in points, with a 95% interval; "not shown" means that the interval includes
zero.

### What late labels cost

<!-- table delays -->
| Model, trained again every month | Labels at once | 1 month late | 2 months late | At 5% false alarms, 1 month late | Against LightGBM, points |
| --- | ---: | ---: | ---: | ---: | ---: |
| One rule | 25.7% | 25.7% | 25.7% | 26.4% | -27.95 (-29.11 to -26.66) |
| Logistic regression | 49.9% | 49.7% | 49.7% | 52.2% | -3.96 (-4.71 to -3.22) |
| LightGBM | 53.5% | 53.7% | 53.1% | 56.1% |  |
| LightGBM, past weighted to look like the newest month | as LightGBM | 53.4% | 53.0% | 56.0% | -0.24 (-0.51 to +0.03), not shown |
<!-- /table -->

The loss can be split. A model with fresh labels was also trained on as few rows as the delay leaves:

<!-- table cost of the delay -->
| Labels arrive | Recall lost or won, points | because there are fewer | because they are older |
| --- | ---: | ---: | ---: |
| 1 month late | +0.20 (-0.03 to +0.43), not shown | +0.00 (-0.19 to +0.18), not shown | +0.20 (-0.04 to +0.45), not shown |
| 2 months late | -0.36 (-0.69 to -0.04) | -0.39 (-0.63 to -0.18) | +0.04 (-0.28 to +0.33), not shown |
<!-- /table -->

So what little is lost comes from fewer labels, not from older ones. Weighting the past to look like the newest month
did not help.

### Which retraining rule

Labels one month late:

<!-- table policies, 1 month late -->
| Train again | Trainings | Time | Recall in budget | Money saved | More than never |
| --- | ---: | ---: | ---: | ---: | ---: |
| never | 1 | 2 s | 53.2% | 3,632k |  |
| every month | 5 | 18 s | 53.7% | 3,680k | +47k (+28k to +67k) |
| when the scores drift | 1 | 2 s | 53.2% | 3,632k | the same |
| when the result drops | 1 | 2 s | 53.2% | 3,632k | the same |
<!-- /table -->

Two months late, so that the first model has read only month 0:

<!-- table policies, 2 months late -->
| Train again | Trainings | Time | Recall in budget | Money saved | More than never |
| --- | ---: | ---: | ---: | ---: | ---: |
| never | 1 | 1 s | 52.0% | 3,556k |  |
| every month | 5 | 14 s | 53.1% | 3,626k | +70k (+43k to +98k) |
| when the scores drift | 1 | 1 s | 52.0% | 3,556k | the same |
| when the result drops | 1 | 1 s | 52.0% | 3,556k | the same |
<!-- /table -->

Money is what is saved over five months: the credit limit of every fraud caught, less 10 for every review. Training
every month wins, by little, and costs seconds. The two clever rules never fired, so they equal "never".

### When the alarm rings

![Fraud caught by month, and drift](docs/months.svg)

The model that is never trained again, labels one month late:

<!-- table timeline -->
| Month | Recall, never trained again | Recall, trained every month | PSI of the scores, at its start | Highest PSI of an input | Known drop of the result, points (minus: it rose) | Alarms with a cut that never moves | Fraud |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 51.5% | 51.5% | just trained | just trained | not yet | 6,000 | 0.9% |
| 4 | 52.4% | 53.1% | 0.025 | 3.05 | not yet | 5,291 | 1.1% |
| 5 | 51.8% | 52.3% | 0.050 | 4.20 | -1.1 | 2,977 | 1.2% |
| 6 | 51.6% | 52.3% | 0.012 | 5.17 | -1.2 | 3,334 | 1.3% |
| 7 | 58.6% | 59.2% | 0.024 | 5.11 | -1.7 | 2,439 | 1.5% |
<!-- /table -->

How long before the damage does the drift alarm ring? That was a question of this project. There is no such number here: the
damage stayed small and the alarm did not ring. Three things can still be learned from the table.

- The **inputs** alarm would have rung every month. `velocity_4w` follows the calendar, not the applicants. An alarm on every
  input is noise.
- The rule for a **drop in the result** is blind here. Later months have fewer applications, so 6,000 reviews cover more of
  them and recall rises by itself while the model grows old. Only the comparison with a freshly trained model shows the
  loss.
- A **cut that never moves** stops fewer and fewer applications. It has to follow the budget.

### The budget

<!-- table budget -->
| Reviews a day | Fraud caught | Reviews that find fraud | Money saved |
| --- | ---: | ---: | ---: |
| 50 | 26.1% | 24.8% | 2,185k |
| 100 | 38.7% | 18.4% | 2,924k |
| 200 | 53.7% | 12.8% | 3,680k |
| 400 | 69.0% | 8.2% | 4,172k |
<!-- /table -->

<!-- table levers -->
| Choice | Money over five months |
| --- | ---: |
| 400 reviews a day instead of 200 | +493k (+444k to +542k) |
| review by expected loss instead of probability | +320k (+273k to +369k) |
| LightGBM instead of logistic regression | +304k (+251k to +362k) |
| train every month instead of never | +47k (+28k to +67k) |
| labels at once instead of one month late | -5k (-24k to +12k), not shown |
<!-- /table -->

Reviewing by probability times credit limit, not by probability alone, saves
<!--=budget and money/order/money, difference:gain-->+320k (+273k to +369k)<!--/--> more and catches less fraud:
<!--=budget and money/order/by expected loss/recall:pct-->46.7%<!--/--> against
<!--=budget and money/order/by probability/recall:pct-->53.7%<!--/-->. Which of the two is right is a decision for the bank,
not for the model. The assumptions about money matter as well:

<!-- table money -->
| A review costs | Share of the limit that is lost | Money saved |
| --- | ---: | ---: |
| 5 | 100% | 3,830k |
| 5 | 50% | 1,840k |
| 10 | 100% | 3,680k |
| 10 | 50% | 1,690k |
| 20 | 100% | 3,380k |
| 20 | 50% | 1,390k |
<!-- /table -->

### The new method: a foundation model for tables

TabICLv2 (2026) is not trained on the task: it reads labelled applications as examples and answers. A pilot on months 0
to 2 set how many it reads. With 30,000 it was no better than with 10,000, and with 60,000 the machine broke off.

<!-- table pilot -->
| Model | Rows read | Recall at 5% | AUC | Reads or trains, s | 1,000 answers, s | Memory, GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM | 260,060 | 54.0% | 0.888 | 1.6 | 0.0 | 0.6 |
| LightGBM | 3,000 | 42.0% | 0.833 | 0.0 | 0.0 |  |
| TabICLv2 | 3,000 | 52.6% | 0.877 | 22.3 | 4.8 | 3.5 |
| LightGBM | 10,000 | 51.7% | 0.881 | 0.1 | 0.0 |  |
| TabICLv2 | 10,000 | 53.8% | 0.889 | 100.9 | 7.9 | 5.8 |
| LightGBM | 30,000 | 53.3% | 0.887 | 0.2 | 0.0 |  |
| TabICLv2 | 30,000 | 53.6% | 0.890 | 615.9 | 15.98 | 14.9 |
<!-- /table -->

In the test it read the newest frauds and enough honest applications to make 10,000 rows. Recall at 5% false alarms, on
every fraud and 10,000 honest applications a month:

<!-- table foundation -->
| Months late | TabICLv2 | LightGBM, same rows | LightGBM, all rows | TabICLv2 against the same rows | against all rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 54.9% | 52.5% | 56.5% | +2.37 (+1.68 to +3.10) | -1.64 (-2.23 to -1.07) |
| 1 | 55.4% | 53.5% | 56.4% | +1.89 (+1.22 to +2.65) | -0.97 (-1.53 to -0.40) |
| 2 | 55.6% | 52.9% | 55.9% | +2.65 (+1.93 to +3.39) | -0.31 (-0.85 to +0.28), not shown |
<!-- /table -->

With the same rows it beats LightGBM at every delay. But LightGBM can read all of the past in seconds, and then it is
ahead or level. For 1,000 answers TabICLv2 needs <!--=foundation/1/seconds for 1,000:f1-->5.8<!--/--> seconds, LightGBM
<!--=costs/boosting/seconds for 1,000:f3-->0.002<!--/-->. It is worth a try where labels are few, not here.

### Are the probabilities right?

ECE is the mean gap between the probability and the share of fraud. LightGBM, labels one month late:

<!-- table calibration -->
| Month | Fraud in training | Estimated without labels | What it was | ECE | ECE, corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 1.0% | 1.2% | 0.9% | 0.0060 | 0.0080 |
| 4 | 1.0% | 8.0% | 1.1% | 0.0037 | 0.0739 |
| 5 | 1.0% | 6.4% | 1.2% | 0.0032 | 0.0386 |
| 6 | 1.0% | 0.2% | 1.3% | 0.0036 | 0.0106 |
| 7 | 1.0% | 1.9% | 1.5% | 0.0057 | 0.0022 |
<!-- /table -->

The correction estimates today's share of fraud without labels. It assumes that only the amount of fraud has changed.
Here the applicants changed as well, and in month 4 it saw <!--=calibration/1/1/share now, estimated:pct-->8.0%<!--/--> fraud
where there was <!--=calibration/1/1/share now:pct-->1.1%<!--/-->. The raw probabilities were better in four of five months.

### Fairness

<!-- table fairness -->
| Cut | False alarms, 50 and older | False alarms, younger | Fraud caught |
| --- | ---: | ---: | ---: |
| one for all | 12.0% | 3.5% | 56.1% |
| one per group | 5.0% | 5.0% | 52.3% |
<!-- /table -->

With one cut, honest applicants of 50 and older are stopped more than three times as often as younger ones. One cut per
group closes the gap and costs <!--=fairness/recall, difference:points-->-3.80 (-4.46 to -3.18)<!--/--> points of recall. Fraud is more common in
the older group (<!--=fairness/share of fraud/50 and older:pct-->2.5%<!--/--> against
<!--=fairness/share of fraud/younger:pct-->0.9%<!--/-->). Using age for a cut may not be allowed; that is a question for a
lawyer.

### Controls

| Control | Expected | Found |
| --- | --- | --- |
| Labels shuffled | AUC near 0.5 | <!--=controls/labels shuffled/auc/mean:f3-->0.493<!--/--> |
| Months shuffled | the drift alarm is silent (under 0.1) | <!--=controls/months shuffled/highest score psi:f4-->0.0002<!--/--> |
| Months shuffled | older labels cost nothing | <!--=controls/months shuffled/older labels/2:points-->-0.06 (-0.37 to +0.24), not shown<!--/--> |
| One input halved | the input alarm rings (over 0.25) | from <!--=controls/one input moved/psi before:f2-->0.02<!--/--> to <!--=controls/one input moved/psi after:f2-->3.98<!--/--> |
| An input that knows the future | the training stops | it stops, `tests/test_product.py` |
| Random split instead of time | looks better than it is | it does not: <!--=controls/random split/against the split in time:points-->-0.24 (-0.53 to +0.03), not shown<!--/--> |

The last line says the same as the first table: these months are so alike that the future gives nothing away.

### Cost

<!-- table costs -->
| Model | Rows of the last training | Training, s | 1,000 answers, s |
| --- | ---: | ---: | ---: |
| One rule | 794,989 | 0.0 | 0.0 |
| Logistic regression | 794,989 | 20.9 | 0.004 |
| LightGBM | 794,989 | 5.2 | 0.002 |
| LightGBM, past weighted to look like the newest month | 794,989 | 8.5 | 0.002 |
| TabICLv2 | 10,000 | 79.3 | 5.848 |
<!-- /table -->

Four processor cores of GitHub Actions. The shipped model has <!--=shipped/full/size, MB:f2-->0.37<!--/--> MB.

## Try it

```bash
uv sync && uv run fraud train          # gets the data (no account) and trains as at the start of month 7
uv run fraud monitor                   # drift, alarms and the newest known result
uv run fraud serve                     # http://127.0.0.1:8000/docs
```

`fraud predict file.csv` scores a file with the publisher's columns. The service refuses impossible values, warns about
values outside the training data, names what raised a score, and counts what it sees at `/monitor`.
[web/](web) holds a small model with twelve inputs that runs in a browser without a server. It finds
<!--=shipped/browser/recall in budget:pct-->54.8%<!--/--> of the fraud of month 7, the full one
<!--=shipped/full/recall in budget:pct-->59.5%<!--/-->. A test holds JavaScript and Python to the same numbers.
Use and limits: [model card](docs/MODEL_CARD.md).

The experiments ran on GitHub Actions (`experiments.yml`): `evals/tune.py`, `evals/pilot.py`, `evals/stream.py`, then
`evals/measure.py` and `evals/readme.py`. CI trains the shipped model again and turns red under a recall of 57%; it also
turns red when a number on this page is not the measured one.

## Decisions, and what did not work

- **The new method did not win.** TabICLv2 is better with few rows only, and thousands of times slower.
- **Five expected effects, five times nothing or little**: the delay, the drift alarm, the drop alarm, the weights for
  covariate shift, the inflation by a random split. I left the plan as it was and report them.
- **The alarm is on the scores, not on the inputs.** Fixed in the plan, because `velocity_4w` moves with the calendar.
- **Accuracy and a cut at 0.5 are not used.** About 1% of the applications are fraud.
- **TabICLv2, not TabPFN**: the weights of the newer TabPFN are not free for commercial use, those of TabICLv2 are.
- **LightGBM is tuned on recall at 5% false alarms, not on money.** Tuning on money could move the table of the budget.

## Changes to the plan

The plan is as it was committed. TabICLv2 reads 10,000 rows because of the pilot on months 0 to 2; that was settled after
the other models had been tested, before its own test. Two comparisons are not in the plan: the order by expected loss,
written before the test, and the table that puts the choices side by side, made after it from the same scores.

## Limits

- The generator learned the month as one more column. Real fraudsters answer a bank's rules; synthetic ones do not. That
  late labels are harmless **here** does not say that they are harmless in a bank.
- Eight months, one bank, and no day: a delay of two weeks cannot be played.
- Labels arrive all at once and complete. In a bank, an application that was stopped never shows whether it was fraud.
- The interval covers the choice of applications, not that of the months. Five months are few.
- Money is a model: the whole credit limit is lost, a reviewer always recognises fraud, a review costs 10. The unit is that
  of the credit limit; the publisher names no currency.

## Data and licences

[Bank Account Fraud](https://github.com/feedzai/bank-account-fraud), base version, by Feedzai (Jesus et al.,
[Turning the Tables](https://arxiv.org/abs/2211.13358), NeurIPS 2022), from the
[publisher's Kaggle page](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), which gives
it without an account. The two sources name two licences: the datasheet of 2022 CC BY-NC-ND 4.0, the page (last changed on
29 November 2023) CC BY-NC-SA 4.0. I follow the stricter one: not for commercial use, and no row of the data or of a changed
copy is in this repository. If the download ever asks for an account, `fraud train` stops and says how to get the file by
hand.

Methods: [TabICLv2](https://arxiv.org/abs/2602.11139) (code and weights BSD-3-Clause),
[LightGBM](https://github.com/microsoft/LightGBM) (MIT), correction for a new share of fraud after Saerens, Latinne and
Decaestecker (2002). The code of this repository is MIT.
