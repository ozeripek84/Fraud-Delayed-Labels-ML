# Analysis plan

Written and committed before any model saw months 3 to 7. What was looked at until then: months 0 to 2, and the
number of rows of the whole file. The paper about the data says that fraud is between 0.85% and 1.5% of a month and more
common in the later months; that was known too. Changes after this commit are listed at the end, with their reason.

## Question

When the label of an application arrives one or two months late and the data drifts, how much of the fraud does a
model miss, which rule for retraining wins most of it back for the least work, and what is it worth with a fixed number
of reviews a day?

## Data and time

BAF, base version: 1,000,000 applications in months 0 to 7. The file has no finer time than the month, so the machine
steps month by month and a delay is 0, 1 or 2 months (about 0, 30 and 60 days).

- Months 0 to 2: settings (`evals/tune.py`: train on 0, judge on 1; train on 0 and 1, judge on 2).
- Months 3 to 7: the test, played once.
- At the start of month *m* with delay *d*, labels are known for months 0 to *m* − 1 − *d*. Applications without labels
  are known up to month *m* − 1.

The month itself is not an input.

## Measures

1. **Recall at 5% false alarms**, the measure of the authors of the data. The cut is found on the same month.
2. **Recall within the budget**: the team reviews 200 applications a day, 6,000 a month, those with the highest score.
3. **Money**: a caught fraud saves the credit limit that the bank proposed to this applicant, a review costs 10. Both are
   assumptions; the result is shown again for 5 and 20, and for half of the limit.
4. **Calibration**: ECE over ten groups of equal size, log loss.

Main number: recall within the budget over months 3 to 7 together, delay 1.

## Models

- One rule, found on months 0 to 2.
- Logistic regression and LightGBM, tuned on months 0 to 2.
- New: **TabICLv2**, a foundation model for tables, without tuning. It reads a sample of the labelled past. The size of the
  sample is set by what a free machine with four cores can do, and measured on months 0 to 2.
- New, with the unlabelled months: LightGBM with **weights for covariate shift**, and, for calibration only, the
  **correction for a new share of fraud** (Saerens, Latinne and Decaestecker, 2002).

Every model is retrained every month in this comparison, with delays 0, 1 and 2. LightGBM runs with five seeds. TabICLv2 is
compared with LightGBM on the same rows, once with all the past and once with the same sample.

What the delay costs is split in two: old labels and fewer labels. LightGBM with delay 0 is also trained on a random
sample as large as the past that delay 1 or 2 leaves.

## Rules for retraining

LightGBM, first trained at the start of month 3, delays 1 and 2:

- never
- every month
- when the scores drift: PSI of the scores of the last month against the month before the training is over 0.1
- when the result drops: recall within the budget in the newest month with labels is 3 points or more under the recall in
  months 1 and 2 at tuning

The inputs alone cannot be the alarm: `velocity_4w` moves with the calendar and has a PSI of 3.9 already between months 0
and 1. That alarm (any input over 0.25) is shown next to the others, but no rule uses it.

## Tests

Paired bootstrap over applications, within each month, 1,000 times, for differences in recall and in money. A difference
whose 95% interval includes zero is written as "not shown".

## Controls

- Labels shuffled in training: AUC near 0.5, recall at 5% false alarms near 5%.
- Months shuffled: the drift alarm is silent, and the cost of old labels disappears.
- One input moved on purpose: the drift alarm of the inputs rings.
- An input that knows the future (a complaint that exists only after a fraud) is added: the leak check stops the training.
- Random split instead of a split in time, same number of rows: how much better does it look?

## Fairness

False alarms for applicants of 50 and older against younger ones, at 5% false alarms over all. Then one cut per group with
5% each: what does it cost in recall?
