# Milestone 3 Outputs — Plain-English Guide

Everything in this folder was produced by one script,
`Milestone3/stages_1_4_runner.py`, in a single run on 2026-12-03.

This guide has two parts:

- **Part 1 — The metrics**, explained from scratch. Read this first.
- **Part 2 — Each file**, what's inside it and how to read it.

---

# Part 1: The metrics, explained from scratch

## What the model is actually doing

We have 221 healthcare providers. Some committed fraud (label `1`), most didn't
(label `0`). The model looks at 42 numbers describing each provider (how many
claims, how much money, how many diagnosis codes…) and outputs **a probability
between 0 and 1** — its guess at how likely that provider is fraudulent.

It does **not** output yes/no. It outputs a score. That matters for everything below.

We split the 221 providers into:

- **154 training** providers — the model studies these and learns patterns.
- **67 validation** providers — the model has never seen these. We test on them.

Testing on data the model already studied would be like grading a student on
the exact questions they memorised. The validation set is the real exam.

---

## AUC (Area Under the ROC Curve) — "can it rank?"

**Range: 0.5 = useless coin flip, 1.0 = perfect.**

Pick one real fraudster and one innocent provider at random. AUC is the
probability the model gives the fraudster the higher score.

> **Our AUC = 0.883** → if you hand the model a random fraud/innocent pair, it
> puts the fraudster on top **88% of the time**.

AUC is intuitive but has a trap: it rewards the model for sorting the big pile
of innocent providers correctly. When fraud is rare, that's easy and makes the
number look flattering. Hence the next metric.

## AP (Average Precision) — "is the top of the list clean?"

**Range: roughly the fraud rate (useless) to 1.0 (perfect).**

Two words you need:

- **Precision** = of the providers I flagged, what fraction really were fraud?
  *(Did I waste investigators' time?)*
- **Recall** = of all the real fraud out there, what fraction did I catch?
  *(Did I miss crimes?)*

These fight each other. Flag everybody → recall 100%, precision terrible. Flag
only your single most suspicious provider → precision maybe 100%, recall ~1%.

AP sweeps every possible cutoff and averages the precision across all of them.
It's one number summarising "how good is this model at putting fraud at the
**top** of the list" — which is exactly the real job, because a fraud team can only investigate the top N providers this month.

> **Our AP = 0.780.** A model that guessed randomly would score about **0.317**
> (the fraud rate in our sample). So 0.780 is genuinely much better than chance.

**AP is our primary metric.** AUC is the sanity check. Every "did this change
help?" question in Stages 3 and 4 is answered in AP.

### The `d` prefix: dAP and dAUC

`d` means **delta** — "change from baseline." The baseline is the full
42-feature model: AP 0.780, AUC 0.883.

- `dAP = -0.05` → that change made the model **worse** by 5 AP points.
- `dAP = +0.05` → that change made the model **better** by 5 AP points.
- `dAP = 0.00` → no effect at all.

**Negative = damage. Positive = improvement.** This one convention unlocks
the Stage 3 and Stage 4 files.

---

## Permutation importance — "how much does the model lean on this feature?"

Take one feature column, say `total_reimbursed`, and **shuffle it randomly**
between providers. Now that column is pure noise — the dollar amounts belong to
the wrong providers. Re-score the model and see how much AP dropped.

- Big drop → the model was relying heavily on that feature.
- No drop → the model wasn't really using it.

We shuffle 10 times per feature and average, because a single shuffle is luck.
That's why the file also has a `std` (standard deviation) column.

> `total_reimbursed` scores **0.229** — shuffling it costs 23 AP points.
> Everything else scores under 0.034. The model is essentially one feature
> plus garnish.

**Important:** the `std` column is often as large as the importance itself
(e.g. `avg_chronic_conditions` = 0.013 ± 0.016). When the error bar is bigger than the value, that feature's rank is noise. With only 67 validation rows, that's expected.

## SHAP — "why did *this one provider* get *this* score?"

Permutation importance gives one number per feature for the whole model. SHAP
goes per-provider: for provider PRV55450, it splits the prediction into
per-feature contributions that add up to the final score. "+0.3 because the
money was high, −0.1 because the patient count was normal."

Average the absolute contributions across all providers and you get a global
ranking you can compare to permutation importance.

> **Ours agree on only 4 of their top 10 features.** That disagreement is a
> real finding, not a bug — it means the feature rankings are unstable at this
> sample size. Two defensible methods, two different answers.

## PDP (Partial Dependence) and ALE — "which *direction*, and how much?"

Importance tells you a feature matters. It doesn't tell you *how*. Does more
money mean more fraud, or less? Is it a straight line or a cliff edge?

Both answer that by sweeping a feature across its range and watching the
predicted probability move:

- **PDP** forces the feature to a value for *every* provider — including
  impossible combinations (a tiny clinic with $6M in claims). Simple, but can mislead where features are correlated.
- **ALE** only compares providers *within* each slice of the feature's real
  range, so it never invents impossible providers. More trustworthy here,
  because our features are heavily correlated (more claims → more money).

The **ALE range** (max minus min) is the useful summary: how many probability
points does this feature actually swing?

> `total_reimbursed` swings **0.446** — nearly half the probability scale.
> `n_inpatient_claims` swings **0.002** — essentially flat, even though
> permutation importance ranked it #2. When those two disagree, trust ALE on
> direction and shape.

---

## Drift, PSI and KS — "has the incoming data changed?"

A model is trained on last year's data. This year, providers behave
differently — billing software changes, a new policy kicks in, a new region
onboards. The data **drifts**, and a model trained on the old world quietly
rots. Drift detection is how you catch that *before* someone notices the fraud team is chasing nonsense.

The catch: in real life you learn the true labels months later. So drift
detectors work **without labels** — they only compare the shape of the data to what it looked like at training time.

**PSI (Population Stability Index)** chops the training distribution into 10
equal-sized buckets, then checks what fraction of the new data falls into each.
If the proportions shifted, PSI rises. The industry convention:

| PSI | Meaning |
|---|---|
| < 0.10 | no meaningful drift |
| 0.10 – 0.25 | moderate — keep an eye on it |
| > 0.25 | major — investigate |

**KS (Kolmogorov–Smirnov statistic)** does the same job differently: the single
largest gap between the two distributions' cumulative curves. 0 = identical,
1 = completely separated. `KS_p` is its p-value — below ~0.05 means the
difference is probably not just luck.

### The whole point of Stage 4

We **deliberately broke** the validation data in controlled ways — inflated a
feature by 10%, 25%, 50%, 100%, doubled its spread, blanked out 40% of it,
shuffled it — and for each break we recorded two things side by side:

1. What the drift detector **said** (PSI, KS).
2. What actually **happened to the model** (dAP).

A good detector should alarm loudly exactly when the model is actually hurt.
Part 2 shows that ours doesn't.

---

# Part 2: What's in each file

## `run_summary.json` — start here

Seven lines recording the run: baseline AP and AUC, 42 features, 154 train /
67 validation rows, whether SHAP ran, and the 6 top features. Every other file
is relative to these numbers. Open this first to know what "baseline" means.

## `stage1_feature_profile.csv` — the data health check

42 rows (one per feature) × 12 columns. First column, unnamed, is the feature
name. Think of it as the medical chart for your dataset.

| Column | What it tells you |
|---|---|
| `count` | non-missing values. All 221 here → nothing missing. |
| `mean`, `std` | average and spread |
| `min`, `50%`, `max` | smallest, middle (median), largest |
| `skew` | lopsidedness. 0 = symmetric; above ~2 = a long tail of extreme values |
| `null_pct` | % missing. **All zeros — your data is clean.** |
| `zero_pct` | % that are exactly 0 |
| `n_unique` | distinct values. `n_unique = 2` means it's really a yes/no flag |
| `pt_biserial_corr` | correlation with the fraud label, −1 to +1 |

**How to read it.** Sort by `pt_biserial_corr`: `total_reimbursed` is 0.60, the
strongest single-feature relationship with fraud — bigger money, more likely
fraud. Then sort by `skew`: `outpatient_reimbursed_per_claim` is 14.9, meaning
almost every provider is small and a handful are enormous. Highly skewed
features are the ones most likely to trip a drift alarm for trivial reasons,
which is exactly what Stage 4 confirms.

Note `has_inpatient` has `n_unique = 2` — it's a flag, not a measurement, and
it contributes nothing (Stage 3 confirms dAP = 0.000).

## `stage2_permutation_importance.csv` — what the model leans on

42 rows, sorted most to least important. Columns: feature name, `perm_imp_AP`
(AP lost when shuffled), `std` (variability over 10 shuffles).

**How to read it.** Compare each value to its own `std`. `total_reimbursed` is
0.229 ± 0.060 — the value dwarfs the error bar, so that's real. But
`avg_chronic_conditions` is 0.013 ± 0.016 — the error bar is *larger* than the
value, so its rank is meaningless.

**The headline: 20 of 42 features score zero or below.** Negative means the
model scored *better* with that column randomised — a hallmark of fitting noise.
Nearly half your features are dead weight.

## `stage2_shap_mean_abs.csv` — the second opinion

42 rows. Column header is literally `0` (a pandas quirk — it's the mean
absolute SHAP value). Bigger = more influence on individual predictions.

**How to read it.** Read it *against* the permutation file. Both agree
`total_reimbursed` is #1 by a mile. But SHAP ranks `diag_codes_per_claim` #3
and `avg_inpatient_los` #5 — and Stage 3 shows that **deleting** those two
features *improves* the model. So SHAP is telling you the model leans on them,
while ablation tells you that leaning is harmful. Both are true: the model is
using them, and it shouldn't be.

## `stage2_pdp.png` — shape, 6 panels

The top 6 features. X-axis = feature value, Y-axis = predicted fraud
probability. Upward slope = higher values push toward fraud. Flat = ignored.
Steps and cliffs are normal — this is a tree model, it makes hard splits rather
than smooth curves.

## `stage2_ale.png` — shape, done properly, 6 panels

Same 6 features, the honest version. The Y-axis is **centred on zero**: above
the line = pushes toward fraud relative to an average provider, below = pushes
away. Judge each panel by its **vertical travel**, not its wiggliness — a line
that climbs 0.45 matters, a line that jitters within 0.002 does not.

`total_reimbursed` climbs hard. `n_inpatient_claims` is a flat line. That
contrast is the main thing to take from this image.

## `stage2_shap_summary.png` — the per-provider picture

The famous beeswarm plot. One row per feature (most important at top), one dot
per provider. Left of centre = that provider's score was pushed down; right =
pushed up. **Colour = the feature's value** for that provider: red is high,
blue is low.

**How to read it.** Look at `total_reimbursed`: red dots sit on the right, blue
on the left → high reimbursement pushes toward fraud, consistently. That's a
clean, monotone, believable relationship. Where red and blue are jumbled
together, the model is treating that feature inconsistently.

## `stage3_ablation.csv` — what happens when you remove things

53 rows in three blocks. Columns: `removed`, `n_feat` (features remaining),
`AP`, `AUC`, `dAP`, `dAUC`.

1. **Row 1** — `none (baseline)`, dAP = 0 by definition.
2. **42 rows** — one feature deleted, model fully retrained from scratch.
3. **6 rows** — `GROUP:` an entire theme deleted (all 10 dollar features, all
   9 volume features, …). This catches features that are individually
   redundant but collectively essential: drop one money feature and a
   correlated one covers for it; drop all ten and the model is blind.
4. **4 rows** — `KEEP-ONLY top-k`, going the other way: keep *only* the top
   3 / 5 / 10 / 20 features and throw the rest away.

**How to read it.** Sort by `dAP` ascending. Most negative at the top = most
damaging to remove = most essential.

Only two things genuinely hurt: `total_reimbursed` (−0.026) and the whole
`dollar` group (−0.025). Nearly everything else is harmless or helpful to
delete — removing `zero_reimbursed_share` alone **gains** 0.058.

And the row that should worry you: **`KEEP-ONLY top-5` scores AP 0.874, a full
+0.094 above the 42-feature model.** A model with 5 features beats your model
with 42. With 154 training rows and 42 columns, the model memorises noise. This
is overfitting, stated as a measurement rather than a suspicion.

## `stage4_drift_sensitivity.csv` — the most important file here

33 rows: 4 features × 7 kinds of damage, plus 5 rows where all four features
are broken at once. Columns: `feature`, `shift` (what we broke), `PSI`,
`PSI_band`, `KS`, `KS_p`, `AP`, `dAP`, `dAP_pct` (% change, easier to read),
`AUC`, `dAUC`.

**How to read it.** Put a finger on the PSI column and another on `dAP`, and
check whether they move together. They should. They don't:

| What we did | Detector said | Model actually |
|---|---|---|
| Shuffled `total_reimbursed` | **PSI 0.000, KS 0.000 — "no drift"** | **AP −44.9%** |
| `claims_per_beneficiary` +10% | **PSI 3.73 — "MAJOR"** | AP −0.03% |
| `total_reimbursed` variance ×2 | PSI 3.27 — "MAJOR" | AP **+0.9%** (better!) |
| All top-4 doubled | PSI 3.39 — "MAJOR" | AP −11.6% |

Two failures, opposite directions:

- **The miss (dangerous).** Shuffling preserves the distribution *exactly* —
  same values, wrong owners. PSI and KS only look at distribution shape, so
  they see nothing: 0.000, total silence. Meanwhile the model's best feature
  has gone completely dead and AP has almost halved. **Your most important
  feature can break completely while the monitor reports all clear.**
- **The false alarm (expensive).** `claims_per_beneficiary` is a ratio packed
  into a narrow range, so its 10 buckets are razor-thin and a harmless 10%
  nudge shoves everything across bucket edges. PSI screams MAJOR; the model
  doesn't notice. Page on-call at 3am for nothing, three times, and people stop
  reading the alerts.

The script prints the summary at the bottom of the run:

```
pearson(PSI, -dAP) = -0.148
pearson(KS,  -dAP) = -0.305
```

Correlation runs −1 to +1. A useful detector would score strongly **positive**
(more drift → more damage). Ours are **negative** — on this model a louder
drift alarm weakly predicts *less* damage. The detector is worse than useless
here; it's actively misleading.

**What to do about it**, and this is the Milestone 3 conclusion:

1. Don't trigger retraining on a PSI threshold alone. It misses the failure
   that matters most and fires on ones that don't matter at all.
2. Add a label-independent check PSI can't do: watch the distribution of the
   model's own **predictions**. Shuffling a key feature changes the score
   distribution even when every input distribution is untouched.
3. Set thresholds **per feature**, calibrated against measured AP damage like
   the table above. A flat 0.25 for all 42 features is why both failures happen.
4. Track real AP whenever labels eventually arrive, however delayed. It's the
   only ground truth; drift scores are only ever a proxy.

## `stage4_drift_curves.png` — the same story as a picture

Two panels, ΔAP and ΔAUC. X-axis = PSI (drift score), Y-axis = performance
change. One line per feature. Orange dashed line at PSI 0.10, red at 0.25.

If drift scores predicted damage, every line would slope steadily downward
left to right. They're flat and tangled instead. That visual mess **is** the
result — it's the picture of a drift detector that doesn't track the thing it's
supposed to warn you about.

---

# The one caveat that qualifies everything above

The two source CSVs describe **different sets of providers**:

- `gold_provider_labels.csv` covers PRV51001–PRV52248
- `gold_provider_features.csv` samples PRV51003–PRV57732
- **Only 221 of 1000 rows survive the join** (22.1%)

The overlap is also not a random sample: the full label file is **10.6% fraud**,
but our 221 joined rows are **31.7% fraud** — three times the true rate.

So: 154 training rows, 67 validation rows, at a 3×-inflated fraud rate. The
code is correct and the pipeline runs end to end, but treat the numbers as a
**smoke test, not a result**. Specifically:

- A single provider moving across the threshold shifts AP by over 1 point.
- Feature rankings are unstable (hence SHAP and permutation disagreeing 6/10).
- The absolute AP of 0.780 will not survive contact with the real 10.6% base
  rate — AP falls when positives get rarer.

The highest-value next step is fixing the export so features and labels cover
the same providers. The Stage 4 conclusions about PSI are the exception — the
shuffle-blindness is a mathematical property of PSI, not an artifact of our
small sample, and it will hold at any size.
