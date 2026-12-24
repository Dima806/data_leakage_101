# data_leakage_101

### Your 99% accuracy is a bug, not a breakthrough.

Every data scientist has watched a model score brilliantly in the notebook and then collapse
in production. The usual suspects — overfitting, distribution shift, bad luck — get the blame
while the real culprit goes unnamed: **data leakage**. Information from outside the training
data, from the future, or from the test set itself quietly enters the model and inflates the
score to a number that was never real. Nothing errors. Nothing warns. The notebook looks like
a success.

This project makes leakage **measurable**. It builds a dataset where the truth is *known*
because we set it — an honest model can reach ~72% accuracy and no more — then writes the
pipeline the way almost everyone writes it the first time and watches it report ~99%. The gap
between the two numbers is the size of the lie, in points.

![The 99% illusion](outputs/figures/01_headline_99_vs_72.png)

> Everything runs in seconds on a **2-CPU / 8 GB GitHub Codespace**, pure scikit-learn, no GPU.

---

## The five leaks, measured

Each leak is a reproducible switch. Turn it on, watch the score pull away from the planted
ceiling; apply the fix, watch it return. Every inflation below is **asserted in the test
suite** against the planted truth (seed 42):

![The size of each lie](outputs/figures/01_gap_bars.png)

| Leak | What it does | Fix | Inflation |
|---|---|---|---:|
| **Temporal** (future info) | A feature knowable only *after* the outcome drives the score near-perfect | Drop it; ask "could I know this at prediction time?" | **+27.6 pts** |
| **Duplicates** across the split | Near-duplicate rows straddle train/test; a memorising model is scored on rows it saw | Dedupe first, or group-aware splits | **+17.4 pts** |
| **Target encoding** (no OOF) | A category encoded by its whole-dataset target mean copies each row's own label | Out-of-fold (cross-fitted) encoding | **+11.6 pts** |
| **Preprocessing** before the split | A step fit on all the data leaks — *badly* when it's supervised (selection in p > n) | Fit every learning step inside the `Pipeline` | **+6.4 pts** |
| **Test-set tuning** | The best of many peeks at one set is optimistic (winner's curse) | Nested CV, or a hold-out touched once | **+2.0 pts**¹ |

¹ The *slow* leak: small per run, it grows with every peek and with a smaller consulted set
(mean ≈ +6 pts over seeds). See notebook 05.

A measured surprise, by the way: fitting an **unsupervised** scaler/imputer before a random
split barely leaks at all (~0 pts). The bug was never the scaler — it is fitting *any*
data-learning step outside the fold, and the danger scales with how much that step leans on
the labels. Notebook 02 measures both.

---

## The one rule

> **Split first. Fit every step that learns a parameter inside the training fold. Consult the
> test set exactly once.**

Expressed as a scikit-learn `Pipeline`, the correct pattern is also the least code:

```python
from src.pipelines.honest import build_honest_pipeline, honest_score
from src.config import load_config

cfg = load_config()
pipe = build_honest_pipeline(numeric_cols, categorical_col)  # impute+scale+OOF-encode+classify
honest_score(cfg)   # ≈ 0.72, the planted ceiling — and no more
```

And the detection checklist — run it on any pipeline:

![The audit](outputs/figures/06_detector_audit.png)

- **A step fit outside the split?** Put every learning step inside the `Pipeline`.
- **A target-derived feature?** Encode out-of-fold; never compute target means on all data.
- **A suspiciously perfect feature?** Ask if you could know it at prediction time.
- **Duplicate rows across folds?** Deduplicate, or use group-aware splits.
- **The test score consulted during selection?** Nest the selection, or hold out once.

---

## Quickstart

```bash
make setup       # install uv if needed, sync deps, register the Jupyter kernel
make test        # 19 assertions: every leak's inflation + every fix's recovery
make notebooks   # execute all six notebooks (< 3 min each) -> outputs/figures + outputs/data
make run         # the interactive Streamlit arena
make ci          # sync + lint (ruff + ty) + test
```

Everything reads from [`config/settings.yaml`](config/settings.yaml) — one seed drives all
randomness, and the honest ceiling is planted there, not estimated.

---

## The notebooks

| # | Notebook | The lesson |
|---|---|---|
| 01 | [The 99% Illusion](notebooks/01_the_99_percent_illusion.ipynb) | The whole story: plant 72%, stack every leak → 99%, split-first → 72%. Name the gap. |
| 02 | [Preprocessing Before the Split](notebooks/02_preprocessing_before_the_split.ipynb) | The scaler myth (~0 pts) vs the real danger: a supervised step fit before the split. |
| 03 | [Target Encoding, the Silent Leak](notebooks/03_target_encoding_the_silent_leak.ipynb) | Why naive target means memorise labels, and how out-of-fold encoding fixes it. |
| 04 | [The Future and the Duplicate](notebooks/04_the_future_and_the_duplicate.ipynb) | Two leaks that don't look like leaks: future information and near-duplicate rows. |
| 05 | [Tuning on the Test Set](notebooks/05_tuning_on_the_test_set.ipynb) | The slow leak: the score creeps up with every peek. |
| 06 | [The Leak-Proof Pipeline](notebooks/06_the_leak_proof_pipeline.ipynb) | The one rule as a `Pipeline`, the detection checklist, the whole arena at a glance. |

![Leaky vs honest, every leak](outputs/figures/06_arena_summary.png)

---

## How it works

The arena's ground truth is **set, not estimated**. Labels are drawn from a logistic model
whose Bayes-optimal accuracy we solve for in advance (`solve_beta`), so a correctly-fit
logistic classifier recovers the planted ceiling and nothing more. Any score above it is
leakage — and the **gap meter** (`leaky − honest`) reports exactly how much, in the metric's
own units. The leaks inflate the **cross-validation score** (the number practitioners report
and trust), which the honest, leak-free estimate then corrects.

```
src/
├── datasets/synthetic.py   # planted-ceiling generator (the ground truth)
├── leaks/                  # the five leaks, each with measure(config) -> LeakMeasurement
├── pipelines/              # leaky.py (obvious order) vs honest.py (the one rule)
├── evaluation/             # gap.py (the meter), detect.py (the checklist), comparison.py (harness)
└── visualisation.py        # the figures
app/streamlit_app.py        # leak toggles, gap meter, signal dial, audit view
tests/                      # inflation + recovery asserted against the planted ceiling
```

**Stack:** Python 3.11+, numpy, scipy, pandas, scikit-learn, matplotlib, plotly, streamlit,
pydantic — all open-source, all CPU. Managed with [`uv`](https://docs.astral.sh/uv/).

---

## Related projects

Part of a family of hands-on, CPU-only, from-scratch arenas by
[@Dima806](https://github.com/Dima806):

- **[cv_arena](https://github.com/Dima806/cv_arena)** — The sibling. The five ways
  cross-validation inflates your estimate by choosing the wrong *split*; this project is the
  companion on the *pipeline within* a correct split.
- **[feature_engineering_arena](https://github.com/Dima806/feature_engineering_arena)** —
  Feature-engineering transforms (including target-informed encodings) on data where the signal
  is planted — where this project's target-encoding leak comes from.
- **[boosting_arena](https://github.com/Dima806/boosting_arena)** — XGBoost vs LightGBM vs
  CatBoost across planted data regimes, including a target-encoding leakage trap.
- **[prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena)** —
  The same arena method (plant the truth, measure the error) applied to honest uncertainty ranges.
- **[feature_store_101](https://github.com/Dima806/feature_store_101)** — Point-in-time
  correctness as leakage prevention (this project's "leakage in feature stores" extension).
- **[scaling_arena](https://github.com/Dima806/scaling_arena)** — Seven feature-scaling
  strategies across model families — the preprocessing step notebook 02 puts inside the split.
- **[missing_data_imputation_arena](https://github.com/Dima806/missing_data_imputation_arena)** —
  Imputation strategies head-to-head, done honestly.
- **[regularization_101](https://github.com/Dima806/regularization_101)** — The idea that makes
  models generalize instead of memorize.

---

## License

[Apache-2.0](LICENSE).
