# Project: data_leakage_101

> Data leakage ARENA. We plant leaks **on purpose** and measure, in points of score, how much
> of a "great" result is fake. This file is the working guide for anyone (human or agent)
> touching the repo. Read it before editing code or notebooks.

---

## 1. Identity & thesis

An educational "101" portfolio project for data scientists. It plants data leakage — the single
most common reason a model looks brilliant in the notebook and collapses in production — then
**detects, measures, and fixes** each leak in pure scikit-learn on 2 CPU cores.

**Thesis:** a too-good **cross-validation** score is usually a *bug you wrote*, not model
quality. We plant a modest, *known* honest ceiling (0.72). The obvious-order pipeline reports
~0.99. Split-first + fit-in-fold + touch-test-once drops it back to ~0.72. **The gap is the
size of the lie, in points** (measured headline: leaky 99.5%, honest 71.6%, **+28 pts**).

**Deliverables:** 6 notebooks + a `src/` library + a Streamlit app, all runnable in a
2-CPU / 8 GB GitHub Codespace, no GPU. Sibling of `cv_arena` (that = which *split* is honest;
this = how the *pipeline inside a correct split* still lies).

---

## 2. Non-negotiables (read this twice)

- **Do NOT "fix" the leaky code.** `src/leaks/` and `src/pipelines/leaky.py` are the intentional
  counter-examples. The leak is the feature. If a linter or your instinct says "this fits before
  the split" — that is the point; keep it, don't repair it.
- **Measure, never assert by adjective.** Every claim is a number: `leaky − honest` in the
  metric's units. "Inflated" is not a result; "+27 points" is.
- **The leaks inflate the CROSS-VALIDATION score** — the number a practitioner reports and
  trusts — not a clean held-out score. (A random-split held-out test is itself leak-free; that
  is *why* the honest estimate uses one.) Keep this framing: leaky = the inflated CV score,
  honest = the leak-free estimate ≈ the planted ceiling.
- **THE RULE (the whole lesson):** *Split first. Fit every step that learns a parameter inside
  the training fold. Consult the test set exactly once.*
- **Everything deterministic.** All randomness flows from `config.seed`. A flaky test is a bug.
- **CPU-only, small, fast.** No GPU, no deep learning. Each notebook runs **< 3 minutes** on 2
  cores (all six together: ~80 s).

---

## 3. The five leaks (as built)

Each lives in `src/leaks/<name>.py` and exposes `measure(config) -> LeakMeasurement`. Magnitudes
are seed-42 CV accuracy and are asserted in `tests/`.

| # | Leak | Module | Mechanism (why the CV score inflates) | The fix | Gap |
|---|------|--------|---------------------------------------|---------|----:|
| 1 | Preprocessing before split | `preprocessing.py` | A learning step fit on all data before CV. **Unsupervised** (scaler/imputer) barely leaks (~0, `scaler_myth`). **Supervised** feature selection fit before the split leaks badly, especially p > n — the asserted `measure()` (ESL §7.10.2). | Every learning step inside the `Pipeline`, re-fit per fold. | +6 |
| 2 | Target encoding (no OOF) | `target_encoding.py` | A category encoded by its **whole-dataset** target mean; each validation row's value contains its own label (near-perfect for rare categories). | Out-of-fold / cross-fitted encoding (`honest_encoder()` = sklearn `TargetEncoder`). | +12 |
| 3 | Temporal (future info) | `temporal.py` | A feature knowable only **after** the outcome (`future` = noisy copy of `y`) → near-perfect. | Drop it; forward-chaining split for real time data. | +28 |
| 4 | Duplicates across split | `duplicates.py` | Near-duplicate rows straddle a plain K-fold; a **memorising** model (DecisionTree) is scored on its training twin. | Group-aware folds (`GroupKFold`) / dedupe before splitting. | +17 |
| 5 | Tuning on the test set | `test_set_tuning.py` | The max over many equivalent models scored on one small, repeatedly-consulted set — winner's curse. | Nested CV / a hold-out touched once. | +2¹ |

¹ The *slow* leak: small per run, grows with peeks (`tuning.trials=200`) and a smaller
consulted set (`tuning.consult_size=80`). The test asserts the **mean over seeds** (≈ +6).
Model note: leak 4 uses `DecisionTree` (it must memorise); all others use `LogisticRegression`,
which matches the planted linear Bayes boundary.

---

## 4. Repository structure & API

```
config/settings.yaml           # all knobs; one seed; planted ceiling (load via src.config.load_config)
src/
├── config.py                  # pydantic-settings models: ArenaConfig(seed, data, evaluation, leaks, tuning, wide)
├── datasets/synthetic.py      # solve_beta() + make_dataset()/make_wide_dataset() -> Dataset (planted ceiling)
├── leaks/*.py                 # each: measure(config) -> LeakMeasurement  (+ NaiveTargetEncoder, honest_encoder,
│                              #        scaler_myth, forward_chaining_splits, tuning_creep)
├── pipelines/
│   ├── common.py              # logistic(), memoriser(), numeric_transformer(), numeric_pipeline()
│   ├── honest.py              # build_honest_pipeline(), honest_score()  (dedup + GroupKFold, no future)
│   └── leaky.py               # leaky_score()  (obvious order; honours config.leaks switches)
├── evaluation/
│   ├── gap.py                 # LeakMeasurement (leaky, honest, ceiling, .gap, .gap_points), summarize()
│   ├── detect.py              # suspicious_features, duplicate_overlap, preprocessing_fit_before_split, test_set_consulted
│   └── comparison.py          # run_all_leaks(), showpiece(), audit()
├── visualisation.py           # readable Okabe–Ito figures (leaky=vermillion, honest=green, ceiling=dashed)
└── artifacts.py               # save_fig() -> outputs/figures/*.png, save_json() -> outputs/data/*.json
app/streamlit_app.py           # leak toggles, gap meter, signal dial, audit view
tests/                         # inflation + recovery asserted vs the planted ceiling (19 tests)
```

`src/` is importable as the top-level package `src` (e.g. `from src.datasets import make_dataset`),
installed **editable** by `uv sync`, so imports resolve from any cwd. **No `sys.path` hacks in
notebooks.**

---

## 5. How the ground truth is planted

Labels are drawn from a logistic model `y ~ Bernoulli(sigmoid(beta · z_std))` where `z` is a
linear combination of the informative features. `solve_beta(target)` bisects for the `beta`
whose Bayes accuracy equals the planted ceiling, so a correctly-fit logistic classifier recovers
it and no more. The generated frame also carries every leak's ingredient: a high-cardinality
`cat` (independent of `y`), a `future` column, duplicated rows sharing a `group` id, and missing
values. `Dataset.dedup()` returns the independent rows; `honest_score` uses them with `GroupKFold`.

---

## 6. Commands (Makefile)

`make setup` (first run) · `make test` · `make notebooks` · `make run` (Streamlit) · `make lab`
· `make lint` (ruff format + ruff check + ty) · `make ci` (sync + lint + test). Run project code
through the env: `uv run python ...`. **`make ci` must stay green.**

---

## 7. Conventions & gotchas

- **Determinism:** everything seeded from `config.seed`; tolerances in tests are explicit.
- **scikit-learn 1.10 in this env — do not reintroduce FutureWarnings:**
  - `LogisticRegression`: do **not** pass `C=` (deprecated → `alpha`). Default C is fine; just
    omit it (see `pipelines/common.logistic`).
  - `TargetEncoder`: do **not** pass `random_state=`/`shuffle=` (deprecated). Pass a seeded CV
    splitter as `cv=` for deterministic out-of-fold encoding (see `_OOF_CV`).
- **pandas 3 / numpy 2:** modern APIs only (`.map`, no `applymap`, copy-on-write).
- **Lint:** ruff (line-length 99; `E501`, `N803`, `N806` ignored so `X`/`Xtr` are allowed), ty on
  `src/`. Prefer `pathlib`. `__init__.py` re-exports are exempt from F401.
- **Packaging:** `[build-system]` = hatchling with `packages = ["src"]`; `uv sync` installs `src`
  editable. Keep `src/__init__.py` present so the build target is valid.
- **Config:** never hard-code a seed, size, ceiling, or leak toggle — read `config/settings.yaml`
  via `load_config()`.
- **Tests:** two assertions per leak — *inflation* (leaky > honest by a margin) and *recovery*
  (honest ≈ planted ceiling), plus detectors and smoke tests. Keep them seeded and fast.

---

## 8. Notebooks & artifacts

- Six notebooks, seeded, **< 3 min each**, executed in place (they carry their outputs). Build
  them with the generator in scratch if regenerating; `make notebooks` re-executes them.
- **Every figure → `outputs/figures/<NN_name>.png`** (via `save_fig`); **every number/claim →
  `outputs/data/<NN_name>.json`** (via `save_json`). These feed the Medium article and the app.
- **Hard cap: ≤ 19 images total.** Current count: **14**. If you add a figure, stay under 19.
- Figures must be **readable**: large fonts, value labels, colourblind-safe palette. After
  changing a plot, render the PNG and look at it before committing.
- Arc: `01` showpiece (all leaks → 99%) → `02` preprocessing → `03` target encoding →
  `04` future + duplicate → `05` test-set tuning → `06` leak-proof pipeline + detectors.

---

## 9. Success criteria

Each leak's inflation asserted; each fix's recovery to the planted ceiling asserted; each
detector fires on its leak; `make lint` and `make test` pass with zero errors; every notebook
runs < 3 min on 2 CPU, no GPU. (Optional, not yet built: a real-data demo of the temporal and
duplicate leaks on an open dataset.)

---

## 10. Related projects (by @Dima806)

Companion arenas, cross-linked in the README: **cv_arena** (the honest *split* — the direct
sibling), **feature_engineering_arena** (target-informed encodings), **boosting_arena** (a
planted target-encoding leakage trap), **prediction_intervals_arena** (the arena method),
**feature_store_101** (point-in-time correctness), **scaling_arena** / **missing_data_imputation_arena**
(the preprocessing steps, done honestly), **regularization_101** (generalize vs memorize).

---

## 11. Token rules (how to work here)

- **Caveman mode: ON.** Code-first, dense, minimal prose. This file is a detailed *reference*;
  your *responses and commit messages* stay terse.
- `/compact` at notebook boundaries.
- The PRD lives in `.llm/PRD_data_leakage_101.md` (git-ignored, context only) — don't restate it.
