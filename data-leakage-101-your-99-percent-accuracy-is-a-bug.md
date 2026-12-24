# Data Leakage 101: Your 99% Accuracy Is a Bug You Wrote

I planted a 72% ceiling, then wrote a pipeline that reported 99.5%. The 28 points in between are leakage.

You have met this model. It scored in the high nineties in cross-validation, then performed like a coin flip in production. The post-mortem blamed overfitting, or bad luck. When a score that high collapses that fast, it is usually data leakage, and nobody catches it in the notebook because leakage does not raise an error: the code runs clean and the number looks great.

Data leakage is information reaching the model during training that it would not have at prediction time: a value from the future, a statistic from the test rows, or a label (the answer you are predicting) that slipped into a feature (an input column). The model leans on it and the score rewards it. At prediction time the value is gone. Cross-validation, which scores a model by splitting the rows into folds and testing on each fold in turn, is supposed to catch this. It does not: it reproduces whatever setup you hand it, so a leak already in your features, your encodings, or the way rows fall across folds survives untouched.

**A too-good cross-validation score is usually not a good model. It is a bug you wrote.**

To show that in numbers, I built a small arena where I set the truth myself instead of estimating it. The labels come from a formula whose best accuracy I solved for in advance, so I know what an honest model is worth before I train one: here, plain logistic regression reaches 72 percent and no further. Each label is 0 or 1, so accuracy is the share guessed right. Then I plant five leaks and measure the gap each opens between the leaky and honest scores of the same pipeline. Every number is seeded, checked by the repo's tests, and runs on two CPU cores.

![01_headline_99_vs_72.png](outputs/figures/01_headline_99_vs_72.png)

The two pipelines use the same model on the same rows; they differ only in discipline. The leaky one scales the features, encodes the categories by their average label, keeps a very predictive column, then cross-validates. The honest one splits first, fits every learning step on the training part only, drops the column it could not have known, keeps related rows together, and reads the test set once. Leaky claims 99.5 percent; honest lands at 71.6.

## The five ways it sneaks in

The showpiece stacks five leaks: preprocessing fit before the split, target encoding without out-of-fold means, a column from the future, duplicate rows split across folds, and tuning on the test set. One at a time, each buys a different number of points, meaning percentage points of accuracy.

![01_gap_bars.png](outputs/figures/01_gap_bars.png)

A future column is worth almost 28 points by itself, nearly the whole showpiece gap. The five do not add up: stacked, they saturate near 100, and the biggest leak swamps the rest. Tuning, the slowest, is worth a couple.

## Preprocessing before the split

This is the leak everyone half-remembers as "do not fit the scaler on the test set," and it is the one that barely matters, so the dangerous version slips past unnoticed. Fit a scaler and an imputer (rescale columns, fill missing values) on the whole dataset before the split, then cross-validate, and the score moves two hundredths of a point, 71.74 fitting in-fold versus 71.72 before the split: on a random split a scaler learns almost the same statistics either way. The damage comes instead from any step that learns from data outside the fold, and it grows with how much that step leans on the labels. Swap the scaler for label-based feature selection, with more columns than rows (406 columns, 250 rows), and the same mistake turns dangerous.

![02_selection_leak.png](outputs/figures/02_selection_leak.png)

Pick the ten columns most correlated with the label using all the data, then cross-validate: 73.6 percent. Do the selection inside each fold instead: 67.2. Honest lands below 72 here only because picking ten columns out of 406 using only 250 rows is genuinely hard; the leak is the gap between the two numbers on the same data, not the distance to the ceiling. Every fold was scored on columns chosen with its own labels. **The fix is structural: put every step that learns a parameter inside the pipeline, so it refits on each training fold and never sees the rows it will be judged on.**

## Target encoding, the silent leak

Target encoding replaces a category with the average label for that category. It is effective and common, and one of the places leakage most often hides, because the feature is built out of the labels.

The arena has 2500 categories over 5000 deduplicated rows, so a category holds about two rows on average, and its average label is pulled toward the row's own answer, fed back in as a feature. The category here is independent of the target and carries no signal, so an honest encoding should find nothing.

![03_encoded_distributions.png](outputs/figures/03_encoded_distributions.png)

On the left, the naive encoding over all the rows pulls the two classes apart, class means 0.29 and 0.72: it has memorized the labels, and cross-validating on it reports 83.3 percent against the honest 71.7. On the right, the out-of-fold encoding uses only the other folds for each row, so a row never sees itself, and the classes land on top of each other at 0.51 and 0.50. **Any feature built from the target has to be built out of fold, or it is just the label under a new name.**

## The future and the duplicate

The next two do not look like leaks. The first is a column you could only know after the outcome, here a noisy copy of the label. In real data it is a status field set after the outcome, or an aggregate that includes what you predict.

![04_future_feature.png](outputs/figures/04_future_feature.png)

Split by class, the two distributions barely overlap. When one column separates the classes this cleanly, something is wrong. Keep it and the score goes to 99.3 percent; drop it and you are back at 71.7, a swing of 27.6 points. It has no clever repair: fitting it inside the fold changes nothing, because the value is not there at prediction time. The only fix is to drop it, which means recognizing it. Ask of every column: could I know this when I need the prediction?

The second leak hides in the rows. Real datasets are full of near-duplicates: the same customer twice, a record and its correction, rows logged more than once. In the arena about 52 percent of rows have a near-twin.

![04_duplicate_gap.png](outputs/figures/04_duplicate_gap.png)

A plain split scatters twins across folds, so a model that can memorize rows, here an unbounded decision tree, is tested on rows it already trained on. That scores 78.7 percent; keep the twins together with a group-aware split and it scores 61.3. Honest sits below 72 because the tree overfits, memorizing the quirks of its training rows instead of the pattern; the gap between the two, on the same model, is the leak, 17 points. Deduplicate before splitting, or split by group, then check that related rows really are independent.

## Tuning on the test set

The last leak is the slow one. Every time you choose a model, a threshold, or a feature set by its score on the test set, you spend a little of that set's independence.

![05_tuning_creep.png](outputs/figures/05_tuning_creep.png)

Fit many equally good models, score each on the same small test set, and report the best so far: the number climbs with every peek, drifting above the score the models actually earn. The winner is chosen by luck, and the maximum of many noisy scores is biased upward. Over four seeds the inflation averages 2.7 points; on one it reached 7. The effect is small per peek, which is why people keep peeking. Decide in advance how many times you will open the test set, make it one, and tune with nested cross-validation, which keeps the test set untouched.

## Not everything good is fake

Not every high score is fake; the move is to measure a suspicious one against an honest baseline. The planted ceiling is real, and a clean pipeline hits it.

![01_signal_dial.png](outputs/figures/01_signal_dial.png)

Turn up the real signal and the honest score climbs with it, tracking the ceiling. The leak sits on top as a near-constant surcharge of points nobody earned. A score far above what the problem allows is a reason to go hunting for a bug. **Close the gap, and what is left is the model you actually have.**

## The one rule

Five leaks, one rule. **Split first. Fit every step that learns a parameter inside the training fold. Build any feature from the target out of fold. Consult the test set exactly once.** Written as a scikit-learn pipeline, the leak-free version is the simpler one to reason about, because the pipeline does the in-fold refitting for you.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder

honest = Pipeline([
    ("prepare", ColumnTransformer([
        ("numeric",  impute_then_scale, numeric_cols),  # refit on each training fold
        ("category", TargetEncoder(cv=5), ["cat"]),      # encoded out of fold
    ])),
    ("model", LogisticRegression()),
])
# evaluate with group-aware folds on deduplicated rows, and read the test set once
```

Because discipline slips, here is a checklist for any pipeline. On a fully leaky setup every one of these fires.

![06_detector_audit.png](outputs/figures/06_detector_audit.png)

- A single column that predicts almost perfectly on its own: ask whether you could know it at prediction time.
- Rows that are exact or near duplicates: deduplicate, or split by group.
- A learning step, or any feature built from the target, fit outside the split: move it inside the pipeline and cross-fit it out of fold.
- A test score read more than once during selection: nest the selection, or hold out once.

Run the list before you trust the number. A model like that was never unlucky; it was leaking, and the gap was there to measure.

https://github.com/Dima806/data_leakage_101

Companion projects. Which cross-validation split tells the truth:

https://github.com/Dima806/cv_arena

Target encoding as a feature-quality question:

https://github.com/Dima806/feature_engineering_arena

The same planted-truth method on three boosting libraries:

https://github.com/Dima806/boosting_arena

Honest uncertainty ranges on a prediction:

https://github.com/Dima806/prediction_intervals_arena

Point-in-time correctness in the data layer:

https://github.com/Dima806/feature_store_101

Tags: Machine Learning, Data Science, Cross Validation, Model Evaluation, Python

## References

1. Kaufman, Rosset, Perlich and Stitelman, Leakage in Data Mining (2012), ACM TKDD
2. Kapoor and Narayanan, Leakage and the Reproducibility Crisis in ML-Based Science (2023), Patterns
3. Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (2009), section 7.10.2
4. Varma and Simon, Bias in Error Estimation When Using Cross-Validation for Model Selection (2006), BMC Bioinformatics
5. Cawley and Talbot, On Over-fitting in Model Selection (2010), JMLR
