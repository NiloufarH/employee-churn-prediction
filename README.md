# ISL 533 – HW2: Predicting Sales-Representative Churn

Classification models that predict which sales representatives of a retail chain will leave, built with Python and
validated with **stratified 5-fold cross-validation** (nested for all tuned models). The data is `employee_churn.csv`:
1,187 reps, 9 attributes and the target `churn`.

## Files

| File | Content |
|---|---|
| `main.ipynb` | the full analysis: EDA → feature engineering → models → tuning → ensembles → comparison → interpretation → management decision (executed, with outputs) |
| `churn_lib.py` | reusable code: loading/cleaning, feature engineering, model zoo, CV evaluation, nested Optuna tuning, genetic algorithm, ensembles, corrected t-test |
| `employee_churn.csv` | original data (`;`-separated, Latin-1) |
| `requirements.txt` | Python packages |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace main.ipynb     # ~16 min on 16 cores
```

## Method

1. **Pre-processing**:
   * translate labels and fix the lower-case `ilkokul` level;
   * encode the attributes (binary, ordinal education, one-hot city);
   * run an outlier analysis, which concludes the outliers are informative and should be kept;
   * apply log and signed-log transforms;
   * scale inside the CV pipeline.
2. **Feature engineering**:
   * 9 domain features, including the relative trend, its absolute value, log sales and projected sales;
   * Mann-Whitney and chi-square tests;
   * GA-based feature selection.
   * *Data finding:* the attribute `cv` is not a coefficient of variation. 99.9 % of rows satisfy
     `cv = round(trend / avg_sales, 2)`, so it is the relative sales trend.
3. **Hyper-parameter optimisation** inside **nested CV** (3-fold inner CV on each outer training fold):
   * **Bayesian optimisation** (Optuna TPE, 40 trials) for LR, SVM, RF, XGBoost, LightGBM and CatBoost;
   * a custom **genetic algorithm** that jointly selects features and tunes LightGBM.
4. **Ensembles**:
   * bagging (RF, Extra Trees) and boosting (AdaBoost, GBM, XGBoost, LightGBM, CatBoost);
   * soft **voting** and **stacking** of the tuned models.
5. **Comparison**:
   * Friedman test and the Nadeau–Bengio corrected resampled t-test;
   * comparison with Pekel Ozmen & Ozcan (2022) and Erden et al. (2024);
   * permutation importance and partial dependence;
   * a cost-based decision threshold, gains curve and risk tiers.

## Main results (outer 5-fold mean)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **CatBoost (TPE-tuned)** | **0.752** | 0.785 | 0.802 | **0.793** | **0.813** |
| XGBoost (TPE-tuned) | 0.752 | 0.784 | 0.802 | 0.792 | 0.812 |
| Stacking of tuned models | 0.752 | 0.785 | 0.799 | 0.792 | 0.812 |
| Soft voting of tuned models | 0.744 | 0.786 | 0.781 | 0.783 | 0.811 |
| LightGBM (GA: ~4 features + tuning) | 0.738 | 0.765 | 0.805 | 0.784 | 0.798 |
| Decision Tree (default) | 0.654 | 0.716 | 0.689 | 0.702 | 0.646 |
| *Majority class* | *0.591* | | | | |
| Erden et al. (2024), CatBoost, 80/20 split + 5-fold CV | 0.755 | – | – | 0.794 | 0.745† |
| Pekel Ozmen & Ozcan (2022), ECDT-GRID, 70/30 split | 0.798* | 0.479 | 0.836 | 0.609 | – |

\* These metrics cannot all come from one confusion matrix on a 356-record test set (see §8 of the notebook).

† Computed from hard 0/1 predictions; the paper's ROC curve (Fig. 2) shows CatBoost AUC ≈ 0.83 on its test set.

**Takeaways**

* The top models cannot be separated statistically. Tuned CatBoost is recommended as the simplest of them.
* Churn is driven by **sales dynamics**: large month-to-month swings in either direction and a low sales level.
* Age and working in Istanbul matter less. Gender, education and marital status matter little once performance is known.
* §10 of the notebook turns the churn probabilities into a cost-based retention policy.
