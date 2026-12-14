"""Helper functions for the ISL 533 HW2 employee-churn notebook (main.ipynb).

Everything that is reused across notebook sections lives here: loading/cleaning,
feature engineering, the model zoo, cross-validated evaluation, nested Bayesian
(Optuna/TPE) tuning, the genetic algorithm and the corrected resampled t-test.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
TARGET = "churn"

# ---------------------------------------------------------------- loading & cleaning
COLUMNS = {"cinsiyet": "gender", "yas": "age", "cocuksayisi": "children", "medenidurum": "marital",
           "egitimdurumu": "education", "sehir": "city", "trend": "trend", "ortalama": "avg_sales",
           "cv": "cv", "ayrilmadurumu": TARGET}
GENDER = {"Kadin": "Female", "Erkek": "Male"}
MARITAL = {"Bekar": "Single", "Evli": "Married"}
# "ilkokul" is the only lower-case label in the raw file -> harmonised here
EDUCATION = {"ilkokul": "Primary", "İlkokul": "Primary", "Ortaokul": "Middle school", "Lise": "High school",
             "Yüksekokul": "Associate", "Üniversite": "University"}
EDU_ORDER = {"Primary": 1, "Middle school": 2, "High school": 3, "Associate": 4, "University": 5}
CITY = {"ISTANBUL": "Istanbul", "ANKARA": "Ankara", "IZMIR": "Izmir", "BURSA": "Bursa", "DIGER": "Other"}
CITIES = list(CITY.values())


def load_data(path: str = "employee_churn.csv") -> pd.DataFrame:
    """Read the original Ninova file (semicolon separated, Latin-1) and translate labels to English."""
    df = pd.read_csv(path, sep=";", encoding="latin-1").rename(columns=COLUMNS)
    df["gender"] = df.gender.map(GENDER)
    df["marital"] = df.marital.map(MARITAL)
    df["education"] = df.education.map(EDUCATION)
    df["city"] = df.city.map(CITY)
    assert df.notna().all().all(), "unmapped category label"
    return df


# ---------------------------------------------------------------- feature engineering
def encode_raw(df: pd.DataFrame) -> pd.DataFrame:
    """The 9 original attributes, numerically encoded (binary, ordinal, one-hot city)."""
    X = pd.DataFrame(index=df.index)
    X["female"] = (df.gender == "Female").astype(int)
    X["age"] = df.age
    X["children"] = df.children
    X["married"] = (df.marital == "Married").astype(int)
    X["education"] = df.education.map(EDU_ORDER)
    for c in CITIES:
        X[f"city_{c}"] = (df.city == c).astype(int)
    X["trend"] = df.trend
    X["avg_sales"] = df.avg_sales
    X["cv"] = df.cv
    return X


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Raw encoding + domain features.

    All transformations are row-wise with fixed constants (no statistics learned from
    the data), so they can be computed before cross-validation without leakage.
    """
    X = encode_raw(df)
    X["log_avg_sales"] = np.log1p(df.avg_sales)                       # removes heavy right/left skew
    X["rel_trend"] = (df.trend / df.avg_sales).clip(-2, 2)           # un-rounded version of `cv`
    X["slog_trend"] = np.sign(df.trend) * np.log1p(df.trend.abs())   # signed log of the trend
    X["abs_rel_trend"] = X.rel_trend.abs()                           # instability of the sales path
    X["declining"] = (df.trend < 0).astype(int)
    X["log_projected_sales"] = np.log1p((df.avg_sales + df.trend).clip(lower=0))  # level after one more month
    X["low_sales"] = (df.avg_sales < 25_000).astype(int)             # bottom ~10 % of performers
    X["has_children"] = (df.children > 0).astype(int)
    X["age_x_log_sales"] = df.age * X.log_avg_sales / 10             # experience x performance interaction
    return X


# ---------------------------------------------------------------- models
def scaled(model):
    return make_pipeline(StandardScaler(), model)


def base_models(seed: int = SEED) -> dict:
    """Default-parameter model zoo (classical learners + bagging/boosting ensembles)."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        "Logistic Regression": scaled(LogisticRegression(max_iter=2000)),
        "Naive Bayes": scaled(GaussianNB()),
        "KNN": scaled(KNeighborsClassifier()),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "SVM (RBF)": scaled(SVC(probability=True, random_state=seed)),
        "Random Forest": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed),
        "XGBoost": XGBClassifier(random_state=seed, n_jobs=4, eval_metric="logloss"),
        "LightGBM": LGBMClassifier(random_state=seed, verbose=-1, n_jobs=4),
        "CatBoost": CatBoostClassifier(random_seed=seed, verbose=0, thread_count=4),
    }


# ---------------------------------------------------------------- evaluation
def outer_cv(seed: int = SEED) -> StratifiedKFold:
    """The single 5-fold split used for EVERY model so that fold scores are paired."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def scores(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {"Accuracy": accuracy_score(y_true, pred), "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "Balanced acc.": balanced_accuracy_score(y_true, pred), "ROC AUC": roc_auc_score(y_true, proba)}


def _fit_fold(model, X, y, tr, te):
    m = clone(model).fit(X.iloc[tr], y.iloc[tr])
    return te, m.predict_proba(X.iloc[te])[:, 1]


def cv_evaluate(model, X: pd.DataFrame, y: pd.Series, cv=None, n_jobs: int = 5):
    """5-fold CV -> (per-fold metric table, out-of-fold churn probabilities)."""
    cv = cv or outer_cv()
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_fold)(model, X, y, tr, te) for tr, te in cv.split(X, y))
    oof = np.zeros(len(y))
    folds = []
    for te, p in out:
        oof[te] = p
        folds.append(scores(y.iloc[te], p))
    return pd.DataFrame(folds), oof


def summarise(fold_tables: dict, metrics=("Accuracy", "Precision", "Recall", "F1", "ROC AUC")) -> pd.DataFrame:
    """{model: per-fold table} -> 'mean ± std' table sorted by AUC."""
    rows = {}
    for name, t in fold_tables.items():
        rows[name] = {m: t[m].mean() for m in metrics} | {f"{m} sd": t[m].std() for m in metrics}
    res = pd.DataFrame(rows).T.sort_values("ROC AUC", ascending=False)
    return res


def pretty(summary: pd.DataFrame, metrics=("Accuracy", "Precision", "Recall", "F1", "ROC AUC")) -> pd.DataFrame:
    return pd.DataFrame({m: [f"{a:.3f} ± {s:.3f}" for a, s in zip(summary[m], summary[f"{m} sd"])]
                         for m in metrics}, index=summary.index)


# ---------------------------------------------------------------- nested Bayesian optimisation (Optuna TPE)
def search_spaces():
    """name -> (suggest(trial) -> params, build(params, seed) -> estimator)."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    def lr(t):
        return {"C": t.suggest_float("C", 1e-3, 100, log=True), "l1_ratio": t.suggest_categorical("l1_ratio", [0.0, 1.0])}

    def svm(t):
        return {"C": t.suggest_float("C", 1e-2, 100, log=True), "gamma": t.suggest_float("gamma", 1e-4, 1, log=True)}

    def rf(t):
        return {"n_estimators": t.suggest_int("n_estimators", 200, 800, step=100),
                "max_depth": t.suggest_int("max_depth", 3, 20),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 20),
                "max_features": t.suggest_float("max_features", 0.2, 1.0),
                "class_weight": t.suggest_categorical("class_weight", [None, "balanced"])}

    def xgb(t):
        return {"n_estimators": t.suggest_int("n_estimators", 50, 800),
                "learning_rate": t.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 20, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "gamma": t.suggest_float("gamma", 1e-3, 5, log=True)}

    def lgbm(t):
        return {"n_estimators": t.suggest_int("n_estimators", 50, 800),
                "learning_rate": t.suggest_float("learning_rate", 5e-3, 0.3, log=True),
                "num_leaves": t.suggest_int("num_leaves", 4, 64, log=True),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 80),
                "subsample": t.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}

    def cat(t):
        return {"iterations": t.suggest_int("iterations", 100, 600, step=50),
                "learning_rate": t.suggest_float("learning_rate", 1e-2, 0.3, log=True),
                "depth": t.suggest_int("depth", 3, 7),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
                "random_strength": t.suggest_float("random_strength", 1e-2, 10, log=True)}

    return {
        "Logistic Regression": (lr, lambda p, s: scaled(LogisticRegression(solver="liblinear", max_iter=5000, **p))),
        "SVM (RBF)": (svm, lambda p, s: scaled(SVC(probability=True, random_state=s, **p))),
        "Random Forest": (rf, lambda p, s: RandomForestClassifier(random_state=s, n_jobs=2, **p)),
        "XGBoost": (xgb, lambda p, s: XGBClassifier(random_state=s, n_jobs=2, eval_metric="logloss", **p)),
        "LightGBM": (lgbm, lambda p, s: LGBMClassifier(random_state=s, verbose=-1, n_jobs=2, **p)),
        "CatBoost": (cat, lambda p, s: CatBoostClassifier(random_seed=s, verbose=0, thread_count=2, **p)),
    }


def _tune_one_fold(suggest, build, X, y, tr, te, n_trials, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)

    def objective(trial):
        return cross_val_score(build(suggest(trial), seed), Xtr, ytr, cv=inner, scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = {k: v for k, v in study.best_params.items()}
    if "subsample" in best and "num_leaves" in best:
        best["subsample_freq"] = 1
    model = build(best, seed).fit(Xtr, ytr)
    return te, model.predict_proba(X.iloc[te])[:, 1], best, study.best_value


def nested_optuna(name, X, y, n_trials=40, cv=None, seed=SEED):
    """Nested CV: TPE search on 3 inner folds of each outer training set, evaluation on the outer fold.

    Returns (per-fold metrics, out-of-fold probabilities, list of best params per outer fold, inner AUCs)."""
    suggest, build = search_spaces()[name]
    cv = cv or outer_cv(seed)
    out = Parallel(n_jobs=5)(delayed(_tune_one_fold)(suggest, build, X, y, tr, te, n_trials, seed + i)
                             for i, (tr, te) in enumerate(cv.split(X, y)))
    oof = np.zeros(len(y))
    folds, params, inner = [], [], []
    for te, p, best, val in out:
        oof[te] = p
        folds.append(scores(y.iloc[te], p))
        params.append(best)
        inner.append(val)
    return pd.DataFrame(folds), oof, params, inner


# ---------------------------------------------------------------- genetic algorithm: feature subset + LightGBM hyper-parameters
GA_GENES = {  # name: (low, high, log-scale, integer)
    "n_estimators": (50, 800, False, True),
    "learning_rate": (5e-3, 0.3, True, False),
    "num_leaves": (4, 64, True, True),
    "min_child_samples": (5, 80, False, True),
    "subsample": (0.5, 1.0, False, False),
    "colsample_bytree": (0.4, 1.0, False, False),
    "reg_lambda": (1e-3, 10, True, False),
}


def _decode(genes: np.ndarray) -> dict:
    p = {}
    for g, (name, (lo, hi, log, integer)) in zip(genes, GA_GENES.items()):
        v = np.exp(np.log(lo) + g * (np.log(hi) - np.log(lo))) if log else lo + g * (hi - lo)
        p[name] = int(round(v)) if integer else float(v)
    p["subsample_freq"] = 1
    return p


def _ga_model(params, seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(random_state=seed, verbose=-1, n_jobs=2, **params)


def genetic_search(X: pd.DataFrame, y: pd.Series, pop_size=24, generations=15, seed=SEED,
                   p_cx=0.8, elite=2, size_penalty=0.002):
    """Real/binary-coded GA. Chromosome = [feature mask (n_features bits) | 7 hyper-parameter genes in [0,1]].

    Fitness = 3-fold CV ROC AUC on the given (outer-training) data minus a small penalty per selected
    feature (parsimony). Tournament selection (k=3), uniform crossover, bit-flip + Gaussian mutation, elitism.
    Returns (best mask, best params, history of best/mean fitness per generation)."""
    rng = np.random.default_rng(seed)
    n_feat, n_hp = X.shape[1], len(GA_GENES)
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    cache: dict = {}

    def fitness(ch):
        key = tuple(np.round(ch, 3))
        if key not in cache:
            mask = ch[:n_feat] > 0.5
            if mask.sum() == 0:
                cache[key] = 0.0
            else:
                auc = cross_val_score(_ga_model(_decode(ch[n_feat:]), seed), X.loc[:, mask], y, cv=inner,
                                      scoring="roc_auc").mean()
                cache[key] = auc - size_penalty * mask.sum()
        return cache[key]

    pop = np.hstack([(rng.random((pop_size, n_feat)) < 0.7).astype(float), rng.random((pop_size, n_hp))])
    fit = np.array([fitness(c) for c in pop])
    history = []
    for _ in range(generations):
        history.append((fit.max(), fit.mean()))
        order = np.argsort(-fit)
        children = [pop[i].copy() for i in order[:elite]]                   # elitism
        while len(children) < pop_size:
            parents = []
            for _ in range(2):                                              # tournament selection
                idx = rng.choice(pop_size, 3, replace=False)
                parents.append(pop[idx[np.argmax(fit[idx])]])
            a, b = parents
            if rng.random() < p_cx:                                         # uniform crossover
                m = rng.random(len(a)) < 0.5
                a = np.where(m, a, b)
            child = a.copy()
            flip = rng.random(n_feat) < 1.0 / n_feat                        # bit-flip mutation (mask)
            child[:n_feat][flip] = 1 - child[:n_feat][flip]
            mut = rng.random(n_hp) < 0.3                                    # Gaussian mutation (hyper-params)
            child[n_feat:][mut] = np.clip(child[n_feat:][mut] + rng.normal(0, 0.15, mut.sum()), 0, 1)
            children.append(child)
        pop = np.array(children)
        fit = np.array([fitness(c) for c in pop])
    history.append((fit.max(), fit.mean()))
    best = pop[np.argmax(fit)]
    return best[:n_feat] > 0.5, _decode(best[n_feat:]), np.array(history)


def _ga_one_fold(X, y, tr, te, seed, **kw):
    mask, params, hist = genetic_search(X.iloc[tr], y.iloc[tr], seed=seed, **kw)
    model = _ga_model(params, seed).fit(X.iloc[tr].loc[:, mask], y.iloc[tr])
    return te, model.predict_proba(X.iloc[te].loc[:, mask])[:, 1], mask, params, hist


def nested_ga(X, y, cv=None, seed=SEED, **kw):
    cv = cv or outer_cv(seed)
    out = Parallel(n_jobs=5)(delayed(_ga_one_fold)(X, y, tr, te, seed + i, **kw)
                             for i, (tr, te) in enumerate(cv.split(X, y)))
    oof = np.zeros(len(y))
    folds, masks, params, hists = [], [], [], []
    for te, p, mask, prm, hist in out:
        oof[te] = p
        folds.append(scores(y.iloc[te], p))
        masks.append(mask)
        params.append(prm)
        hists.append(hist)
    return pd.DataFrame(folds), oof, masks, params, hists


# ---------------------------------------------------------------- statistics
def corrected_ttest(a, b, n_train: int, n_test: int):
    """Nadeau & Bengio (2003) corrected resampled t-test for paired CV scores (k-fold, k-1 df)."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1) * (1 / k + n_test / n_train)
    t = d.mean() / np.sqrt(var) if var > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


# ---------------------------------------------------------------- ensembles of tuned models (voting / stacking)
def _ensemble_fold(members, X, y, tr, te, kind, seed):
    from sklearn.ensemble import StackingClassifier, VotingClassifier
    if kind == "voting":
        model = VotingClassifier(members, voting="soft")
    else:
        model = StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000),
                                   cv=StratifiedKFold(5, shuffle=True, random_state=seed), stack_method="predict_proba")
    model.fit(X.iloc[tr], y.iloc[tr])
    return te, model.predict_proba(X.iloc[te])[:, 1]


def nested_ensemble(tuned_params: dict, X, y, kind="voting", cv=None, seed=SEED):
    """Combine the models tuned in each outer fold (their fold-specific best params) -> soft voting or stacking.

    tuned_params: {model name: [best params of outer fold 1..5]} from `nested_optuna`. No outer-test data is used
    for tuning or for the meta-learner, so the estimate stays unbiased."""
    spaces = search_spaces()
    cv = cv or outer_cv(seed)
    jobs = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        members = [(n, spaces[n][1](p[i], seed)) for n, p in tuned_params.items()]
        jobs.append(delayed(_ensemble_fold)(members, X, y, tr, te, kind, seed))
    out = Parallel(n_jobs=5)(jobs)
    oof = np.zeros(len(y))
    folds = []
    for te, p in out:
        oof[te] = p
        folds.append(scores(y.iloc[te], p))
    return pd.DataFrame(folds), oof
