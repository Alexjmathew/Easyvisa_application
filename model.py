"""
Enhanced Visa Prediction Model
================================
- XGBoost, LightGBM, CatBoost (Optuna-tuned)
- TabNet deep learning model
- Two-level stacking ensemble
- SMOTE class balancing
- Full evaluation metrics
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from datetime import date

# Sklearn
from sklearn.preprocessing import (OneHotEncoder, StandardScaler,
                                   OrdinalEncoder, PowerTransformer, LabelEncoder)
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Advanced boosting models
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Optuna for hyperparameter tuning
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# SMOTE for class balancing
from imblearn.over_sampling import SMOTE

# TabNet
from pytorch_tabnet.tab_model import TabNetClassifier


# ─────────────────────────────────────────────
#  Preprocessing setup
# ─────────────────────────────────────────────
OR_COLUMNS  = ['has_job_experience', 'requires_job_training',
                'full_time_position', 'education_of_employee']
OH_COLUMNS  = ['continent', 'unit_of_wage', 'region_of_employment']
POWER_COLS  = ['no_of_employees', 'company_age']
SCALE_COLS  = ['prevailing_wage']


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("OneHot",    OneHotEncoder(handle_unknown='ignore', sparse_output=False), OH_COLUMNS),
            ("Ordinal",   OrdinalEncoder(),                                             OR_COLUMNS),
            ("PowerTrans",PowerTransformer(method='yeo-johnson'),                       POWER_COLS),
            ("Scale",     StandardScaler(),                                             SCALE_COLS),
        ],
        remainder='drop'
    )


# ─────────────────────────────────────────────
#  Optuna objective functions
# ─────────────────────────────────────────────
def objective_xgb(trial, X, y):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "use_label_encoder": False,
        "eval_metric":       "logloss",
        "random_state":      42,
        "n_jobs":            -1,
    }
    clf = XGBClassifier(**params)
    scores = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def objective_lgbm(trial, X, y):
    params = {
        "n_estimators":  trial.suggest_int("n_estimators", 200, 800),
        "max_depth":     trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":    trial.suggest_int("num_leaves", 20, 200),
        "subsample":     trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "reg_alpha":     trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":    trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "random_state":  42,
        "n_jobs":        -1,
        "verbose":       -1,
    }
    clf = LGBMClassifier(**params)
    scores = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def objective_catboost(trial, X, y):
    params = {
        "iterations":    trial.suggest_int("iterations", 200, 800),
        "depth":         trial.suggest_int("depth", 4, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        "random_strength":     trial.suggest_float("random_strength", 1e-8, 10.0, log=True),
        "random_state":  42,
        "verbose":       False,
    }
    clf = CatBoostClassifier(**params)
    scores = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def objective_rf(trial, X, y):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600),
        "max_depth":         trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        "random_state":      42,
        "n_jobs":            -1,
    }
    clf = RandomForestClassifier(**params)
    scores = cross_val_score(clf, X, y, cv=3, scoring="roc_auc", n_jobs=-1)
    return scores.mean()


def tune_model(objective_fn, X, y, n_trials=30, name="model"):
    print(f"\n[Optuna] Tuning {name} ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda trial: objective_fn(trial, X, y),
                   n_trials=n_trials, show_progress_bar=False)
    print(f"  ✓ Best ROC-AUC: {study.best_value:.4f}  params: {study.best_params}")
    return study.best_params


# ─────────────────────────────────────────────
#  TabNet wrapper helper
# ─────────────────────────────────────────────
def train_tabnet(X_train, y_train, X_val, y_val):
    print("\n[TabNet] Training deep learning model...")
    clf = TabNetClassifier(
        n_d=32, n_a=32,
        n_steps=5,
        gamma=1.5,
        n_independent=2, n_shared=2,
        seed=42,
        verbose=0,
    )
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric=["auc"],
        max_epochs=100,
        patience=15,
        batch_size=1024,
        virtual_batch_size=128,
        drop_last=False,
    )
    print(f"  ✓ TabNet trained. Best val AUC: "
          f"{max(clf.history['val_0_auc']):.4f}")
    return clf


# ─────────────────────────────────────────────
#  Main training function
# ─────────────────────────────────────────────
def train_and_save_model():
    print("=" * 60)
    print("  Enhanced Visa Prediction Model Training")
    print("=" * 60)

    # ── 1. Load & engineer features ──────────────────────────────
    print("\n[1/6] Loading data...")
    df = pd.read_csv('EasyVisa.csv')
    current_year = date.today().year
    df['company_age'] = current_year - df['yr_of_estab']
    df.drop(['case_id', 'yr_of_estab'], axis=1, inplace=True)
    print(f"  ✓ Loaded {len(df):,} rows, shape: {df.shape}")

    X_raw = df.drop('case_status', axis=1)
    y_raw = (df['case_status'] == 'Denied').astype(int)

    # ── 2. Preprocess ────────────────────────────────────────────
    print("\n[2/6] Preprocessing features...")
    preprocessor = build_preprocessor()
    X_processed = preprocessor.fit_transform(X_raw)

    # ── 3. SMOTE balancing ───────────────────────────────────────
    print("\n[3/6] Applying SMOTE for class balancing...")
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_processed, y_raw)
    unique, counts = np.unique(y_balanced, return_counts=True)
    print(f"  ✓ After SMOTE: {dict(zip(['Certified','Denied'], counts))}")

    # ── 4. Train / test split ────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.20, random_state=42, stratify=y_balanced)
    print(f"  ✓ Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # ── 5. Hyperparameter tuning with Optuna ─────────────────────
    print("\n[4/6] Optuna hyperparameter search...")
    N_TRIALS = 30   # reduce to 15 for a faster run

    xgb_params  = tune_model(objective_xgb,      X_train, y_train, N_TRIALS, "XGBoost")
    lgbm_params = tune_model(objective_lgbm,      X_train, y_train, N_TRIALS, "LightGBM")
    cb_params   = tune_model(objective_catboost,  X_train, y_train, N_TRIALS, "CatBoost")
    rf_params   = tune_model(objective_rf,        X_train, y_train, N_TRIALS, "RandomForest")

    # Build tuned base classifiers
    xgb_params.update({"use_label_encoder": False, "eval_metric": "logloss",
                        "random_state": 42, "n_jobs": -1})
    lgbm_params.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
    cb_params.update({"random_state": 42, "verbose": False})
    rf_params.update({"random_state": 42, "n_jobs": -1})

    xgb_clf  = XGBClassifier(**xgb_params)
    lgbm_clf = LGBMClassifier(**lgbm_params)
    cb_clf   = CatBoostClassifier(**cb_params)
    rf_clf   = RandomForestClassifier(**rf_params)
    et_clf   = ExtraTreesClassifier(n_estimators=400, random_state=42, n_jobs=-1)
    gb_clf   = GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                           max_depth=5, random_state=42)

    # ── 6. Train TabNet ─────────────────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

    tabnet_clf = train_tabnet(
        X_tr.astype(np.float32), y_tr.values,
        X_val.astype(np.float32), y_val.values
    )
    tabnet_train_proba = tabnet_clf.predict_proba(X_train.astype(np.float32))[:, 1]
    tabnet_test_proba  = tabnet_clf.predict_proba(X_test.astype(np.float32))[:, 1]

    # ── 7. OOF stacking (augment with TabNet features) ───────────
    print("\n[5/6] Building stacking ensemble...")

    # Augment feature matrix with TabNet's OOF probability
    # We compute OOF TabNet predictions via 5-fold to avoid leakage
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_tabnet = np.zeros(len(X_train))
    for fold, (ti, vi) in enumerate(skf.split(X_train, y_train)):
        tn_fold = train_tabnet(
            X_train[ti].astype(np.float32), y_train.iloc[ti].values,
            X_train[vi].astype(np.float32), y_train.iloc[vi].values
        )
        oof_tabnet[vi] = tn_fold.predict_proba(
            X_train[vi].astype(np.float32))[:, 1]
    print(f"  ✓ OOF TabNet AUC: "
          f"{roc_auc_score(y_train, oof_tabnet):.4f}")

    # Append OOF TabNet column to train, and test-set TabNet column to test
    X_train_aug = np.column_stack([X_train, oof_tabnet])
    X_test_aug  = np.column_stack([X_test,  tabnet_test_proba])

    # Stacking classifier (sklearn handles OOF internally via CV)
    base_estimators = [
        ('xgb',  xgb_clf),
        ('lgbm', lgbm_clf),
        ('cb',   cb_clf),
        ('rf',   rf_clf),
        ('et',   et_clf),
        ('gb',   gb_clf),
    ]

    final_model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(C=1.0, max_iter=2000, random_state=42),
        cv=5,
        stack_method='predict_proba',
        passthrough=True,        # include original features in meta-layer
        n_jobs=-1,
    )

    print("  Fitting stacking ensemble (this may take a few minutes)...")
    final_model.fit(X_train_aug, y_train)
    print("  ✓ Stacking ensemble fit complete.")

    # ── 8. Evaluate ──────────────────────────────────────────────
    print("\n[6/6] Evaluating on held-out test set...")
    y_pred  = final_model.predict(X_test_aug)
    y_proba = final_model.predict_proba(X_test_aug)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    print(f"\n  ROC-AUC Score: {auc:.4f}\n")
    print(classification_report(y_test, y_pred, target_names=['Certified', 'Denied']))

    # ── 9. Save ──────────────────────────────────────────────────
    print("Saving model and preprocessor...")
    joblib.dump(preprocessor, 'preprocessor.joblib')
    joblib.dump(final_model,  'model.joblib')
    # Also save the trained tabnet for use in app (optional standalone)
    tabnet_clf.save_model('tabnet_model')
    print("  ✓ preprocessor.joblib  saved")
    print("  ✓ model.joblib         saved")
    print("  ✓ tabnet_model         saved")

    print("\n" + "=" * 60)
    print("  Training complete! ROC-AUC =", round(auc, 4))
    print("=" * 60)

    # Categories (unchanged, for app.py compatibility)
    categories = {
        'continent':             ['Asia', 'Europe', 'North America',
                                  'South America', 'Africa', 'Oceania'],
        'education_of_employee': ["Bachelor's", "Master's", "High School", "Doctorate"],
        'has_job_experience':    ['Y', 'N'],
        'requires_job_training': ['Y', 'N'],
        'region_of_employment':  ['Northeast', 'Midwest', 'South', 'West'],
        'unit_of_wage':          ['Year', 'Month', 'Week', 'Hour'],
        'full_time_position':    ['Y', 'N'],
    }
    return categories


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    categories = train_and_save_model()
    print("\nTraining complete!")