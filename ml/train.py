"""Train, tune, compare, calibrate and save the LoanGuard AI model.

Run from the project folder:   python -m ml.train
"""
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config
from ml.features import (MODEL_NUMERIC, RAW_CATEGORICAL, RAW_FEATURES, RAW_NUMERIC, TARGET, ID_COLUMN,
                         Winsorizer, add_features)
from ml.scoring import SCORE_EXPLANATION

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


# --------------------------------------------------------------------------- data
def load_and_clean():
    step("1. Loading and cleaning data")
    df = pd.read_csv(config.DATA_PATH)
    report = {"rows_raw": int(len(df))}

    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != ID_COLUMN])
    report["duplicates_removed"] = int(before - len(df))

    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    report["rows_clean"] = int(len(df))
    report["missing_values"] = {c: int(v) for c, v in df[RAW_FEATURES].isna().sum().items() if v > 0}

    outliers = {}
    for c in RAW_NUMERIC:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
        if n_out:
            outliers[c] = n_out
    report["outliers_iqr_detected"] = outliers
    print(f"Rows: {report['rows_raw']} -> {report['rows_clean']} (duplicates removed: {report['duplicates_removed']})")
    print("Missing values:", report["missing_values"])
    print("Outliers (IQR rule, handled by 1%/99% clipping fitted on training data):", outliers)
    return df, report


def eda_plots(df):
    config.PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar(["Repaid (0)", "Default (1)"], counts.values, color=["#2e7d6b", "#c0392b"])
    ax.set_title("Class distribution")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "class_distribution.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[RAW_NUMERIC + [TARGET]].corr(), cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation heatmap")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "correlation_heatmap.png", dpi=110); plt.close(fig)


# --------------------------------------------------------------------------- pipeline
def build_pipeline(classifier):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("winsor", Winsorizer(0.01, 0.99)),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", numeric, MODEL_NUMERIC), ("cat", categorical, RAW_CATEGORICAL)])
    steps = [("features", FunctionTransformer(add_features, validate=False)),
             ("preprocess", pre),
             ("select", VarianceThreshold(0.0))]
    if config.USE_SMOTE:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("smote", SMOTE(random_state=config.RANDOM_STATE)), ("clf", classifier)])
    return Pipeline(steps + [("clf", classifier)])


def selected_feature_names(pipe):
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    mask = pipe.named_steps["select"].get_support()
    return [n for n, keep in zip(names, mask) if keep]


# --------------------------------------------------------------------------- metrics
def metrics_at(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def best_f1_threshold(y_true, proba):
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.argmax(f1))])


# --------------------------------------------------------------------------- main
def main():
    df, cleaning = load_and_clean()
    eda_plots(df)

    step("2. Train / test split (stratified)")
    X = df[RAW_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}, default rate: {y.mean():.1%}")
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    cw = None if config.USE_SMOTE else "balanced"
    spw_used = 1.0 if config.USE_SMOTE else spw

    step("3. Tuning three models with cross-validation (this can take a few minutes)")
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"}
    candidates = {
        "Logistic Regression": GridSearchCV(
            build_pipeline(LogisticRegression(max_iter=3000, class_weight=cw)),
            {"clf__C": [0.01, 0.1, 1, 10]}, scoring=scoring, refit="roc_auc", cv=cv, n_jobs=-1),
        "Random Forest": RandomizedSearchCV(
            build_pipeline(RandomForestClassifier(class_weight="balanced_subsample" if cw else None,
                                                  random_state=config.RANDOM_STATE, n_jobs=1)),
            {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [4, 6, 8, 12, None],
             "clf__min_samples_leaf": [1, 3, 5, 10], "clf__max_features": ["sqrt", 0.5]},
            n_iter=config.SEARCH_ITERATIONS, scoring=scoring, refit="roc_auc", cv=cv,
            n_jobs=-1, random_state=config.RANDOM_STATE),
        "XGBoost": RandomizedSearchCV(
            build_pipeline(XGBClassifier(eval_metric="logloss", scale_pos_weight=spw_used,
                                         random_state=config.RANDOM_STATE, n_jobs=1)),
            {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 4, 5, 6],
             "clf__learning_rate": [0.03, 0.05, 0.1], "clf__subsample": [0.7, 0.85, 1.0],
             "clf__colsample_bytree": [0.7, 0.85, 1.0], "clf__min_child_weight": [1, 3, 5]},
            n_iter=config.SEARCH_ITERATIONS, scoring=scoring, refit="roc_auc", cv=cv,
            n_jobs=-1, random_state=config.RANDOM_STATE),
    }

    comparison, fitted = {}, {}
    for name, search in candidates.items():
        print(f"Tuning {name} ...", flush=True)
        search.fit(X_train, y_train)
        i = search.best_index_
        cvm = {k: float(search.cv_results_[f"mean_test_{k}"][i]) for k in scoring}
        # Model selection uses ONLY cross-validation on training data (never the test set).
        selection = (cvm["roc_auc"] + cvm["pr_auc"]) / 2
        proba = search.best_estimator_.predict_proba(X_test)[:, 1]
        comparison[name] = {
            "best_params": {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                            for k, v in search.best_params_.items()},
            "cv": cvm, "selection_score": selection, "test_at_0.5": metrics_at(y_test, proba, 0.5),
        }
        fitted[name] = (search.best_estimator_, proba)
        print(f"  CV ROC-AUC {cvm['roc_auc']:.3f} | CV PR-AUC {cvm['pr_auc']:.3f} | selection score {selection:.3f}")

    best_name = max(comparison, key=lambda k: comparison[k]["selection_score"])
    best_pipe = fitted[best_name][0]
    print(f"\nBest model (mean of CV ROC-AUC and CV PR-AUC): {best_name}")

    step("4. Probability calibration")
    oof = {"none": cross_val_predict(clone(best_pipe), X_train, y_train, cv=cv, method="predict_proba")[:, 1]}
    for method in ("sigmoid", "isotonic"):
        oof[method] = cross_val_predict(CalibratedClassifierCV(clone(best_pipe), method=method, cv=3),
                                        X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    briers = {m: float(brier_score_loss(y_train, p)) for m, p in oof.items()}
    cal_method = min(briers, key=briers.get)
    print("Brier score (lower is better), out-of-fold on training data:", {k: round(v, 4) for k, v in briers.items()})
    print("Chosen calibration:", cal_method)

    if cal_method == "none":
        final_model = clone(best_pipe).fit(X_train, y_train)
    else:
        final_model = CalibratedClassifierCV(clone(best_pipe), method=cal_method, cv=5).fit(X_train, y_train)
    op_threshold = best_f1_threshold(y_train, oof[cal_method])
    final_proba = final_model.predict_proba(X_test)[:, 1]
    final_metrics = metrics_at(y_test, final_proba, op_threshold)
    print(f"Operating threshold for precision/recall (F1-optimal on training OOF): {op_threshold:.3f}")
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in final_metrics.items()})

    step("5. Plots and feature importance")
    plot_results(comparison, fitted, y_test, final_model, best_pipe, final_proba, X_test, final_metrics, best_name)

    perm = permutation_importance(final_model, X_test, y_test, scoring="roc_auc", n_repeats=5,
                                  random_state=config.RANDOM_STATE, n_jobs=1)
    perm_imp = sorted(({"feature": f, "importance": float(m), "std": float(s)}
                       for f, m, s in zip(RAW_FEATURES, perm.importances_mean, perm.importances_std)),
                      key=lambda r: -r["importance"])
    xgb_pipe = fitted["XGBoost"][0]
    xgb_imp = sorted(({"feature": f, "importance": float(v)}
                      for f, v in zip(selected_feature_names(xgb_pipe), xgb_pipe.named_steps["clf"].feature_importances_)),
                     key=lambda r: -r["importance"])
    plot_importance(perm_imp, xgb_imp)
    try_shap(xgb_pipe, X_test)

    step("6. Saving model")
    reference = {c: float(X_train[c].median()) for c in RAW_NUMERIC}
    reference.update({c: X_train[c].mode().iloc[0] for c in RAW_CATEGORICAL})
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, config.MODEL_PATH)
    meta = {
        "project": "LoanGuard AI", "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "best_model": best_name, "calibration_method": cal_method, "calibration_brier_oof": briers,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)), "default_rate": float(y.mean()),
        "thresholds": {"low_risk_max": config.LOW_RISK_MAX, "high_risk_min": config.HIGH_RISK_MIN},
        "operating_threshold": op_threshold, "comparison": comparison, "final_metrics_test": final_metrics,
        "permutation_importance": perm_imp, "xgboost_importance": xgb_imp[:15],
        "reference_values": reference, "data_cleaning": cleaning,
        "class_imbalance_handling": "SMOTE" if config.USE_SMOTE else "class weights (balanced / scale_pos_weight)",
        "score_explanation": SCORE_EXPLANATION, "disclaimer": config.DISCLAIMER,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    with open(config.METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"Saved model to {config.MODEL_PATH}")
    print(f"Saved metadata to {config.METADATA_PATH}")
    print("\nTraining finished successfully.")


def plot_results(comparison, fitted, y_test, final_model, best_pipe, final_proba, X_test, final_metrics, best_name):
    colors = {"Logistic Regression": "#34495e", "Random Forest": "#2e7d6b", "XGBoost": "#c0392b"}
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, proba) in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, proba):.3f})", color=colors[name])
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "roc_curves.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, proba) in fitted.items():
        p, r, _ = precision_recall_curve(y_test, proba)
        ax.plot(r, p, label=f"{name} (AP {average_precision_score(y_test, proba):.3f})", color=colors[name])
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall curves (test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "pr_curves.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(np.array(final_metrics["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Pred repaid", "Pred default"], yticklabels=["Actual repaid", "Actual default"], ax=ax)
    ax.set_title(f"Confusion matrix: {best_name}\n(threshold {final_metrics['threshold']:.2f})")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "confusion_matrix.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for label, proba, color in (("Before calibration", best_pipe.predict_proba(X_test)[:, 1], "#999999"),
                                ("After calibration", final_proba, "#c0392b")):
        frac, mean = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=label, color=color)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("Predicted default probability"); ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration curve (test set)"); ax.legend()
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "calibration_curve.png", dpi=110); plt.close(fig)


def plot_importance(perm_imp, xgb_imp):
    fig, ax = plt.subplots(figsize=(7, 5))
    top = perm_imp[:12][::-1]
    ax.barh([r["feature"] for r in top], [r["importance"] for r in top], color="#2e7d6b")
    ax.set_title("Permutation importance (drop in ROC-AUC, test set)")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "permutation_importance.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    top = xgb_imp[:12][::-1]
    ax.barh([r["feature"] for r in top], [r["importance"] for r in top], color="#c0392b")
    ax.set_title("XGBoost feature importance")
    fig.tight_layout(); fig.savefig(config.PLOT_DIR / "xgboost_importance.png", dpi=110); plt.close(fig)


def try_shap(xgb_pipe, X_test):
    """Optional: global SHAP summary. Skipped quietly if the 'shap' package is not installed."""
    try:
        import shap
        sample = X_test.sample(min(400, len(X_test)), random_state=config.RANDOM_STATE)
        features = xgb_pipe[:-1].transform(sample)
        names = selected_feature_names(xgb_pipe)
        values = shap.TreeExplainer(xgb_pipe.named_steps["clf"]).shap_values(features)
        plt.figure()
        shap.summary_plot(values, features, feature_names=names, plot_type="bar", show=False)
        plt.tight_layout(); plt.savefig(config.PLOT_DIR / "shap_summary.png", dpi=110); plt.close()
        print("SHAP summary saved.")
    except Exception as exc:  # noqa: BLE001
        print(f"SHAP summary skipped ({type(exc).__name__}). This is optional.")


if __name__ == "__main__":
    main()
