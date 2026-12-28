"""Train the delay model on the REAL Amazon Delivery dataset (Kaggle).

Put the file here:   data/raw/amazon_delivery.csv
Run (project folder): python src/train_real.py
Optional:             python src/train_real.py --data path/to/file.csv

Outputs (same names the app and API already read):
  data/processed/clean_data.csv, train.csv, test.csv
  models/best_model.joblib
  reports/model_comparison.csv, best_params.json, final_metrics.json
  reports/feature_options.json   (real category values for the app's dropdowns)
  reports/delay_rule.json        (how "delayed" was defined)
  reports/threshold.json         (decision threshold, tuned on TRAIN data only; app and API read it)
  reports/cv_comparison.csv      (cross-validation scores used to pick the model)

How the test set is protected: model choice, tuning and the threshold use ONLY the
training rows (cross-validation). The test rows are used once, at the end, for the report.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
NUMERIC = ["distance_km", "agent_age", "agent_rating", "order_hour", "order_weekday"]
CATEGORICAL = ["weather", "traffic", "vehicle", "area", "category"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42
DELAY_QUANTILE = 0.75   # slower than 75% of deliveries of a similar distance = delayed
DISTANCE_BINS = 5
CV_FOLDS = 5
RECALL_WEIGHT = 1.0    # threshold maximises F-beta on train. 1.0 = F1 (balanced). Use 2.0 to favour catching delays (recall) over false alarms

# column name in the Kaggle file (lower-case) -> our name
RENAME = {
    "agent_age": "agent_age", "agent_rating": "agent_rating",
    "store_latitude": "store_lat", "store_longitude": "store_lon",
    "drop_latitude": "drop_lat", "drop_longitude": "drop_lon",
    "order_date": "order_date", "order_time": "order_time",
    "weather": "weather", "traffic": "traffic", "vehicle": "vehicle",
    "area": "area", "category": "category", "delivery_time": "delivery_time",
}


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_and_clean(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = [c for c in RENAME if c not in raw.columns]
    if missing:
        raise SystemExit(f"These columns are missing from the file: {missing}\nFound: {list(raw.columns)}")
    df = raw[list(RENAME)].rename(columns=RENAME)
    n0 = len(df)

    for col in ["agent_age", "agent_rating", "store_lat", "store_lon", "drop_lat", "drop_lon", "delivery_time"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["weather", "traffic", "vehicle", "area", "category"]:
        df[col] = df[col].astype("string").str.strip().str.title()
        df.loc[df[col].str.lower().isin(["nan", "none", ""]), col] = pd.NA

    # bad values -> missing (they get imputed later), impossible rows -> dropped
    df.loc[~df["agent_age"].between(18, 70), "agent_age"] = np.nan
    df.loc[~df["agent_rating"].between(1, 5), "agent_rating"] = np.nan
    df = df.dropna(subset=["delivery_time", "store_lat", "store_lon", "drop_lat", "drop_lon"])
    df = df[(df["delivery_time"] > 0) & (df[["store_lat", "store_lon"]].abs().sum(axis=1) > 0)]

    df["distance_km"] = haversine_km(df["store_lat"], df["store_lon"], df["drop_lat"], df["drop_lon"]).round(2)
    df = df[(df["distance_km"] >= 0.1) & (df["distance_km"] <= 100)]

    dt = pd.to_datetime(df["order_date"], errors="coerce", format="mixed", dayfirst=True)
    df["order_weekday"] = dt.dt.day_of_week
    df["order_hour"] = pd.to_datetime(df["order_time"].astype("string"), errors="coerce", format="mixed").dt.hour
    df[CATEGORICAL] = df[CATEGORICAL].astype(object).where(df[CATEGORICAL].notna(), np.nan)  # sklearn-friendly missing
    df = df.drop_duplicates()
    print(f"Rows: {n0} raw -> {len(df)} after cleaning")
    return df.reset_index(drop=True)


def add_delay_label(df: pd.DataFrame):
    """delayed = took longer than 75% of deliveries of a similar distance."""
    bins = pd.qcut(df["distance_km"], DISTANCE_BINS, duplicates="drop")
    thresholds = df.groupby(bins, observed=True)["delivery_time"].quantile(DELAY_QUANTILE)
    df["delayed"] = (df["delivery_time"] > bins.map(thresholds).astype(float)).astype(int)
    rule = {
        "definition": f"delayed = delivery_time above the {int(DELAY_QUANTILE * 100)}th percentile "
                      f"for deliveries in the same distance band ({DISTANCE_BINS} bands)",
        "bands": [{"from_km": float(i.left), "to_km": float(i.right), "delay_after_min": float(v)}
                  for i, v in thresholds.items()],
    }
    return df, rule


def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def score_at(y_true, proba, threshold: float) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y_true, pred)), "precision": float(precision_score(y_true, pred, zero_division=0)),
            "recall": float(recall_score(y_true, pred)), "f1": float(f1_score(y_true, pred))}


def fmt(d: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in d.items())


def choose_threshold(y_true, proba):
    """Threshold that maximises F-beta (recall-weighted) on the given (out-of-fold, train) predictions."""
    b2 = RECALL_WEIGHT ** 2
    best_t, best_score = 0.5, -1.0
    for t in np.arange(0.10, 0.90, 0.01):
        s = score_at(y_true, proba, t)
        p, r = s["precision"], s["recall"]
        fb = (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) else 0.0
        if fb > best_score:
            best_t, best_score = float(round(t, 2)), fb
    return best_t, {**score_at(y_true, proba, best_t), "f_beta": float(best_score)}


def main():
    global RECALL_WEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=RECALL_WEIGHT, help="F-beta used to pick the threshold (1 = balanced, 2 = favour recall)")
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "amazon_delivery.csv"))
    args = ap.parse_args()
    RECALL_WEIGHT = args.beta
    path = Path(args.data)
    if not path.exists():
        raise SystemExit(f"File not found: {path}\nDownload amazon_delivery.csv from Kaggle into data/raw/")

    df = load_and_clean(path)
    df, rule = add_delay_label(df)
    print(f"Delayed share: {df['delayed'].mean():.1%}")

    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    keep = FEATURES + ["delivery_time", "delayed"]
    df[keep].to_csv(ROOT / "data" / "processed" / "clean_data.csv", index=False)

    X, y = df[FEATURES], df["delayed"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    pd.concat([X_tr, y_tr], axis=1).to_csv(ROOT / "data" / "processed" / "train.csv", index=False)
    extras = ["store_lat", "store_lon", "drop_lat", "drop_lon", "delivery_time"]   # not used for training
    pd.concat([X_te, y_te, df.loc[X_te.index, extras]], axis=1).to_csv(ROOT / "data" / "processed" / "test.csv", index=False)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    # Step 5: compare 4 models with cross-validation on TRAIN only (test set untouched)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight="balanced", random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    rows = []
    for name, m in candidates.items():
        scores = cross_validate(build_pipeline(m), X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1"], n_jobs=1)
        rows.append({"model": name,
                     "cv_roc_auc": scores["test_roc_auc"].mean(), "cv_roc_auc_std": scores["test_roc_auc"].std(),
                     "cv_f1": scores["test_f1"].mean(), "cv_f1_std": scores["test_f1"].std()})
        print(f"  {name:20s} CV AUC={rows[-1]['cv_roc_auc']:.3f} (+/-{rows[-1]['cv_roc_auc_std']:.3f})  CV F1={rows[-1]['cv_f1']:.3f}")
    comp = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    comp.to_csv(ROOT / "reports" / "cv_comparison.csv", index=False)
    best_name = comp.iloc[0]["model"]
    print(f"Chosen by cross-validation: {best_name}")

    # Step 6: tune the chosen model (cross-validated grid search on TRAIN only)
    grids = {
        "Logistic Regression": {"model__C": [0.1, 1, 10]},
        "Decision Tree": {"model__max_depth": [5, 8, 12], "model__min_samples_leaf": [5, 20]},
        "Random Forest": {"model__max_depth": [10, 16, None], "model__min_samples_leaf": [1, 5]},
        "Gradient Boosting": {"model__n_estimators": [150, 300], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 4]},
    }
    search = GridSearchCV(build_pipeline(candidates[best_name]), grids[best_name], cv=3, scoring="roc_auc", n_jobs=1)
    search.fit(X_tr, y_tr)
    best = search.best_estimator_

    # Step 6b: pick the decision threshold from out-of-fold TRAIN predictions
    oof = cross_val_predict(clone(best), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold, oof_stats = choose_threshold(y_tr.to_numpy(), oof)
    print(f"Threshold (tuned on train, out-of-fold): {threshold:.2f}  -> {oof_stats}")

    # Step 7: evaluate ONCE on unseen test data, at the default 0.5 and at the tuned threshold
    proba = best.predict_proba(X_te)[:, 1]
    at_default = score_at(y_te, proba, 0.5)
    at_tuned = score_at(y_te, proba, threshold)
    roc = float(roc_auc_score(y_te, proba))
    print(f"Test @0.50      : {fmt(at_default)}")
    print(f"Test @{threshold:.2f} (tuned): {fmt(at_tuned)}   ROC-AUC {roc:.3f}")

    metrics = {**at_tuned, "roc_auc": roc, "threshold": threshold}   # app and API show these
    joblib.dump(best, ROOT / "models" / "best_model.joblib", compress=3)   # RF is large; compressing keeps the file small for Git
    (ROOT / "reports" / "final_metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "reports" / "threshold.json").write_text(json.dumps({
        "threshold": threshold,
        "method": f"maximise F-beta (beta={RECALL_WEIGHT}) on {CV_FOLDS}-fold out-of-fold predictions of the TRAIN set",
        "train_out_of_fold": oof_stats,
        "train_out_of_fold_tradeoff": {f"{t:.2f}": score_at(y_tr, oof, t) for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)},
        "test_at_default_0.5": at_default,
        "test_at_tuned_threshold": at_tuned,
    }, indent=2))
    params = {"model": best_name, **{k.replace("model__", ""): v for k, v in search.best_params_.items()},
              "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)), "data_source": "Amazon Delivery Dataset (Kaggle)",
              "selection": f"{CV_FOLDS}-fold cross-validation on train (ROC-AUC)"}
    (ROOT / "reports" / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    options = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}
    options["distance_km_max"] = float(df["distance_km"].quantile(0.99))
    (ROOT / "reports" / "feature_options.json").write_text(json.dumps(options, indent=2))
    (ROOT / "reports" / "delay_rule.json").write_text(json.dumps(rule, indent=2))
    print("Saved model and reports.")


if __name__ == "__main__":
    main()
