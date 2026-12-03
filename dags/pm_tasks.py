"""Pipeline logic for the predictive maintenance retraining DAG.

Pure functions (validation, training, quality gate) are kept separate from
Cloud Storage I/O so they can be unit tested locally without Airflow or GCP.
"""
import io
import json

import pandas as pd

from pm_features import RAW_FEATURES, build_features

TARGET = "Machine failure"
REQUIRED_COLUMNS = RAW_FEATURES + [TARGET]
VALID_TYPES = {"L", "M", "H"}

VALUE_RANGES = {
    "Air temperature [K]": (250.0, 350.0),
    "Process temperature [K]": (250.0, 350.0),
    "Rotational speed [rpm]": (1.0, 5000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 500.0),
}


class DataValidationError(ValueError):
    pass


def validate_dataframe(df, min_rows=5000, min_failure_rate=0.005, max_failure_rate=0.15):
    problems = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    if len(df) < min_rows:
        problems.append(f"Only {len(df)} rows; expected at least {min_rows}")

    null_counts = df[REQUIRED_COLUMNS].isna().sum()
    null_cols = {c: int(n) for c, n in null_counts.items() if n > 0}
    if null_cols:
        problems.append(f"Null values found: {null_cols}")

    bad_types = sorted(set(df["Type"].dropna().unique()) - VALID_TYPES)
    if bad_types:
        problems.append(f"Unknown product types: {bad_types}")

    out_of_range = {}
    for col, (lo, hi) in VALUE_RANGES.items():
        n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if n_bad:
            out_of_range[col] = n_bad
    if out_of_range:
        problems.append(f"Values outside expected ranges: {out_of_range}")

    labels = set(df[TARGET].dropna().unique())
    if not labels.issubset({0, 1}):
        problems.append(f"Target has non-binary values: {sorted(labels)}")

    failure_rate = float(df[TARGET].mean())
    if not (min_failure_rate <= failure_rate <= max_failure_rate):
        problems.append(
            f"Failure rate {failure_rate:.4f} outside [{min_failure_rate}, {max_failure_rate}]"
        )

    report = {
        "rows": int(len(df)),
        "failure_rate": round(failure_rate, 4),
        "null_columns": null_cols,
        "out_of_range": out_of_range,
        "problems": problems,
        "passed": not problems,
    }
    if problems:
        raise DataValidationError("; ".join(problems))
    return report


def train_and_evaluate(df, seed=42, n_estimators=200, test_size=0.2):
    import sklearn
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split

    X = build_features(df)
    y = df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced", random_state=seed
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    metrics = {
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_failures": int(y_test.sum()),
        "sklearn_version": sklearn.__version__,
    }
    return model, metrics


def gate_decision(metrics, champion_metrics, f1_threshold, recall_threshold, max_f1_drop):
    reasons = []
    if metrics["f1"] < f1_threshold:
        reasons.append(f"F1 {metrics['f1']:.4f} below threshold {f1_threshold}")
    if metrics["recall"] < recall_threshold:
        reasons.append(f"Recall {metrics['recall']:.4f} below threshold {recall_threshold}")
    if champion_metrics is not None:
        drop = champion_metrics["f1"] - metrics["f1"]
        if drop > max_f1_drop:
            reasons.append(
                f"F1 dropped {drop:.4f} vs current model ({champion_metrics['f1']:.4f}); "
                f"allowed drop is {max_f1_drop}"
            )
    return len(reasons) == 0, reasons


def _bucket(name):
    from google.cloud import storage

    return storage.Client().bucket(name)


def read_csv_gcs(bucket, obj):
    return pd.read_csv(io.BytesIO(_bucket(bucket).blob(obj).download_as_bytes()))


def write_json_gcs(bucket, obj, data):
    _bucket(bucket).blob(obj).upload_from_string(
        json.dumps(data, indent=2), content_type="application/json"
    )


def read_json_gcs(bucket, obj):
    blob = _bucket(bucket).blob(obj)
    if not blob.exists():
        return None
    return json.loads(blob.download_as_text())


def upload_bytes_gcs(bucket, obj, data):
    _bucket(bucket).blob(obj).upload_from_string(data)


def copy_gcs(bucket, src, dst):
    b = _bucket(bucket)
    b.copy_blob(b.blob(src), b, dst)
