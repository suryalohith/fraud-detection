"""Train two anomaly detectors and build an interactive alert dashboard."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]


def validation_percentiles(validation_scores, test_scores, validation_labels):
    reference = np.sort(validation_scores[validation_labels == 0])

    def rank(scores):
        left = np.searchsorted(reference, scores, side="left")
        right = np.searchsorted(reference, scores, side="right")
        return (left + right) / (2 * len(reference))

    return rank(validation_scores), rank(test_scores)


def alert_threshold(validation_scores, validation_labels, rate):
    normal_scores = np.sort(validation_scores[validation_labels == 0])
    index = len(normal_scores) - int(len(normal_scores) * rate) - 1
    return float(normal_scores[index])


def load_transactions(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = set([*FEATURES, "Class"]) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        rows = np.array([[float(row[name]) for name in [*FEATURES, "Class"]]
                         for row in reader], dtype=float)
    if rows.size == 0 or not np.isfinite(rows).all() or not np.isin(rows[:, -1], [0, 1]).all():
        raise ValueError("Provide finite numeric features and binary Class labels.")
    labels = rows[:, -1].astype(int)
    if np.bincount(labels, minlength=2).min() < 10:
        raise ValueError("Provide at least 10 examples of each class.")
    return rows[:, :-1], labels


def evaluate(validation_scores, test_scores, validation_labels, test_labels, false_alert_rate):
    # The threshold comes from legitimate validation transactions only.
    threshold = alert_threshold(validation_scores, validation_labels, false_alert_rate)
    alerts = test_scores > threshold
    tn, fp, fn, tp = map(int, confusion_matrix(test_labels, alerts, labels=[0, 1]).ravel())
    return {
        "threshold": threshold,
        "average_precision": float(average_precision_score(test_labels, test_scores)),
        "roc_auc": float(roc_auc_score(test_labels, test_scores)),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "alerts": int(alerts.sum()),
    }, alerts


def run(path, output, false_alert_rate):
    features, labels = load_transactions(path)
    train, remainder = train_test_split(np.arange(len(labels)), test_size=0.4,
                                        stratify=labels, random_state=42)
    validation, test = train_test_split(remainder, test_size=0.5,
                                        stratify=labels[remainder], random_state=42)
    normal_train = train[labels[train] == 0]
    rng = np.random.default_rng(42)
    normal_sample = rng.choice(normal_train, min(len(normal_train), 30_000), replace=False)
    scaler = StandardScaler().fit(features[normal_train])
    train_x = scaler.transform(features[normal_sample])
    validation_x = scaler.transform(features[validation])
    test_x = scaler.transform(features[test])

    forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1).fit(train_x)
    autoencoder = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="tanh",
                               early_stopping=True, max_iter=150, random_state=42)
    autoencoder.fit(train_x, train_x)

    model_scores = {
        "Isolation Forest": (-forest.score_samples(validation_x), -forest.score_samples(test_x)),
        "Autoencoder": (
            np.mean((autoencoder.predict(validation_x) - validation_x) ** 2, axis=1),
            np.mean((autoencoder.predict(test_x) - test_x) ** 2, axis=1),
        ),
    }
    percentiles = [
        validation_percentiles(val, scores, labels[validation])
        for val, scores in model_scores.values()
    ]
    model_scores["Ensemble"] = tuple(np.mean(group, axis=0) for group in zip(*percentiles))
    alert_rates = sorted({0.001, 0.005, 0.01, 0.02, 0.05, false_alert_rate})
    output.mkdir(parents=True, exist_ok=True)
    metrics = {}
    thresholds = {}
    dashboard_scores = {}
    with (output / "scored_transactions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "time_seconds", "amount", "actual_class", "model",
                         "anomaly_score", "threshold", "alert"])
        for model, (validation_scores, test_scores) in model_scores.items():
            result, alerts = evaluate(validation_scores, test_scores, labels[validation],
                                      labels[test], false_alert_rate)
            metrics[model] = result
            thresholds[model] = [
                alert_threshold(validation_scores, labels[validation], rate)
                for rate in alert_rates
            ]
            dashboard_scores[model] = test_scores.tolist()
            for row_id, score, alert in zip(test, test_scores, alerts):
                row = [int(row_id) + 1, float(features[row_id, 0]), float(features[row_id, -1]),
                       int(labels[row_id]), float(score)]
                writer.writerow([*row[:4], model, row[4], result["threshold"], int(alert)])

    summary = {
        "test_transactions": len(test),
        "test_fraud": int(labels[test].sum()),
        "target_false_alert_rate": false_alert_rate,
        "models": metrics,
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps({
        "summary": summary,
        "rates": alert_rates,
        "thresholds": thresholds,
        "scores": dashboard_scores,
        "transactions": [
            [int(i) + 1, float(features[i, 0]), float(features[i, -1]), int(labels[i])]
            for i in test
        ],
    }, allow_nan=False, separators=(",", ":"))
    (output / "fraud_alerts.html").write_text(template.replace("/* RESULTS */ null", payload),
                                              encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Anonymized creditcard.csv dataset")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--false-alert-rate", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.false_alert_rate < 1:
        parser.error("--false-alert-rate must be between 0 and 1")
    try:
        run(args.csv, args.output, args.false_alert_rate)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Dashboard: {args.output / 'fraud_alerts.html'}")


if __name__ == "__main__":
    main()
