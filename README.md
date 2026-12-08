# Fraud Detection in Financial Transactions

**Goal** Identify suspicious transactions and present them for review in an alert dashboard.

- **Anonymized data** Use `creditcard.csv` with `Time`, `V1`–`V28`, `Amount`, and `Class` (0 for legitimate and 1 for fraud). The dataset is supplied separately.
- **Anomaly detection** Isolation Forest assigns higher scores to unusual transactions. The autoencoder compresses transactions to six features and uses reconstruction error as its anomaly score. The ensemble averages the two detector score percentiles relative to legitimate validation transactions.
- **Class imbalance** Use stratified 60/20/20 training, validation, and test splits. Both detectors train on a reproducible sample of up to 30,000 legitimate training transactions. Validation and test preserve the original class prevalence. Each model sets its threshold on legitimate validation transactions using a configurable false-alert target.
- **Alert dashboard** Compare all three detectors at selectable validation false-alert targets. Explore the alert timeline, search by transaction row ID, filter by amount or actual class, and export the filtered queue.

## Run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python fraud_detection.py creditcard.csv --false-alert-rate 0.01
```

Open `results/fraud_alerts.html` in a browser. It shows precision, recall, average precision, ROC AUC, false alerts, and a searchable transaction queue. Changing the operating point updates the dashboard without retraining. The CSV and JSON produced by the Python command use the target selected on the command line. The dashboard works offline. Use `results/scored_transactions.csv` to import the same results into Power BI, and `results/metrics.json` for the full confusion counts. The default 1% false-alert target is applied to validation data. The observed test rate can differ.

The dashboard is a batch evaluation of held-out transactions from the input CSV. It uses known labels to show whether each alert was correct. `main.ipynb` contains the earlier exploratory experiments.
