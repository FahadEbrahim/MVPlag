"""Train and evaluate MVPlag classifiers on the supplied similarity features."""

import argparse
import csv
import gzip
import statistics
from pathlib import Path

import numpy as np
from flaml import AutoML
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits


FEATURES = (
    "levenshtein", "jaro_winkler", "codebleu_ngram", "codebleu_weighted_ngram",
    "codebleu_syntax", "codebleu_dataflow", "crystalbleu", "codebertscore",
    "ruby_string", "tsed", "embedding_cosine", "embedding_euclidean", "embedding_multivector",
)
DATASETS = {
    "ConPlag1": "conplag1-features.csv.gz",
    "ConPlag2": "conplag2-features.csv.gz",
    "IR-Plag": "ir-plag-features.csv.gz",
    "Progpedia-19": "progpedia-19-features.csv.gz",
}


def read_features(path):
    open_csv = gzip.open if path.suffix == ".gz" else open
    with open_csv(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"label", *FEATURES}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected label and all 13 MVPlag feature columns")
        rows = list(reader)
    labels = np.asarray([int(row["label"]) for row in rows])
    features = np.asarray([[float(row[name] or 0) for name in FEATURES] for row in rows])
    return labels, features


def fold_splits(labels):
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (outer_train, test) in enumerate(split.split(labels, labels), 1):
        inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42 + fold)
        train, validation = next(inner.split(outer_train, labels[outer_train]))
        yield fold, outer_train[train], outer_train[validation], test


def validation_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denom, out=np.zeros_like(denom), where=denom > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(f1[best]), float(thresholds[best])


def train_fold(features, labels, train, validation, seconds, seed):
    best = None
    for weighting in ("unbalanced", "balanced"):
        weights = {}
        if weighting == "balanced":
            weights["sample_weight"] = compute_sample_weight("balanced", labels[train])
        model = AutoML()
        model.fit(
            X_train=features[train], y_train=labels[train],
            X_val=features[validation], y_val=labels[validation],
            task="classification", metric="f1", eval_method="holdout",
            estimator_list=["histgb", "xgboost"], time_budget=seconds,
            n_jobs=1, seed=seed, retrain_full=False, verbose=0, **weights,
        )
        scores = model.predict_proba(features[validation])[:, 1]
        f1, threshold = validation_threshold(labels[validation], scores)
        if best is None or f1 > best[0]:
            best = f1, threshold, model, weighting
    return best


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--seconds", type=float, default=60, help="Search budget per fold and weighting profile")
    parser.add_argument("--output", type=Path, default=Path("results/cv"))
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")

    reports, predictions, summaries = [], [], []
    for dataset in (args.dataset,) if args.dataset else DATASETS:
        labels, features = read_features(args.dataset_root / DATASETS[dataset])
        fold_scores = []
        for fold, train, validation, test in fold_splits(labels):
            with threadpool_limits(limits=1):
                _, threshold, model, weighting = train_fold(features, labels, train, validation, args.seconds, 42 + fold)
                scores = model.predict_proba(features[test])[:, 1]
            predicted = (scores >= threshold).astype(int)
            precision, recall, f1, _ = precision_recall_fscore_support(
                labels[test], predicted, average="binary", zero_division=0,
            )
            fold_scores.append(float(f1))
            reports.append({
                "dataset": dataset, "fold": fold, "estimator": model.best_estimator, "class_weight": weighting,
                "threshold": threshold, "precision": precision, "recall": recall, "f1": f1,
            })
            for row, score, prediction in zip(test, scores, predicted, strict=True):
                predictions.append({
                    "dataset": dataset, "fold": fold, "row": row, "label": labels[row],
                    "score": score, "prediction": prediction,
                })
        summaries.append({
            "dataset": dataset, "mean_f1": statistics.mean(fold_scores), "sd_f1": statistics.pstdev(fold_scores),
        })

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "fold-metrics.csv", reports)
    write_csv(args.output / "predictions.csv", predictions)
    write_csv(args.output / "summary.csv", summaries)
    print((args.output / "summary.csv").read_text(), end="")


if __name__ == "__main__":
    main()
