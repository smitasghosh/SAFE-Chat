"""Train frozen-embedding baseline classifiers.

Example:
    python train_embedding_baselines.py \
        --explicit data/v3_A_explicit.json \
        --implicit data/v3_B_implicit.json \
        --nonsensitive data/v3_C_nonsensitive.json \
        --task binary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.data import load_conversation_data, split_dataframe
from src.embeddings import conversation_to_mean_embedding, get_embedder
from src.metrics import calculate_binary_metrics, calculate_multiclass_metrics
from src.utils import ensure_dir, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train frozen sentence-embedding baselines.")
    parser.add_argument("--explicit", required=True, help="Path to explicit sensitive JSON file.")
    parser.add_argument("--implicit", required=True, help="Path to implicit sensitive JSON file.")
    parser.add_argument("--nonsensitive", required=True, help="Path to nonsensitive JSON file.")
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--model-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_features(df: pd.DataFrame, embedder) -> np.ndarray:
    return np.vstack(df["chat_history"].apply(lambda x: conversation_to_mean_embedding(x, embedder)).values)


def normalized_binary_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    scores = model.decision_function(x)
    denom = scores.max() - scores.min()
    return (scores - scores.min()) / denom if denom != 0 else np.full_like(scores, 0.5, dtype=float)


def multiclass_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    scores = model.decision_function(x)
    exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)

    df = load_conversation_data(args.explicit, args.implicit, args.nonsensitive)

    if args.task == "binary":
        label_col = "label_binary"
        y = df[label_col].values
        num_classes = 2
    else:
        encoder = LabelEncoder()
        df["category_encoded"] = encoder.fit_transform(df["category"])
        label_col = "category_encoded"
        y = df[label_col].values
        num_classes = len(encoder.classes_)
        pd.Series(encoder.classes_, name="class_name").to_csv(output_dir / "class_names.csv", index_label="class_id")

    embedder = get_embedder(args.model_name)
    x = build_features(df, embedder)

    feature_df = pd.DataFrame({"idx": np.arange(len(df)), "label": y})
    train_df, _, test_df = split_dataframe(feature_df, label_col="label", seed=args.seed)

    x_train, y_train = x[train_df["idx"].values], y[train_df["idx"].values]
    x_test, y_test = x[test_df["idx"].values], y[test_df["idx"].values]

    if args.task == "binary":
        models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]),
            "Linear SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(class_weight="balanced")),
            ]),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=args.seed,
            ),
        }
    else:
        models = {
            "Logistic Regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]),
            "Linear SVM": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LinearSVC(class_weight="balanced")),
            ]),
            "XGBoost": XGBClassifier(
                objective="multi:softprob",
                num_class=num_classes,
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                random_state=args.seed,
            ),
        }

    results = []
    for name, model in models.items():
        print("\n" + "=" * 60)
        print(name)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        if args.task == "binary":
            y_prob = normalized_binary_scores(model, x_test)
            metrics = calculate_binary_metrics(y_test, y_pred, y_prob)
        else:
            y_prob = multiclass_scores(model, x_test)
            metrics = calculate_multiclass_metrics(y_test, y_pred, y_prob, labels=np.arange(num_classes))

        results.append({"Model": name, **metrics})
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}" if metric_value is not None else f"{metric_name}: N/A")

    results_df = pd.DataFrame(results).sort_values("Macro-F1", ascending=False)
    out_path = output_dir / f"embedding_baselines_{args.task}.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
