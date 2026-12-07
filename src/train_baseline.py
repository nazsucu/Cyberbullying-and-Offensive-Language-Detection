"""Baseline: TF-IDF (kelime + karakter n-gram) + Lojistik Regresyon."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.pipeline import FeatureUnion, Pipeline

from preprocess import normalize


def build_pipeline() -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2,
                                     max_features=200_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                     min_df=3, max_features=300_000, sublinear_tf=True)),
        ]
    )
    clf = LogisticRegression(C=4.0, solver="liblinear", class_weight="balanced")
    return Pipeline([("feats", feats), ("clf", clf)])


def evaluate(pipe: Pipeline, df: pd.DataFrame, name: str) -> dict:
    proba = pipe.predict_proba(df["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(df["label"], pred, average="binary", zero_division=0)
    print(f"\n=== {name} ===")
    print(classification_report(df["label"], pred, target_names=["temiz", "saldırgan"], zero_division=0))
    return {"precision": p, "recall": r, "f1": f, "n": int(len(df))}


def save_top_features(pipe: Pipeline, path: Path, k: int = 50) -> None:
    names = pipe.named_steps["feats"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    mask = np.array([n.startswith("word__") for n in names])
    words = np.array([n[len("word__"):] for n in names])[mask]
    w = coefs[mask]
    order = np.argsort(-w)[:k]
    pd.DataFrame({"kelime": words[order], "agirlik": w[order]}).to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--model-out", default="models/baseline.joblib")
    ap.add_argument("--report-dir", default="reports")
    args = ap.parse_args()

    d = Path(args.data_dir)
    train, val, test = (pd.read_csv(d / f"{s}.csv") for s in ("train", "val", "test"))
    for df in (train, val, test):
        df["text"] = df["text"].fillna("").astype(str)

    pipe = build_pipeline()
    pipe.fit(train["text"], train["label"])

    metrics = {"val": evaluate(pipe, val, "Doğrulama"), "test": evaluate(pipe, test, "Test")}

    metrics["test_by_source"] = {}
    for src, part in test.groupby("source"):
        acc = float((pipe.predict(part["text"]) == part["label"]).mean())
        metrics["test_by_source"][src] = {"n": int(len(part)), "accuracy": acc}
        print(f"Kaynak {src}: n={len(part)}, doğruluk={acc:.3f}")

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.model_out)
    (Path(args.report_dir) / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    save_top_features(pipe, Path(args.report_dir) / "top_features.csv")
    print(f"\nModel kaydedildi: {args.model_out}")


if __name__ == "__main__":
    main()
