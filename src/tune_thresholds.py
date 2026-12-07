"""Eşik çiftlerini (yayınla / engelle sınırı) doğrulama setinde karşılaştırır.

Her çift için: yorumların yüzde kaçı yayınlanır / karantinaya düşer / engellenir ve
bu kararlar ne kadar hatalı. Seçim doğrulama setinde yapılır, test setine bakılmaz.

Çalıştırma (proje klasöründen):
    python src/tune_thresholds.py                 # baseline
    python src/tune_thresholds.py --engine bert   # BERTurk 
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from engine import load_engine

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["baseline", "bert"], default="baseline")
    ap.add_argument("--split", default="val", help="Seçim için val kullan; test'e bakma")
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "processed" / f"{args.split}.csv")
    df["text"] = df["text"].fillna("").astype(str)
    y = df["label"].values
    score = load_engine(args.engine).predict_proba(df["text"].tolist())
    n, n_off = len(y), int(y.sum())
    print(f"{args.engine} | {args.split} seti | {n} yorum, {n_off} gerçek saldırgan\n")

    rows = []
    for allow in (0.20, 0.30, 0.40, 0.50):
        for block in (0.60, 0.70, 0.80, 0.90):
            if allow >= block:
                continue
            pub, blk = score < allow, score > block
            quar = ~pub & ~blk
            rows.append({
                "yayınla<": allow, "engelle>": block,
                "yayın %": 100 * pub.mean(),
                "karantina %": 100 * quar.mean(),
                "engel %": 100 * blk.mean(),
                # Yayınlananların kaçı aslında saldırgan (kaçırılan saldırgan oranı, düşük olmalı)
                "yayındaki saldırgan %": 100 * y[pub].mean() if pub.any() else 0.0,
                # Engellenenlerin kaçı aslında temiz (haksız engel oranı, düşük olmalı)
                "engeldeki temiz %": 100 * (1 - y[blk].mean()) if blk.any() else 0.0,
                # Gerçek saldırganların kaçı doğrudan yayına çıktı
                "yayına kaçan saldırgan %": 100 * (y[pub].sum() / max(n_off, 1)),
            })
    out = pd.DataFrame(rows).round(1)
    print(out.to_string(index=False))
    print("\nOkuma: karantina % ne kadar yüksekse insan moderatöre o kadar iş düşer. "
          "'yayına kaçan saldırgan %' ne kadar düşükse o kadar az saldırgan yorum yayına çıkar.")


if __name__ == "__main__":
    main()