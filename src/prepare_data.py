"""label: 0 = temiz, 1 = saldırgan/zorbalık

Kaynaklar:
  1) OffensEval-TR 2020 (HF: coltekin/offenseval2020_tr) - NOT/OFF etiketli tweetler
  2) turkish_product_reviews (HF) - olumsuz ürün yorumları "temiz ama olumsuz" sınıfı olarak

"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_offenseval() -> pd.DataFrame:
    from datasets import load_dataset
    
    # Hugging Face'in otomatik ürettiği parquet dalı sorunsuz çalışıyor (doğrulandı).
    ds = load_dataset("coltekin/offenseval2020_tr", revision="refs/convert/parquet")
    frames = []
    for split in ds.keys():
        df = ds[split].to_pandas()
        out = pd.DataFrame(
            {
                "text": df["tweet"],
                # ClassLabel ise 0/1 (NOT/OFF), metin ise "NOT"/"OFF" gelir.
                "label": df["subtask_a"].map(lambda x: 1 if x in (1, "OFF") else 0),
                "source": "offenseval_tr",
                "orig_split": split,
            }
        )
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def load_reviews(n_neg: int, n_pos: int, seed: int) -> pd.DataFrame:
    from datasets import load_dataset

    # Not: Bu veri seti henüz doğrulanmadı; eski betik hatası verirse parquet dalı denenir.
    try:
        ds = load_dataset("turkish_product_reviews", split="train")
    except Exception:
        ds = load_dataset("turkish_product_reviews", split="train", revision="refs/convert/parquet")
    df = ds.to_pandas()
    is_neg = df["sentiment"].map(lambda x: x in (0, "negative"))
    neg = df[is_neg].sample(n=min(n_neg, int(is_neg.sum())), random_state=seed)
    pos = df[~is_neg].sample(n=n_pos, random_state=seed)
    both = pd.concat([neg.assign(source="urun_yorumu_negatif"), pos.assign(source="urun_yorumu_pozitif")])
    return pd.DataFrame(
        {"text": both["sentence"], "label": 0, "source": both["source"], "orig_split": "none"}
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--n-neg-reviews", type=int, default=6000)
    ap.add_argument("--n-pos-reviews", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--with-reviews", action="store_true",
                    help="Olumsuz/olumlu ürün yorumlarını 'temiz' örnekler olarak da ekle (isteğe bağlı)")
    args = ap.parse_args()

    try:
        off = load_offenseval()
        rev = load_reviews(args.n_neg_reviews, args.n_pos_reviews, args.seed) if args.with_reviews else None
    except Exception as exc:  # ağ, kütüphane sürümü veya veri seti formatı sorunları
        print(f"Veri seti yüklenemedi: {exc!r}")
        print("Hugging Face'e erişimini ve `pip install -U datasets` sürümünü kontrol et; hatayı bana yapıştır.")
        sys.exit(1)

    off_train = off[off.orig_split == "train"]
    off_test = off[off.orig_split == "test"]
    off_tr, off_val = train_test_split(
        off_train, test_size=0.1, random_state=args.seed, stratify=off_train["label"]
    )
    parts_tr, parts_val, parts_test = [off_tr], [off_val], [off_test]
    if rev is not None:
        rev_tr, rev_rest = train_test_split(rev, test_size=0.2, random_state=args.seed, stratify=rev["source"])
        rev_val, rev_test = train_test_split(rev_rest, test_size=0.5, random_state=args.seed, stratify=rev_rest["source"])
        parts_tr.append(rev_tr)
        parts_val.append(rev_val)
        parts_test.append(rev_test)

    splits = {
        "train": pd.concat(parts_tr),
        "val": pd.concat(parts_val),
        "test": pd.concat(parts_test),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df = df.drop(columns="orig_split").drop_duplicates("text").sample(frac=1, random_state=args.seed)
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} satır | saldırgan oranı: {df.label.mean():.2%}")
        print(df.groupby("source").label.agg(["count", "mean"]).to_string())


if __name__ == "__main__":
    main()
