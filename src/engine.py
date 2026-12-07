"""Model motorları: baseline (TF-IDF + LR) ve BERTurk. İkisi de aynı arayüzü sunar:"""
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
BASELINE_PATH = BASE / "models" / "baseline.joblib"
BERT_DIR = BASE / "models" / "berturk-offensive"


def available_engines() -> dict:
    found = {}
    if BASELINE_PATH.exists():
        found["Baseline (TF-IDF + Lojistik Regresyon)"] = "baseline"
    if (BERT_DIR / "config.json").exists():
        found["BERTurk (ince ayarlı)"] = "bert"
    return found


class BaselineEngine:
    name = "baseline"

    def __init__(self, path: Path = BASELINE_PATH):
        import joblib

        self.pipe = joblib.load(path)

    def predict_proba(self, texts) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        return self.pipe.predict_proba(texts)[:, 1]


class BertEngine:
    name = "berturk"

    def __init__(self, path: Path = BERT_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device).eval()

    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        texts = [t if isinstance(t, str) else "" for t in texts]
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], return_tensors="pt", padding=True,
                           truncation=True, max_length=128).to(self.device)
            with self.torch.no_grad():
                out.append(self.torch.softmax(self.model(**enc).logits, dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])


def load_engine(kind: str):
    return BertEngine() if kind == "bert" else BaselineEngine()
