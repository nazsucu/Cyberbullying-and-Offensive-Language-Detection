"""Moderasyon kararı veriyoruz: skora göre yayınla / karantina / engelle.
"""
import sys
import joblib

ALLOW_BELOW = 0.30   # skor < 0.30  -> yayınla
BLOCK_ABOVE = 0.70   # skor > 0.70  -> engelle, arası insan onayına (karantina)


def decide(score: float, allow_below: float = ALLOW_BELOW, block_above: float = BLOCK_ABOVE) -> str:
    if score < allow_below:
        return "YAYINLA"
    if score > block_above:
        return "ENGELLE"
    return "KARANTINA"


def moderate(pipe, text: str) -> dict:
    score = float(pipe.predict_proba([text])[0, 1])
    return {"text": text, "score": round(score, 3), "decision": decide(score)}


if __name__ == "__main__":
    model = joblib.load("models/baseline.joblib")
    for t in sys.argv[1:] or ["Bu ürünü hiç beğenmedim ama kargo hızlıydı"]:
        print(moderate(model, t))
