"""Türkçe metin normalizasyonu. Hem eğitimde hem canlı uygulamada aynı fonksiyon kullanılmalı."""
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")      # "aptaaaal" -> "aptaal"
_SPACES = re.compile(r"\s+")


def tr_lower(text: str) -> str:
    # Python'un lower() fonksiyonu İ ve I harflerini Türkçe'ye göre çevirmez.
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize(text) -> str:
    if not isinstance(text, str):
        return ""
    text = tr_lower(text)
    text = _URL.sub(" url ", text)
    text = _MENTION.sub(" @kullanici ", text)
    text = _REPEAT.sub(r"\1\1", text)
    text = _SPACES.sub(" ", text).strip()
    return text
