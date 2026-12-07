"""Otomatik İçerik Moderasyon Sistemi - Streamlit arayüzü.
Çalıştırma:  streamlit run app.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path
 
import pandas as pd
import streamlit as st
 
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
 
import store  
from engine import available_engines, load_engine  
from moderate import decide  
 
_icon = ROOT / "assets" / "icon.png"
st.set_page_config(page_title="İçerik Moderasyon Sistemi",
                   page_icon=str(_icon) if _icon.exists() else None, layout="wide")
 
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"], .block-container { padding-top: 3.5rem !important; }
    /* Streamlit'in varsayılan "Deploy" düğmesini ve menüsünü gizle */
    [data-testid="stAppDeployButton"], .stDeployButton, [data-testid="stToolbar"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)
 
DECISION_LABEL = {"YAYINLA": "Yayınlandı", "KARANTINA": "Şüpheli (insan onayı)", "ENGELLE": "Engellendi"}
KARAR_GOSTER = {"YAYINLA": "YAYINLA", "KARANTINA": "ŞÜPHELİ", "ENGELLE": "ENGELLE"}
STOP = set("bir bu şu ve ile de da ki mi mu ne çok daha için ama gibi ben sen o biz siz onlar var yok değil "
           "olarak kadar sonra önce ya hem her bi şey en "
           "user url bile böyle diye nasıl kim iyi bana".split())
 
 
@st.cache_resource(show_spinner="Model yükleniyor...")
def get_engine(kind: str):
    return load_engine(kind)
 
 
def run_model(engine, texts, allow_below, block_above):
    scores = engine.predict_proba(texts)
    return [(float(s), decide(float(s), allow_below, block_above)) for s in scores]
 
 
# ----------------------------------------------------------------- kenar çubuğu
engines = available_engines()
st.sidebar.title("Ayarlar")
if not engines:
    st.error("Model bulunamadı. `models/baseline.joblib` oluşturmak için önce "
             "`python src/prepare_data.py` ve `python src/train_baseline.py` çalıştır.")
    st.stop()
 
engine_label = st.sidebar.selectbox("Model", list(engines))
kind = engines[engine_label]
allow_below, block_above = st.sidebar.slider(
    "Eşikler: altı yayınlanır, üstü engellenir, arası şüpheli", 0.0, 1.0, (0.30, 0.70), 0.05)
st.sidebar.caption(f"Skor < {allow_below:.2f}: yayınla · {allow_below:.2f}–{block_above:.2f}: şüpheli · "
                   f"> {block_above:.2f}: engelle")
 
try:
    engine = get_engine(kind)
except Exception as exc:  # torch/transformers eksik, model klasörü bozuk vb.
    st.error(f"Model yüklenemedi: {exc}")
    st.stop()
 
st.title("Otomatik İçerik Moderasyon Sistemi")
st.caption("Türkçe yorumlarda saldırgan dil / siber zorbalık tespiti")
 
tab_live, tab_batch, tab_admin = st.tabs(["Canlı Moderasyon", "Toplu İşlem (CSV)", "Yönetici Paneli"])
 
# ------------------------------------------------------------ sekme 1: canlı
with tab_live:
    st.subheader("Yorum Yaz")
    st.write("Yorum 'Gönder'e basıldığı anda modele gider; skora göre yayınlanır, şüpheli bulunursa insan onayına alınır ya da engellenir.")
    examples = ["Bu ürünü hiç beğenmedim ama kargo hızlıydı", "Sen ne anlarsın aptal herif", "Bugün hava çok güzel"]
    with st.form("comment_form", clear_on_submit=False):
        comment = st.text_area("Yorumun", height=110, placeholder="Yorumunuzu buraya yazın...")
        sent = st.form_submit_button("Gönder", type="primary")
    st.caption("Denemek için: " + " · ".join(f"“{e}”" for e in examples))
 
    if sent:
        if not comment.strip():
            st.warning("Boş yorum gönderilemez.")
        else:
            (score, decision), = run_model(engine, [comment], allow_below, block_above)
            store.log_many([(comment, score, decision, "canli", kind)])
            if decision == "YAYINLA":
                st.success("Yorum başarıyla yayınlandı.")
            elif decision == "KARANTINA":
                st.warning("Yorumunuz incelenmek üzere moderatöre gönderildi.")
            else:
                st.error("İçeriğiniz saldırgan dil / zorbalık içerdiği için engellendi.")
            st.progress(min(max(score, 0.0), 1.0), text=f"Zorbalık skoru: {score:.3f}")
 
    df_all = store.fetch_all()
    live = df_all[(df_all["origin"] == "canli") & (df_all["final"] == "YAYINLA")] if not df_all.empty else df_all
    st.subheader("Yayınlanan yorumlar")
    if live.empty:
        st.info("Henüz yayınlanmış yorum yok.")
    else:
        for _, r in live.head(10).iterrows():
            st.markdown(f"> {r['text']}")
 
# ----------------------------------------------------------- sekme 2: toplu
with tab_batch:
    st.subheader("Toplu Yorum Moderasyonu")
    st.write("İçinde yorumların olduğu bir CSV dosyası yükle; tüm yorumlar taranır, temiz olanlar ayrı indirilir.")
    up = st.file_uploader("CSV dosyası", type=["csv"])
    if up is not None:
        try:
            data = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Dosya okunamadı: {exc}")
            data = None
        if data is not None and not data.empty:
            col = st.selectbox("Yorum sütunu", list(data.columns),
                               index=next((i for i, c in enumerate(data.columns)
                                           if str(c).lower() in ("text", "yorum", "comment", "tweet")), 0))
            save_log = st.checkbox("Sonuçları yönetici paneline de kaydet", value=True)
            if st.button("Tara", type="primary"):
                texts = data[col].fillna("").astype(str).tolist()
                import time
                t0 = time.perf_counter()
                with st.spinner(f"{len(texts)} yorum taranıyor..."):
                    res = run_model(engine, texts, allow_below, block_above)
                dt_s = time.perf_counter() - t0
                out = data.copy()
                out["skor"] = [round(s, 4) for s, _ in res]
                out["karar"] = [d for _, d in res]
                st.session_state["batch_out"] = out
                st.session_state["batch_time"] = (len(texts), dt_s)
                if save_log:
                    store.log_many([(t, s, d, "toplu", kind) for t, (s, d) in zip(texts, res)])
 
    out = st.session_state.get("batch_out")
    if out is not None:
        n, secs = st.session_state["batch_time"]
        st.success(f"{n} yorum {secs:.1f} saniyede tarandı ({n / max(secs, 1e-9):.0f} yorum/sn, bu bilgisayarda).")
        c1, c2, c3 = st.columns(3)
        c1.metric("Yayınlanabilir", int((out["karar"] == "YAYINLA").sum()))
        c2.metric("Şüpheli", int((out["karar"] == "KARANTINA").sum()))
        c3.metric("Engellenen", int((out["karar"] == "ENGELLE").sum()))
        shown = out.assign(karar=out["karar"].map(KARAR_GOSTER))  # ekranda ve indirmede "ŞÜPHELİ"
        st.dataframe(shown, use_container_width=True, height=300)
        clean = out[out["karar"] == "YAYINLA"].drop(columns=["skor", "karar"])
        d1, d2 = st.columns(2)
        d1.download_button("Temizlenmiş dosyayı indir (sadece yayınlanabilirler)",
                           clean.to_csv(index=False).encode("utf-8-sig"), "temiz_yorumlar.csv", "text/csv")
        d2.download_button("Tüm sonuçları indir",
                           shown.to_csv(index=False).encode("utf-8-sig"), "moderasyon_sonuclari.csv", "text/csv")
 
# ------------------------------------------------------------ sekme 3: panel
with tab_admin:
    st.subheader("Yönetici Paneli")
    df = store.fetch_all()
    if df.empty:
        st.info("Henüz işlenmiş yorum yok. 'Canlı Moderasyon' ya da 'Toplu İşlem' sekmesinden yorum gönder.")
    else:
        total = len(df)
        blocked = int((df["final"] == "ENGELLE").sum())
        pending = df[(df["final"] == "KARANTINA")]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Toplam yorum", total)
        m2.metric(f"Engellenen (%{100 * blocked / total:.1f})", blocked)
        m3.metric("Şüpheli (onay bekliyor)", len(pending))
        m4.metric("Yayınlanan", int((df["final"] == "YAYINLA").sum()))
 
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Karar dağılımı**")
            dist = df["final"].map(lambda x: DECISION_LABEL.get(x, x)).value_counts()
            st.bar_chart(dist)
        with g2:
            st.markdown("**Günlük engellenen yorum sayısı**")
            blk = df[df["final"] == "ENGELLE"]
            if blk.empty:
                st.caption("Henüz engellenen yorum yok.")
            else:
                # Çubuk grafik: tek bir güne ait veri olsa bile görünür (çizgi grafik en az 2 nokta ister).
                st.bar_chart(blk.groupby(blk["ts"].dt.strftime("%Y-%m-%d")).size())
 
        st.markdown("**Engellenen yorumlarda en sık geçen kelimeler**")
        words = Counter()
        for t in df[df["final"] == "ENGELLE"]["text"]:
            t = re.sub(r"@\w+|https?://\S+|www\.\S+", " ", t)  # @USER ve linkleri say(ma)
            for w in re.findall(r"[a-zçğıöşüâîû]{3,}", t.lower().replace("İ", "i").replace("I", "ı")):
                if w not in STOP:
                    words[w] += 1
        if words:
            top = pd.DataFrame(words.most_common(15), columns=["kelime", "adet"]).set_index("kelime")
            st.bar_chart(top)
        else:
            st.caption("Henüz engellenen yorum yok.")
 
        st.markdown("**Şüpheli yorumlar (insan onayı bekleyen yorumlar)**")
        if pending.empty:
            st.caption("Bekleyen yorum yok.")
        else:
            for _, r in pending.head(20).iterrows():
                a, b, c = st.columns([6, 1, 1])
                a.write(f"{r['text']}  \n`skor {r['score']:.2f}`")
                if b.button("Yayınla", key=f"ok{r['id']}"):
                    store.review(r["id"], "YAYINLA")
                    st.rerun()
                if c.button("Engelle", key=f"no{r['id']}"):
                    store.review(r["id"], "ENGELLE")
                    st.rerun()
 
        with st.expander("Son kayıtlar"):
            recent = df[["ts", "text", "score", "decision", "final", "origin", "engine"]].head(100).copy()
            recent["decision"] = recent["decision"].map(KARAR_GOSTER)
            recent["final"] = recent["final"].map(KARAR_GOSTER)
            st.dataframe(recent, use_container_width=True)
        if st.button("Tüm kayıtları sil"):
            store.clear_all()
            st.rerun()
 
    st.markdown("---")
    st.markdown("**Model başarım ölçümleri (test seti)**")
    mpath = ROOT / "reports" / "baseline_metrics.json"
    if mpath.exists():
        mt = json.loads(mpath.read_text(encoding="utf-8"))["test"]
        st.write(f"Baseline, saldırgan sınıf: Precision {mt['precision']:.2f} · Recall {mt['recall']:.2f} · F1 {mt['f1']:.2f}")
    st.write("BERTurk (Colab, eşik 0.50), saldırgan sınıf: Precision 0.76 · Recall 0.66 · F1 0.71")
 