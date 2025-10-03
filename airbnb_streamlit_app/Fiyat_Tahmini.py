# Fiyat_Tahmini.py
import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
#  CSS: Streamlit widget ve başlık yazı boyutlarını büyütmek için
# =============================================================================
def inject_widget_fonts(label_size=22, title_size=28):
    st.markdown(
        f"""
        <style>
        :root {{
          --label-size: {label_size}px;
          --title-size: {title_size}px;
          --base-size: {max(14, label_size-2)}px;
        }}

        /* Sayfa başlıkları */
        h1, h2, h3, [data-testid="stHeader"] h1 {{
          font-size: var(--title-size) !important;
          line-height: 1.25 !important;
        }}

        /* Tüm ana içerik alanındaki temel yazı büyüsün */
        section.main, section.main * {{
          font-size: var(--base-size);
        }}

        /* Widget etiketleri */
        div[data-testid="stSlider"] > label,
        div[data-testid="stSelectbox"] > label,
        div[data-testid="stMultiSelect"] > label,
        div[data-testid="stNumberInput"] > label,
        div[data-testid="stTextInput"] > label {{
          font-size: var(--label-size) !important;
          line-height: 1.2 !important;
        }}

        /* Slider üzerindeki değer baloncuğu */
        div[data-testid="stThumbValue"] > div {{
          font-size: var(--label-size) !important;
        }}

        /* Selectbox içindeki seçili değer */
        div[data-testid="stSelectbox"] > div div[role="combobox"] {{
          font-size: var(--label-size) !important;
        }}
        /* Açılır menüdeki seçeneklerin yazısı */
        div[role="listbox"] div[role="option"] {{
          font-size: var(--label-size) !important;
        }}

        /* Multiselect seçili etiket yazıları */
        div[data-testid="stMultiSelect"] span {{
          font-size: var(--label-size) !important;
        }}

        /* Number input (oklar ve alan) */
        div[data-testid="stNumberInput"] input {{
          font-size: var(--label-size) !important;
        }}

        /* Metric bileşenleri */
        div[data-testid="stMetricLabel"] {{
          font-size: var(--label-size) !important;
        }}
        div[data-testid="stMetricValue"] {{
          font-size: calc(var(--label-size) + 8px) !important;
        }}

        /* Sidebar içindeki widget etiketleri */
        section[data-testid="stSidebar"] div[data-testid="stSlider"] > label,
        section[data-testid="stSidebar"] div[data-testid="stSelectbox"] > label,
        section[data-testid="stSidebar"] div[data-testid="stMultiSelect"] > label {{
          font-size: var(--label-size) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# =============================================================================
#  Yardımcılar
# =============================================================================
CANDIDATES = [
    "data/airbnb_temizlenmis.csv",
    "airbnb_temizlenmis.csv",
    "data/airbnb_temizlenmi.csv",  # olası yazım hatasına tolerans
]

def _load_geo_ranges():
    """Lat/Lon için makul slider aralıklarını veriden çıkar (yoksa güvenli default)."""
    data_path = next((p for p in CANDIDATES if os.path.exists(p)), None)
    if not data_path:
        # İstanbul civarı güvenli varsayılan
        return (40.5, 41.7, 41.0), (28.0, 29.5, 29.0)

    df = pd.read_csv(data_path, low_memory=False)
    norm = {c: c.lower().replace("_", "") for c in df.columns}
    lat_col = next((c for c, n in norm.items() if n in {"latitude", "lat"}), None)
    lon_col = next((c for c, n in norm.items() if n in {"longitude", "lon", "lng", "long"}), None)
    if not lat_col or not lon_col:
        return (40.5, 41.7, 41.0), (28.0, 29.5, 29.0)

    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=[lat_col, lon_col])
    if df.empty:
        return (40.5, 41.7, 41.0), (28.0, 29.5, 29.0)

    lat_min = float(df[lat_col].quantile(0.01))
    lat_max = float(df[lat_col].quantile(0.99))
    lon_min = float(df[lon_col].quantile(0.01))
    lon_max = float(df[lon_col].quantile(0.99))
    lat_def = float(df[lat_col].median())
    lon_def = float(df[lon_col].median())
    return (lat_min, lat_max, lat_def), (lon_min, lon_max, lon_def)

def _ensure_feature_names(model):
    """Modelden feature isimlerini güvenli şekilde al."""
    fn = getattr(model, "feature_names_in_", None)
    if fn is not None and len(fn) > 0:
        return list(fn)
    # XGBoost booster isimleri
    try:
        return list(model.get_booster().feature_names)
    except Exception:
        pass
    # Son çare: importance CSV
    imp_path = "model/feature_importance.csv"
    if os.path.exists(imp_path):
        df = pd.read_csv(imp_path)
        if {"feature", "importance"}.issubset(df.columns):
            return list(df["feature"].values)
    st.error("Modelin feature isimleri bulunamadı.")
    st.stop()

def _add_if_exists(container, name, value):
    if name in container:
        container[name] = float(value)

def _compute_ratios(input_vals):
    """Eğitimde varsa kullanılan oran özelliklerini hesapla."""
    acc  = input_vals.get("accommodates", None)
    beds = input_vals.get("beds", None)
    bedr = input_vals.get("bedrooms", None)
    bath = input_vals.get("bathrooms_numeric", None)

    def safe_div(a, b):
        try:
            a = float(a); b = float(b)
            if b == 0: return 0.0
            return float(a / b)
        except Exception:
            return 0.0

    return {
        "bedrooms_per_person":      safe_div(bedr, acc),
        "beds_per_person":          safe_div(beds, acc),
        "beds_per_bedroom":         safe_div(beds, bedr),
        "bathrooms_per_bedroom":    safe_div(bath, bedr),
        "accommodates_per_bedroom": safe_div(acc, bedr),
    }

def _style_fig(fig, *, font_size=18, title=None, x_title=None, y_title=None,
               showlegend=False, margin=(0,0,30,0), tick_size=None, title_size=None):
    """Plotly figleri tek yerden stilize et."""
    if tick_size is None:
        tick_size = max(10, font_size - 3)
    if title_size is None:
        title_size = font_size + 6
    ml, mr, mt, mb = margin
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=title_size)))
    fig.update_layout(
        font=dict(size=font_size),
        legend=dict(font=dict(size=font_size - 2)),
        margin=dict(l=ml, r=mr, t=mt, b=mb),
        showlegend=showlegend,
    )
    fig.update_xaxes(title_font=dict(size=font_size), tickfont=dict(size=tick_size))
    fig.update_yaxes(title_font=dict(size=font_size), tickfont=dict(size=tick_size))
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig

def _load_price_distribution():
    """Eğitim veri setinden price_clean dağılımı (grafikler için)."""
    data_path = next((p for p in CANDIDATES if os.path.exists(p)), None)
    if not data_path:
        return None
    df = pd.read_csv(data_path, low_memory=False)
    if ("price_clean" not in df.columns) or (not pd.api.types.is_numeric_dtype(df["price_clean"])):
        if "price" in df.columns:
            df["price_clean"] = (
                df["price"].astype(str)
                .str.replace(r"[^\d\.\-]", "", regex=True)
                .str.replace(",", "", regex=False)
                .astype(float)
            )
        else:
            return None
    x = df["price_clean"].dropna().astype(float)
    if x.empty: return None
    return x

# =============================================================================
#  Ana Sayfa
# =============================================================================
def fiyattahmini():
    # Sidebar: yazı boyutu (Grafikler + Widget CSS)
    FONT_SIZE = st.sidebar.slider("Yazı boyutu (grafik & formlar)", 14, 32, 22)
    TITLE_SIZE = FONT_SIZE + 8
    TICK_SIZE  = max(12, FONT_SIZE - 2)

    # Widget yazılarını büyüt
    inject_widget_fonts(label_size=FONT_SIZE, title_size=TITLE_SIZE)

    # Model & meta yükle
    model_path = "model/price_model.pkl"
    if not os.path.exists(model_path):
        st.error("❌ Model bulunamadı. Lütfen önce train_model.py dosyasını çalıştırın.")
        st.stop()

    model = joblib.load(model_path)
    feature_names = _ensure_feature_names(model)

    meta = {}
    meta_path = "model/meta.json"
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    target_transform = meta.get("transform", None)  # "log1p" ise expm1 geri dönüşümü

    st.subheader("📥 Bilgilerinizi Girin")
    col1, col2 = st.columns(2)

    with col1:
        accommodates = st.slider("👥 Kaç kişilik konaklama?", 1, 16, 4)
        beds         = st.slider("🛏️ Yatak Sayısı", 0, 16, 2)
        bedrooms     = st.slider("🚪 Yatak Odası Sayısı", 0, 10, 1)
        bathrooms    = st.slider("🛁 Banyo Sayısı", 0.0, 6.0, 1.0, step=0.5)

    with col2:
        availability_365 = st.slider("📅 Yıllık Müsaitlik (gün)", 0, 365, 180)
        minimum_nights   = st.slider("📉 Minimum Gece", 1, 60, 2)
        maximum_nights   = st.slider("📈 Maksimum Gece", 1, 365, 90)

    col3, col4 = st.columns(2)
    with col3:
        number_of_reviews    = st.slider("🗣️ Yorum Sayısı", 0, 1000, 10)
    with col4:
        review_scores_rating = st.slider("⭐ Puan (0–100)", 0, 100, 90)

    # Oda tipi seçenekleri, model kolonlarından türet
    room_feats = sorted([f for f in feature_names if f.startswith("room_type_")])
    room_labels = [f.replace("room_type_", "") for f in room_feats] if room_feats else \
                  ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
    room_type = st.selectbox("🏠 Oda Tipi", room_labels)

    # Lokasyon OHE varsa kullanıcıya sun
    loc_feats = sorted([f for f in feature_names if f.startswith("location_name_")])
    location_name = None
    if loc_feats:
        locations = sorted([f.replace("location_name_", "") for f in loc_feats])
        location_name = st.selectbox("📍 Lokasyon", locations, index=0)

    # Lat/Lon modelde varsa slider göster
    lat_lon_vals = {}
    if ("latitude" in feature_names) or ("longitude" in feature_names):
        (lat_min, lat_max, lat_def), (lon_min, lon_max, lon_def) = _load_geo_ranges()
        c1, c2 = st.columns(2)
        with c1:
            lat_in = st.slider("🧭 Enlem (Latitude)", float(lat_min), float(lat_max), float(lat_def))
        with c2:
            lon_in = st.slider("🧭 Boylam (Longitude)", float(lon_min), float(lon_max), float(lon_def))
        lat_lon_vals = {"latitude": lat_in, "longitude": lon_in}

    # Segmented amenities varsa çoklu seçim (opsiyonel)
    amen_feats = sorted([f for f in feature_names if f.startswith("segmented_amenities_")])
    selected_amens = []
    if amen_feats:
        amen_labels = [f.replace("segmented_amenities_", "") for f in amen_feats][:25]
        selected_amens = st.multiselect("🧩 Olanaklar (ilk 25)", amen_labels, default=[])

    # ------------------------------ Girdi vektörü ------------------------------
    # 1) Tüm feature'ları 0 başlat
    input_data = {fn: 0.0 for fn in feature_names}

    # 2) Sayısallar
    numeric_vals = {
        "accommodates": accommodates,
        "beds": beds,
        "bedrooms": bedrooms,
        "bathrooms_numeric": bathrooms,
        "availability_365": availability_365,
        "minimum_nights": minimum_nights,
        "maximum_nights": maximum_nights,
        "minimum_nights_avg_ntm": minimum_nights,
        "maximum_nights_avg_ntm": maximum_nights,
        "number_of_reviews": number_of_reviews,
        "review_scores_rating": review_scores_rating,
    }
    numeric_vals.update(lat_lon_vals)  # lat/lon varsa ekle

    for k, v in numeric_vals.items():
        _add_if_exists(input_data, k, v)

    # 3) Oran özellikleri (modelde varsa)
    base_for_ratios = {
        "accommodates": input_data.get("accommodates", 0.0),
        "beds":         input_data.get("beds", 0.0),
        "bedrooms":     input_data.get("bedrooms", 0.0),
        "bathrooms_numeric": input_data.get("bathrooms_numeric", 0.0),
    }
    ratios = _compute_ratios(base_for_ratios)
    for k, v in ratios.items():
        _add_if_exists(input_data, k, v)

    # 4) One-hot: room_type
    for fn in room_feats:
        if fn == f"room_type_{room_type}":
            input_data[fn] = 1.0

    # 5) One-hot: location_name
    if location_name is not None:
        target_col = f"location_name_{location_name}"
        if target_col in input_data:
            input_data[target_col] = 1.0

    # 6) One-hot: segmented_amenities
    for amen in selected_amens:
        col = f"segmented_amenities_{amen}"
        if col in input_data:
            input_data[col] = 1.0

    # 7) Tahmin
    input_df = pd.DataFrame([input_data], columns=feature_names)
    raw_pred = float(model.predict(input_df)[0])

    # 8) Hedef dönüşümü geri al
    if target_transform == "log1p":
        predicted_price = float(np.expm1(raw_pred))
    else:
        predicted_price = raw_pred

    # ------------------------------ Çıktılar ------------------------------
    st.subheader("📢 Tahmin Edilen Fiyat")

    # A) Gösterge (number+gauge)
    price_dist = _load_price_distribution()
    if price_dist is not None and not price_dist.empty:
        p01, p50, p90, p99 = price_dist.quantile([0.01, 0.50, 0.90, 0.99]).astype(float)
        axis_max = float(max(p99, predicted_price) * 1.1)
        delta_ref = float(p50)
    else:
        p01 = p50 = p90 = p99 = None
        axis_max = max(100.0, predicted_price * 1.5)
        delta_ref = predicted_price

    gauge = go.Figure(go.Indicator(
        mode="number+gauge+delta",
        value=predicted_price,
        number={"prefix": "$", "valueformat": ",.2f"},
        delta={"reference": delta_ref, "relative": False, "valueformat": ",.2f"},
        gauge={
            "axis": {"range": [0, axis_max]},
            "bar": {"thickness": 0.35},
            "threshold": {"line": {"color": "red", "width": 2},
                          "thickness": 0.75,
                          "value": predicted_price},
        },
        title={"text": "Tahmin Edilen Fiyat"}
    ))
    gauge = _style_fig(
        gauge,
        font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
        x_title=None, y_title=None, showlegend=False, margin=(0,0,10,0)
    )
    st.plotly_chart(gauge, use_container_width=True)

    # B) Fiyat dağılımı (eğitim verisi) içinde tahmin çizgisi
    if price_dist is not None and not price_dist.empty:
        x = price_dist.copy()
        x = x[(x >= x.quantile(0.01)) & (x <= x.quantile(0.99))]  # uçları kırp
        # Freedman–Diaconis ile bin sayısı
        iqr = x.quantile(0.75) - x.quantile(0.25)
        if iqr > 0:
            bin_width = 2 * iqr * (len(x) ** (-1/3))
            nbins = int((x.max() - x.min()) / bin_width) if bin_width > 0 else 50
        else:
            nbins = 50
        nbins = max(20, min(100, nbins))

        fig_hist = px.histogram(pd.DataFrame({"price_clean": x}), x="price_clean", nbins=nbins,
                                histnorm=None, opacity=0.9)
        fig_hist.add_vline(
            x=predicted_price, line_color="#e74c3c", line_width=2,
            annotation_text="Tahmin", annotation_position="top",
            annotation=dict(font=dict(size=TICK_SIZE))
        )
        if p50 is not None:
            fig_hist.add_vline(
                x=float(p50), line_dash="dash", line_color="#2ca02c",
                annotation_text="Medyan", annotation_position="top",
                annotation=dict(font=dict(size=TICK_SIZE))
            )
        fig_hist.update_xaxes(tickprefix="$", tickformat=",")
        fig_hist = _style_fig(
            fig_hist, font_size=FONT_SIZE, title_size=TICK_SIZE, tick_size=TICK_SIZE,
            title="Eğitim Fiyat Dağılımı (tahmin konumu)", x_title="Fiyat ($)", y_title="Adet"
        )

        # başlığı tam ortaya al
        fig_hist.update_layout(title_x=0.4)  # (= title={"x": 0.5})

        st.plotly_chart(fig_hist, use_container_width=True)

    # ⚠️ Özellik önem grafiği istenmediği için kaldırıldı.


