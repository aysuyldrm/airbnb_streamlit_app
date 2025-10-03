# Veri_Analizi.py
import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib

# ───────────────────────────
# Yardımcılar
# ───────────────────────────
def _find_geo_columns(df: pd.DataFrame):
    norm = {c: c.lower().replace("_", "").replace(" ", "") for c in df.columns}
    lat_col = next((c for c, n in norm.items() if n in {"latitude", "lat"}), None)
    lon_col = next((c for c, n in norm.items() if n in {"longitude", "lon", "lng", "long"}), None)
    return lat_col, lon_col

def _normalize_geo(s: pd.Series, max_abs: float):
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().empty:
        return s
    med = s.abs().median()
    if pd.notna(med) and med <= max_abs:
        return s
    for _ in range(12):
        s = s / 10.0
        med = s.abs().median()
        if pd.notna(med) and med <= max_abs:
            break
    return s

def _safe_bounds(s: pd.Series, low, high):
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[(s >= low) & (s <= high)]
    if s.empty:
        return (low, high)
    q1, q99 = s.quantile(0.01), s.quantile(0.99)
    lo, hi = float(min(q1, q99)), float(max(q1, q99))
    if lo == hi:
        lo, hi = lo - 0.001, hi + 0.001
    return lo, hi

# Global fig stilcisi
def _style_fig(fig, *, font_size=16, title=None, x_title=None, y_title=None,
               legend=True, margin=(0, 0, 30, 0), tick_size=None, title_size=None):
    if tick_size is None:
        tick_size = max(10, font_size - 3)
    if title_size is None:
        title_size = font_size + 4
    ml, mr, mt, mb = margin
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=title_size)))
    fig.update_layout(
        font=dict(size=font_size),
        legend=dict(font=dict(size=font_size - 2)),
        margin=dict(l=ml, r=mr, t=mt, b=mb),
        showlegend=legend,
    )
    fig.update_xaxes(title_font=dict(size=font_size), tickfont=dict(size=tick_size))
    fig.update_yaxes(title_font=dict(size=font_size), tickfont=dict(size=tick_size))
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig

# ───────────────────────────
# Ana Sayfa
# ───────────────────────────
def veri_analizi():
    # Yazı boyutu kontrolü
    FONT_SIZE = st.sidebar.slider("Grafik yazı boyutu", 10, 24, 16)
    TITLE_SIZE = FONT_SIZE + 4
    TICK_SIZE = max(10, FONT_SIZE - 3)

    # Veri yolu (sabit)
    data_path = "data/airbnb_temizlenmis.csv"
    if not os.path.exists(data_path):
        st.error("❌ Temizlenmiş veri (data/airbnb_temizlenmis.csv) bulunamadı.")
        st.stop()

    df = pd.read_csv(data_path, low_memory=False)

    # Enlem/Boylam sütunlarını bul ve normalize et
    lat_col, lon_col = _find_geo_columns(df)
    if not lat_col or not lon_col:
        st.error("Veride enlem/boylam kolonu bulunamadı (latitude/longitude).")
        st.stop()

    df = df.copy()
    df[lat_col] = _normalize_geo(df[lat_col], max_abs=90.0)
    df[lon_col] = _normalize_geo(df[lon_col], max_abs=180.0)

    # Dünyadaki geçerli aralık
    mask_valid = df[lat_col].between(-90, 90) & df[lon_col].between(-180, 180)
    valid = df[mask_valid].copy()
    base = valid if not valid.empty else df
    if valid.empty:
        st.warning("Geçerli enlem/boylam içeren kayıt bulunamadı (ham değerlerin ölçeği bozulmuş olabilir). "
                   "Otomatik ölçek düzeltmesi uygulandı; slider'lar geniş aralıkta.")

    # price_clean yoksa price'tan üret
    if ("price_clean" not in df.columns) or (not pd.api.types.is_numeric_dtype(df["price_clean"])):
        if "price" in df.columns:
            df["price_clean"] = (
                df["price"].astype(str)
                .str.replace(",", "", regex=False).str.replace("$", "", regex=False)
                .str.extract(r"(\-?\d+(?:\.\d+)?)")[0].astype(float)
            )
        else:
            df["price_clean"] = float("nan")

    # accommodates segmenti
    if "accommodates" in df.columns:
        def _seg(x):
            try:
                x = float(x)
            except Exception:
                return "Bilinmiyor"
            if x <= 2: return "1-2 Kişi"
            if x <= 4: return "3-4 Kişi"
            if x <= 6: return "5-6 Kişi"
            if x <= 8: return "7-8 Kişi"
            return "9+ Kişi"
        df["accommodates_segment"] = df["accommodates"].apply(_seg)

    # Slider sınırları
    lat_min, lat_max = _safe_bounds(base[lat_col], -90.0, 90.0)
    lon_min, lon_max = _safe_bounds(base[lon_col], -180.0, 180.0)

    st.subheader("📍 Enlem/Boylam’a Göre Filtreleme")
    c1, c2 = st.columns(2)
    with c1:
        lat_range = st.slider(
            f"Enlem (latitude) aralığı [{lat_col}]",
            min_value=float(lat_min), max_value=float(lat_max),
            value=(float(lat_min), float(lat_max))
        )
    with c2:
        lon_range = st.slider(
            f"Boylam (longitude) aralığı [{lon_col}]",
            min_value=float(lon_min), max_value=float(lon_max),
            value=(float(lon_min), float(lon_max))
        )

    # Filtre uygula
    m = (
        df[lat_col].between(lat_range[0], lat_range[1]) &
        df[lon_col].between(lon_range[0], lon_range[1]) &
        df[lat_col].between(-90, 90) &
        df[lon_col].between(-180, 180)
    )
    filtered_df = df[m].copy()
    st.write(f"📌 Seçili aralıkta **{len(filtered_df)}** ilan bulundu.")

    if filtered_df.empty:
        st.info("Seçtiğiniz aralıkta kayıt yok. Slider'ı genişletmeyi deneyin.")
        return

    # Temel metrikler
    avg_price = filtered_df["price_clean"].mean()
    avg_beds = filtered_df["beds"].mean() if "beds" in filtered_df.columns else float("nan")
    avg_reviews = filtered_df["number_of_reviews"].mean() if "number_of_reviews" in filtered_df.columns else float("nan")

    c1, c2, c3 = st.columns(3)
    c1.metric("💰 Ortalama Fiyat", f"${avg_price:,.2f}")
    c2.metric("🛏️ Ortalama Yatak Sayısı", f"{avg_beds:.1f}" if pd.notna(avg_beds) else "—")
    c3.metric("🗣️ Ortalama Yorum Sayısı", f"{avg_reviews:.0f}" if pd.notna(avg_reviews) else "—")

    # ───────────────────────────
    # 1) Fiyat Dağılımı
    # ───────────────────────────
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("💵 Fiyat Dağılımı")
        opt1, opt2, opt3 = st.columns([1, 1, 1])
        with opt1:
            cap_pct = st.slider("Üst yüzdeyi kırp", 90, 100, 99, step=1)
        with opt2:
            log_scale = st.checkbox("Log-ölçek", value=False)
        with opt3:
            norm_label = st.selectbox("Y ekseni", ["Adet", "Yüzde", "Yoğunluk"])
        norm_map = {"Adet": None, "Yüzde": "percent", "Yoğunluk": "probability density"}

        x = filtered_df["price_clean"].dropna().astype(float)
        if x.empty:
            st.info("Fiyat verisi yok.")
        else:
            lo = (100 - cap_pct) / 100.0
            q_lo, q_hi = x.quantile([lo, cap_pct / 100.0])
            x_clip = x[(x >= q_lo) & (x <= q_hi)]

            iqr = x_clip.quantile(0.75) - x_clip.quantile(0.25)
            if iqr > 0:
                bin_width = 2 * iqr * (len(x_clip) ** (-1/3))
                nbins = int((x_clip.max() - x_clip.min()) / bin_width) if bin_width > 0 else 50
            else:
                nbins = 50
            nbins = max(20, min(100, nbins))

            fig1 = px.histogram(
                pd.DataFrame({"price_clean": x_clip}),
                x="price_clean", nbins=nbins, histnorm=norm_map[norm_label],
                marginal="box", opacity=0.9
            )
            if log_scale:
                fig1.update_xaxes(type="log")

            mean_v = float(x_clip.mean())
            med_v = float(x_clip.median())
            fig1.add_vline(x=med_v, line_dash="dash", line_color="#ff8800",
                           annotation_text="Medyan", annotation_position="top",
                           annotation=dict(font=dict(size=TICK_SIZE)))
            fig1.add_vline(x=mean_v, line_dash="dot", line_color="#2ca02c",
                           annotation_text="Ortalama", annotation_position="top",
                           annotation=dict(font=dict(size=TICK_SIZE)))
            fig1.update_xaxes(tickprefix="$", tickformat=",")
            fig1.update_traces(hovertemplate="Fiyat: $%{x:,.0f}<br>Değer: %{y}<extra></extra>")

            fig1 = _style_fig(
                fig1,
                font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                x_title="Fiyat ($)",
                y_title={"Adet": "Adet", "Yüzde": "Yüzde (%)", "Yoğunluk": "Yoğunluk"}[norm_label],
                legend=False
            )
            st.plotly_chart(fig1, use_container_width=True)

    # ───────────────────────────
    # 2) Oda Tipine Göre Ortalama Fiyatlar
    # ───────────────────────────
    with c2:
        st.subheader("🏷️ Oda Tipine Göre Ortalama Fiyatlar")
        if "room_type" in filtered_df.columns:
            room_avg = (
                filtered_df.groupby("room_type", as_index=False)["price_clean"]
                .mean()
                .sort_values("price_clean", ascending=False)
            )
            fig2 = px.bar(room_avg, x="price_clean", y="room_type", orientation="h")
            fig2.update_xaxes(tickprefix="$", tickformat=",")
            fig2 = _style_fig(fig2, font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                              x_title="Ortalama Fiyat ($)", y_title="Oda Tipi", legend=False)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("‘room_type’ sütunu bulunamadı.")

    # ───────────────────────────
    # 3) Kişi Sayısı vs Fiyat
    # ───────────────────────────
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("👥 Kişi Sayısı vs Fiyat")
        if "accommodates" in filtered_df.columns:
            if "room_type" in filtered_df.columns:
                fig3 = px.scatter(filtered_df, x="accommodates", y="price_clean",
                                  color="room_type", opacity=0.7)
            else:
                fig3 = px.scatter(filtered_df, x="accommodates", y="price_clean", opacity=0.7)
            fig3.update_yaxes(tickprefix="$", tickformat=",")
            fig3 = _style_fig(fig3, font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                              x_title="Kişi Sayısı", y_title="Fiyat ($)")
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("‘accommodates’ sütunu bulunamadı.")

    # ───────────────────────────
    # 4) Korelasyon Isı Haritası
    # ───────────────────────────
    with c4:
        st.subheader("📈 Seçili Alan: En Yüksek Korelasyonlar")
        numeric_cols = filtered_df.select_dtypes(include="number")
        if "price_clean" in numeric_cols.columns and len(numeric_cols.columns) > 1:
            corr_series = numeric_cols.corr(numeric_only=True)["price_clean"].abs().sort_values(ascending=False)
            corr_series = corr_series.drop(labels=["price_clean"])
            top_corr_features = corr_series.head(20).index.tolist()
            if top_corr_features:
                corr_mat = numeric_cols[top_corr_features + ["price_clean"]].corr(numeric_only=True)
                fig4 = px.imshow(
                    corr_mat, color_continuous_scale="RdBu", zmin=-1, zmax=1,
                    aspect="auto", text_auto=True
                )
                # Hücre yazıları ve colorbar
                fig4.update_traces(textfont=dict(size=TICK_SIZE))
                fig4.update_coloraxes(colorbar=dict(
                    title=dict(text="Korelasyon", font=dict(size=FONT_SIZE)),
                    tickfont=dict(size=TICK_SIZE)
                ))
                fig4 = _style_fig(fig4, font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                                  x_title="", y_title="", legend=False)
                st.plotly_chart(fig4, use_container_width=True)
            else:
                st.info("Korelasyon için yeterli sayısal sütun bulunamadı.")
        else:
            st.info("Korelasyon hesaplamak için yeterli sayısal sütun yok.")

    # ───────────────────────────
    # 5) Model Özellik Önemi
    # ───────────────────────────
    c5, c6 = st.columns(2)
    with c5:
        st.subheader("🧠 Modeldeki Özelliklerin Önemi")
        model_path = "model/price_model.pkl"
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            if hasattr(model, "feature_names_in_") and hasattr(model, "feature_importances_"):
                imp = pd.DataFrame({
                    "Feature": model.feature_names_in_,
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False).head(20)
                fig5 = px.bar(imp.iloc[::-1], x="Importance", y="Feature", orientation="h")
                fig5 = _style_fig(fig5, font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                                  x_title="Önem", y_title="Özellik", legend=False)
                st.plotly_chart(fig5, use_container_width=True)
            else:
                st.info("Yüklenen model feature importance desteklemiyor.")
        else:
            st.warning("🎯 Model dosyası bulunamadı. Önce modeli eğitmelisiniz.")

    # ───────────────────────────
    # 6) Kişi Segmentine Göre Ortalama Fiyat
    # ───────────────────────────
    with c6:
        st.subheader("👪 Kişi Segmentine Göre Ortalama Fiyat")
        if "accommodates_segment" in filtered_df.columns:
            segment_avg = (
                filtered_df.groupby("accommodates_segment", as_index=False)["price_clean"]
                .mean()
                .sort_values("accommodates_segment")
            )
            fig6 = px.bar(segment_avg, x="accommodates_segment", y="price_clean")
            fig6.update_yaxes(tickprefix="$", tickformat=",")
            fig6 = _style_fig(fig6, font_size=FONT_SIZE, title_size=TITLE_SIZE, tick_size=TICK_SIZE,
                              x_title="Kişi Segmenti", y_title="Ortalama Fiyat ($)", legend=False)
            st.plotly_chart(fig6, use_container_width=True)
        else:
            st.info("‘accommodates_segment’ oluşturulamadı.")
