import os
import pandas as pd
import streamlit as st
import plotly.express as px

def ozelliketkisi():
    # ── Dosya kontrolü
    csv_path = "model/feature_importance.csv"
    if not os.path.exists(csv_path):
        st.error("❌ Özellik skorları bulunamadı. Lütfen önce train_model.py dosyasını çalıştırın.")
        st.stop()

    # ── Veri
    df = pd.read_csv(csv_path)

    # ── Sidebar kontrolleri
    FONT_SIZE = st.sidebar.slider("Grafik yazı boyutu", 10, 24, 16)
    TITLE_SIZE = FONT_SIZE + 4
    TICK_SIZE  = max(10, FONT_SIZE - 3)

    top_n = st.sidebar.slider("Kaç özellik gösterilsin?", min_value=5, max_value=30, value=20)

    # ── Fig stil yardımcı
    def style_fig(fig, *, title=None, x_title=None, y_title=None, showlegend=False, margin=(0,0,30,0)):
        ml, mr, mt, mb = margin
        if title:
            fig.update_layout(title=dict(text=title, font=dict(size=TITLE_SIZE)))
        fig.update_layout(
            font=dict(size=FONT_SIZE),
            legend=dict(font=dict(size=FONT_SIZE-2)),
            margin=dict(l=ml, r=mr, t=mt, b=mb),
            showlegend=showlegend,
        )
        fig.update_xaxes(title_font=dict(size=FONT_SIZE), tickfont=dict(size=TICK_SIZE))
        fig.update_yaxes(title_font=dict(size=FONT_SIZE), tickfont=dict(size=TICK_SIZE))
        if x_title is not None:
            fig.update_xaxes(title_text=x_title)
        if y_title is not None:
            fig.update_yaxes(title_text=y_title)
        return fig

    # ── İlk tablo
    st.subheader("📄 İlk Özellikler")
    st.dataframe(df.head(top_n))

    # ─────────────────────────────────────────────────────────
    # 1) Kümülatif Önem (Line Plot, Plotly)
    # ─────────────────────────────────────────────────────────
    st.markdown("### 📊 Kümülatif Önem")
    df_sorted = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df_sorted["cumulative_importance"] = df_sorted["importance"].cumsum()
    # normalize edilmemiş ise son değer >1 olabilir; görsel amaçlı % dilimine çevirelim
    total_imp = df_sorted["importance"].sum()
    if total_imp > 0:
        df_sorted["cum_importance_pct"] = 100 * df_sorted["cumulative_importance"] / total_imp
    else:
        df_sorted["cum_importance_pct"] = 0

    disp = df_sorted.head(top_n).copy()
    disp["rank"] = disp.index + 1

    fig_line = px.line(
        disp,
        x="rank",
        y="cum_importance_pct",
        markers=True
    )
    # 80% referans çizgisi
    fig_line.add_hline(y=80, line_dash="dash", line_color="#888",
                       annotation_text="80%", annotation_position="top left",
                       annotation=dict(font=dict(size=TICK_SIZE)))
    fig_line = style_fig(
        fig_line,
        title="Kümülatif Özellik Katkısı",
        x_title="Özellik Sırası",
        y_title="Kümülatif Önem (%)",
        showlegend=False
    )
    st.plotly_chart(fig_line, use_container_width=True)

    # ─────────────────────────────────────────────────────────
    # 2) Özellik Türüne Göre Ortalama Önem (Bar, Plotly)
    # ─────────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### 🔍 Özellik Türüne Göre Ortalama Önem")
        if "feature" in df.columns and "importance" in df.columns:
            tmp = df.copy()
            tmp["group"] = tmp["feature"].astype(str).apply(lambda x: x.split("_")[0] if "_" in x else x)
            group_avg = (
                tmp.groupby("group", as_index=False)["importance"]
                .mean(numeric_only=True)
                .sort_values("importance", ascending=False)
            )
            fig_group = px.bar(
                group_avg.sort_values("importance"),
                x="importance",
                y="group",
                orientation="h"
            )
            fig_group = style_fig(
                fig_group,
                title="Özellik Gruplarının Ortalama Önemi",
                x_title="Ortalama Önem",
                y_title="Özellik Grubu",
                showlegend=False
            )
            st.plotly_chart(fig_group, use_container_width=True)
        else:
            st.info("Gerekli sütunlar (feature, importance) bulunamadı.")

    # ─────────────────────────────────────────────────────────
    # 3) Önem Yoğunluk Grafiği (Histogram/Density, Plotly)
    # ─────────────────────────────────────────────────────────
    with c2:
        st.markdown("### 🌡️ Önem Yoğunluğu")
        if "importance" in df.columns:
            # probability density ile histogram
            fig_kde = px.histogram(
                df, x="importance",
                nbins=30,
                histnorm="probability density",
                opacity=0.85
            )
            fig_kde = style_fig(
                fig_kde,
                title="Özellik Önem Dağılımı",
                x_title="Önem Skoru",
                y_title="Yoğunluk",
                showlegend=False
            )
            st.plotly_chart(fig_kde, use_container_width=True)
        else:
            st.info("Gerekli sütun (importance) bulunamadı.")

    # Açıklama
    st.info("""
    Bu panelde modelin fiyat tahmininde hangi özelliklere ne kadar önem verdiğini inceleyebilirsiniz.  
    • **Kümülatif önem**: En etkili ilk N özelliğin toplam katkısını gösterir .  
    • **Grup ortalamaları**: Aynı gruba ait özelliklerin ortalama etkisi.  
    • **Yoğunluk**: Önem puanlarının dağılımı (olasılık yoğunluğu).
    """)
