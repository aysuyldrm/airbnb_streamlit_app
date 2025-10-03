import os
import pandas as pd
import streamlit as st
import plotly.express as px


def veri_Insightlar():
    data_path = "data/airbnb_temizlenmis.csv"
    if not os.path.exists(data_path):
        st.error("❌ CSV dosyası bulunamadı.")
        st.stop()

    df = pd.read_csv(data_path, low_memory=False)

    # ==== FONT KONTROLÜ (YAN PANEL) ====
    FONT_SIZE = st.sidebar.slider("Grafik yazı boyutu", 10, 24, 16)
    TITLE_SIZE = FONT_SIZE + 4
    TICK_SIZE  = max(10, FONT_SIZE - 3)
    LEGEND_SIZE = FONT_SIZE - 2

    def style_fig(fig, title=None, x_title=None, y_title=None, showlegend=False, margin=(0,0,30,0)):
        # margin: (l, r, t, b)
        ml, mr, mt, mb = margin
        if title:
            fig.update_layout(title=dict(text=title, font=dict(size=TITLE_SIZE)))
        fig.update_layout(
            font=dict(size=FONT_SIZE),
            legend=dict(font=dict(size=LEGEND_SIZE)),
            margin=dict(l=ml, r=mr, t=mt, b=mb),
            showlegend=showlegend,
        )
        if x_title is not None:
            fig.update_xaxes(title_text=x_title, title_font=dict(size=FONT_SIZE), tickfont=dict(size=TICK_SIZE))
        else:
            fig.update_xaxes(tickfont=dict(size=TICK_SIZE))
        if y_title is not None:
            fig.update_yaxes(title_text=y_title, title_font=dict(size=FONT_SIZE), tickfont=dict(size=TICK_SIZE))
        else:
            fig.update_yaxes(tickfont=dict(size=TICK_SIZE))
        return fig

    # 💵 price_clean (yoksa/sayısal değilse üret)
    if ("price_clean" not in df.columns) or (not pd.api.types.is_numeric_dtype(df["price_clean"])):
        if "price" in df.columns:
            df["price_clean"] = (
                df["price"].astype(str)
                .str.replace(r"[\$,]", "", regex=True)
                .astype(float)
            )
        else:
            st.error("Fiyat verisi bulunamadı (price / price_clean).")
            st.stop()

    # 🔤 Gruplama kolonu
    candidate_cols = [
        "location_name",
        "neighbourhood",
        "neighborhood",
        "neighbourhood_group_cleansed",
        "neighbourhood_cleansed",
        "city",
    ]
    group_col = next((c for c in candidate_cols if c in df.columns), None)
    if group_col == "neighbourhood_cleansed":
        if "location_name" in df.columns:
            group_label = "location_name"
        else:
            df["group_label"] = df["neighbourhood_cleansed"].astype(str)
            group_label = "group_label"
    else:
        group_label = group_col

    # 🧰 Yorum kolonu
    if "number_of_reviews" in df.columns:
        reviews_col = "number_of_reviews"
    elif "number_of_reviews_ltm" in df.columns:
        reviews_col = "number_of_reviews_ltm"
    elif "number_of_reviews_l30d" in df.columns:
        reviews_col = "number_of_reviews_l30d"
    else:
        reviews_col = None

    # 🎛️ Filtreler
    p1  = float(df["price_clean"].quantile(0.01))
    p99 = float(df["price_clean"].quantile(0.99))
    p90 = float(df["price_clean"].quantile(0.90))
    max_price = st.sidebar.slider(
        "💰 Maksimum Fiyat ($)",
        min_value=int(max(0, p1)),
        max_value=int(max(p1 + 1, p99)),
        value=int(max(p1 + 1, p90)),
        step=1,
    )
    if "room_type" in df.columns:
        room_types = sorted(df["room_type"].dropna().unique().tolist())
        selected_room_types = st.sidebar.multiselect(
            "🏷️ Oda Tipi Seçimi", options=room_types, default=room_types
        )
    else:
        selected_room_types = None

    m = df["price_clean"] <= max_price
    if selected_room_types is not None:
        m &= df["room_type"].isin(selected_room_types)
    filtered_df = df[m].copy()

    st.markdown("## 📊 Grafikler")
    col1, col2 = st.columns(2)

    # ---- Grafik 1: Oda Tipine Göre Fiyat Dağılımı (Box) ----
    with col1:
        st.markdown("#### 🏠 Oda Tipine Göre Fiyat Dağılımı")
        if ("room_type" in filtered_df.columns) and (not filtered_df.empty):
            fig1 = px.box(
                filtered_df,
                x="room_type",
                y="price_clean",
                points="outliers",
                color="room_type",
            )
            fig1.update_yaxes(tickprefix="$", tickformat=",.0f")
            fig1 = style_fig(fig1, x_title="Oda Tipi", y_title="Fiyat ($)", showlegend=False)
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("Bu grafik için 'room_type' ve yeterli veri gerekli.")

    # ---- Grafik 2: Bölge x Oda Tipi Isı Haritası ----
    with col2:
        st.markdown("#### 🗺️ Bölge ve Oda Tipi Kombinasyonu")
        if (group_label is not None) and ("room_type" in filtered_df.columns) and (not filtered_df.empty):
            heatmap_data = filtered_df.pivot_table(
                index=group_label, columns="room_type", values="price_clean", aggfunc="mean"
            )
            if heatmap_data.empty:
                st.info("Isı haritası için yeterli veri yok.")
            else:
                hm = heatmap_data.copy()
                hm.index = hm.index.astype(str)
                hm.columns = hm.columns.astype(str)

                fig2 = px.imshow(
                    hm,
                    text_auto=True,
                    color_continuous_scale="Magma",
                    aspect="auto",
                )
                # text puntolarını da büyüt
                fig2.update_traces(textfont=dict(size=TICK_SIZE))
                # colorbar yazıları
                fig2.update_coloraxes(colorbar=dict(
                    title=dict(text="Ortalama Fiyat ($)", font=dict(size=FONT_SIZE)),
                    tickfont=dict(size=TICK_SIZE)
                ))
                fig2 = style_fig(fig2, x_title="Oda Tipi", y_title="Bölge", margin=(0,0,30,0))
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Isı haritası için grup kolonu ve 'room_type' gerekli.")

    col3, col4 = st.columns(2)

    # ---- Grafik 3: Mahalle Bazlı Değer Skoru ----
    with col3:
        st.markdown("#### 📈 Mahalle Bazlı Değer Skoru")
        if (group_label is not None) and (reviews_col is not None):
            g = df[[group_label, "price_clean", reviews_col]].dropna()
            g = g[g["price_clean"] > 0]
            if g.empty:
                st.info("Skor hesaplamak için yeterli veri yok.")
            else:
                score_df = g.groupby(group_label, as_index=False)[["price_clean", reviews_col]].mean(numeric_only=True)
                score_df["value_score"] = score_df[reviews_col] / score_df["price_clean"]
                top_scores = score_df.sort_values("value_score", ascending=False).head(10)

                fig3 = px.bar(
                    top_scores.sort_values("value_score"),
                    x="value_score",
                    y=group_label,
                    orientation="h",
                    labels={"value_score": "Yorum / Fiyat Skoru", group_label: "Mahalle / Konum"},
                )
                fig3 = style_fig(fig3, margin=(0,0,30,0))
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Değer skoru için grup kolonu ve yorum sayısı kolonu gerekli.")

    # ---- Grafik 4: Oda Tipine Göre Ortalama Yorum Sayısı ----
    with col4:
        st.markdown("#### 💬 Oda Tipine Göre Ortalama Yorum Sayısı")
        if ("room_type" in filtered_df.columns) and (reviews_col is not None) and (not filtered_df.empty):
            review_avg = (
                filtered_df.groupby("room_type", as_index=False)[reviews_col]
                .mean()
                .sort_values(reviews_col, ascending=False)
            )
            fig4 = px.bar(
                review_avg,
                x="room_type",
                y=reviews_col,
                labels={"room_type": "Oda Tipi", reviews_col: "Ortalama Yorum Sayısı"},
            )
            fig4 = style_fig(fig4, margin=(0,0,30,0))
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Bu grafik için 'room_type' ve yorum sayısı kolonu gerekli.")

