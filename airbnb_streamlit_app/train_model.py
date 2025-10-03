# train_model.py

import os, json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.cluster import KMeans
from xgboost import XGBRegressor

SEED = 42
np.random.seed(SEED)

# -------------------- yardımcılar --------------------
def money_to_float(s: pd.Series) -> pd.Series:
    x = s.astype(str).str.replace(r"[^\d,.\-]", "", regex=True)
    both = x.str.contains(",") & x.str.contains(r"\.")
    x = x.where(~both, x.str.replace(",", "", regex=False))
    only_comma = (~both) & x.str.contains(",")
    x = x.where(~only_comma, x.str.replace(",", ".", regex=False))
    return pd.to_numeric(x, errors="coerce")

def to_boolish(s: pd.Series) -> pd.Series:
    m = {"t":1,"true":1,"yes":1,"y":1,"1":1,"f":0,"false":0,"no":0,"n":0,"0":0}
    ss = s.astype(str).str.strip().str.lower()
    uniq = set(ss.dropna().unique())
    if uniq and uniq.issubset(m.keys()):
        return ss.map(m).astype(float)
    return pd.to_numeric(s, errors="coerce")

def find_geo_cols(cols):
    norm = {c: c.lower().replace("_", "") for c in cols}
    lat = next((c for c, n in norm.items() if n in {"latitude","lat"}), None)
    lon = next((c for c, n in norm.items() if n in {"longitude","lon","lng","long"}), None)
    return lat, lon

def safe_div(a, b):
    a = pd.to_numeric(a, errors="coerce")
    b = pd.to_numeric(b, errors="coerce").replace(0, np.nan)
    out = a / b
    return out.replace([np.inf, -np.inf], np.nan)

def safe_quantile_trim(df, col, lo=0.01, hi=0.99, min_rows=200):
    base = df[col].dropna()
    if base.shape[0] < max(50, min_rows):  # az veri -> sadece negatif/0 temizle
        out = df[df[col] > 0]
        print(f"[trim:{col}] low-data mode → kept {len(out)}/{len(df)}")
        return out
    p_lo, p_hi = base.quantile([lo, hi])
    out = df[df[col].between(max(1e-6, p_lo), p_hi)]
    if len(out) == 0:
        print(f"[trim:{col}] produced empty frame, skipping trim.")
        return df
    print(f"[trim:{col}] {len(out)}/{len(df)} kept between {p_lo:.2f}-{p_hi:.2f}")
    return out

def safe_geo_filter(df, lat_col, lon_col, min_keep=200):
    pre_n = len(df)
    mask = df[lat_col].between(-90, 90) & df[lon_col].between(-180, 180)
    out = df[mask]
    if len(out) == 0 or len(out) < min_keep:
        print(f"[geo] filtering would leave {len(out)} rows → SKIP")
        return df
    print(f"[geo] kept {len(out)}/{pre_n}")
    return out

def build_bins(y, bins=10):
    try:
        b = pd.qcut(y, q=bins, labels=False, duplicates="drop")
        if b.nunique() >= 2: return b
    except Exception: pass
    try:
        b = pd.cut(y, bins=bins, labels=False)
        if b.nunique() >= 2: return b
    except Exception: pass
    return None

# -------------------- 1) veri oku --------------------
CANDIDATES = [
    "airbnb_temizlenmisveri.csv",

]
path = next((p for p in CANDIDATES if os.path.exists(p)), None)
if not path:
    raise FileNotFoundError("Veri dosyası bulunamadı.")

df = pd.read_csv(path, low_memory=False)
print(f"[load] rows={len(df)} cols={len(df.columns)}")

# -------------------- 2) hedef ve temel temizlik --------------------
if "price_clean" not in df.columns or not pd.api.types.is_numeric_dtype(df["price_clean"]):
    if "price" not in df.columns:
        raise ValueError("Ne 'price_clean' ne de 'price' kolonu mevcut.")
    df["price_clean"] = money_to_float(df["price"])

df = df[df["price_clean"].notna()]
df = df[df["price_clean"] > 0]
print(f"[price>0] rows={len(df)}")

df = safe_quantile_trim(df, "price_clean", lo=0.01, hi=0.99, min_rows=200)
print(f"[after price trim] rows={len(df)}")

# sayısal kolonları zorla
num_cols = [
    "accommodates","beds","bedrooms","bathrooms","bathrooms_numeric",
    "availability_365","minimum_nights","maximum_nights",
    "minimum_nights_avg_ntm","maximum_nights_avg_ntm",
    "number_of_reviews","review_scores_rating",
]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# bathrooms_numeric üret
if "bathrooms_numeric" not in df.columns:
    if "bathrooms_text" in df.columns:
        df["bathrooms_numeric"] = pd.to_numeric(
            df["bathrooms_text"].astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce"
        )
    elif "bathrooms" in df.columns:
        df["bathrooms_numeric"] = pd.to_numeric(df["bathrooms"], errors="coerce")

# makul aralıklara clip (yoksa atlama)
clip_map = {
    "accommodates": (1, 20),
    "beds": (0, 30),
    "bedrooms": (0, 20),
    "bathrooms_numeric": (0, 15),
    "availability_365": (0, 365),
    "minimum_nights": (1, 90),
    "maximum_nights": (1, 365),
    "minimum_nights_avg_ntm": (1, 90),
    "maximum_nights_avg_ntm": (1, 365),
    "review_scores_rating": (0, 100),
}
for c, (lo, hi) in clip_map.items():
    if c in df.columns:
        df[c] = df[c].clip(lower=lo, upper=hi)

# -------------------- 3) lokasyon + boolean --------------------
if "location_name" not in df.columns:
    for cand in ["neighbourhood", "neighbourhood_cleansed", "city"]:
        if cand in df.columns:
            df["location_name"] = df[cand].astype(str); break
    else:
        df["location_name"] = "Other"
df["location_name"] = df["location_name"].fillna("Other").astype(str)

likely = [c for c in df.columns if c.startswith("has_")]
for c in ["has_availability","instant_bookable","host_is_superhost"]:
    if c in df.columns: likely.append(c)
for c in set(likely):
    df[c] = to_boolish(df[c])

# -------------------- 4) geo + tile/cluster (güvenli) --------------------
lat_col, lon_col = find_geo_cols(df.columns)
if lat_col and lon_col:
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=[lat_col, lon_col])
    df_geo_try = safe_geo_filter(df, lat_col, lon_col, min_keep=200)
    if len(df_geo_try) > 0:
        df = df_geo_try
    # tile
    try:
        n_lat, n_lon = 15, 15
        df["lat_bin"] = pd.cut(df[lat_col], bins=n_lat, labels=False, duplicates="drop")
        df["lon_bin"] = pd.cut(df[lon_col], bins=n_lon, labels=False, duplicates="drop")
        df["geo_tile"] = (
            df["lat_bin"].astype("Int64").astype(str) + "_" +
            df["lon_bin"].astype("Int64").astype(str)
        ).fillna("tile_nan")
    except Exception:
        df["geo_tile"] = "tile_nan"
    # cluster
    try:
        coords = df[[lat_col, lon_col]].dropna().values
        uniq = np.unique(coords, axis=0).shape[0]
        n_clusters = int(min(12, max(2, uniq // 200))) or 8
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=SEED)
        labels = pd.Series(index=df.index, dtype="Int64")
        valid = df[lat_col].notna() & df[lon_col].notna()
        labels.loc[valid] = km.fit_predict(df.loc[valid, [lat_col, lon_col]])
        df["geo_cluster"] = labels.fillna(-1).astype(int).astype(str)
    except Exception:
        df["geo_cluster"] = "-1"
    if "latitude" not in df.columns:  df["latitude"]  = df[lat_col]
    if "longitude" not in df.columns: df["longitude"] = df[lon_col]

print(f"[after geo] rows={len(df)}")

# -------------------- 5) oran özellikleri --------------------
if {"accommodates","bedrooms"}.issubset(df.columns):
    df["accommodates_per_bedroom"] = safe_div(df["accommodates"], df["bedrooms"])
    df["bedrooms_per_person"]     = safe_div(df["bedrooms"], df["accommodates"])
if {"beds","accommodates"}.issubset(df.columns):
    df["beds_per_person"]         = safe_div(df["beds"], df["accommodates"])
if {"beds","bedrooms"}.issubset(df.columns):
    df["beds_per_bedroom"]        = safe_div(df["beds"], df["bedrooms"])
if {"bathrooms_numeric","bedrooms"}.issubset(df.columns):
    df["bathrooms_per_bedroom"]   = safe_div(df["bathrooms_numeric"], df["bedrooms"])

# -------------------- 6) One-hot --------------------
cat_cols = []
if "room_type" in df.columns: cat_cols.append("room_type")
cat_cols.append("location_name")
if "segmented_amenities" in df.columns: cat_cols.append("segmented_amenities")
if "geo_tile" in df.columns: cat_cols.append("geo_tile")
if "geo_cluster" in df.columns: cat_cols.append("geo_cluster")

if cat_cols:
    df = pd.get_dummies(df, columns=cat_cols, drop_first=False)

# -------------------- 7) Özellik seti --------------------
TARGET = "price_clean"
if TARGET not in df.columns:
    raise ValueError("price_clean yok (temizlikten sonra).")

numeric_candidates = [
    "accommodates","beds","bedrooms","bathrooms_numeric",
    "availability_365","minimum_nights","maximum_nights",
    "minimum_nights_avg_ntm","maximum_nights_avg_ntm",
    "number_of_reviews","review_scores_rating",
    "latitude","longitude",
    "bedrooms_per_person","beds_per_person","beds_per_bedroom",
    "bathrooms_per_bedroom","accommodates_per_bedroom",
]
feature_columns = [c for c in numeric_candidates if c in df.columns]
feature_columns += [c for c in df.columns if c.startswith(
    ("room_type_","location_name_","segmented_amenities_","has_","geo_tile_","geo_cluster_")
)]
if not feature_columns:
    raise ValueError("Eğitim için uygun özellik bulunamadı.")

df = df.dropna(subset=[TARGET]).copy()
if len(df) < 10:
    raise ValueError(f"Çok az satır kaldı: {len(df)} (temizlik kriterlerini gevşet).")

X = df[feature_columns].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median(numeric_only=True)).fillna(0).astype("float32")

y = df[TARGET].astype("float32")
y_log = np.log1p(y)

print(f"[final] rows={len(df)} features={len(feature_columns)}")

# -------------------- 8) Split (stratify mümkünse) --------------------
bins = build_bins(y, bins=10)
X_trn, X_tst, y_trn, y_tst, ylog_trn, ylog_tst = train_test_split(
    X, y, y_log, test_size=0.2, random_state=SEED, stratify=bins if bins is not None else None
)
bins2 = build_bins(y_trn, bins=10)
X_tr, X_val, y_tr_log, y_val_log = train_test_split(
    X_trn, ylog_trn, test_size=0.2, random_state=SEED, stratify=bins2 if bins2 is not None else None
)

# -------------------- 9) Model --------------------
model = XGBRegressor(
    random_state=SEED,
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=7,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_lambda=1.2,
    reg_alpha=0.1,
    tree_method="hist",
    eval_metric="rmse",
)

# early stopping (sürüm güvenli)
try:
    model.fit(X_tr, y_tr_log, eval_set=[(X_val, y_val_log)],
              early_stopping_rounds=120, verbose=False)
except TypeError:
    try:
        from xgboost import callback as xgb_callback
        model.fit(X_tr, y_tr_log, eval_set=[(X_val, y_val_log)],
                  verbose=False,
                  callbacks=[xgb_callback.EarlyStopping(rounds=120, save_best=True)])
    except Exception:
        model.fit(X_tr, y_tr_log, verbose=False)

# -------------------- 10) Değerlendirme --------------------
pred_val  = np.expm1(model.predict(X_val)).clip(0, None)
pred_test = np.expm1(model.predict(X_tst)).clip(0, None)

rmse_val  = float(np.sqrt(mean_squared_error(np.expm1(y_val_log), pred_val)))
r2_val    = float(r2_score(np.expm1(y_val_log),  pred_val))
rmse_test = float(np.sqrt(mean_squared_error(y_tst,       pred_test)))
r2_test   = float(r2_score(y_tst,                        pred_test))

print(f"🧪 Valid RMSE: {rmse_val:.2f} | R2: {r2_val:.3f}")
print(f"🧪 Test  RMSE: {rmse_test:.2f} | R2: {r2_test:.3f}")

# -------------------- 11) Kaydet + meta --------------------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/price_model.pkl")
print("✅ Model başarıyla kaydedildi: model/price_model.pkl")

try:
    imp = pd.DataFrame({"feature": model.feature_names_in_,
                        "importance": model.feature_importances_}
          ).sort_values("importance", ascending=False)
    imp.to_csv("model/feature_importance.csv", index=False)
    print("📁 Özellik önemleri CSV olarak kaydedildi: model/feature_importance.csv")
except Exception as e:
    print("Özellik önemi kaydedilemedi:", e)

with open("model/meta.json", "w", encoding="utf-8") as f:
    json.dump({"transform": "log1p"}, f)
