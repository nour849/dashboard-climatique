"""
prepare_data.py — à lancer UNE SEULE FOIS
Charge les fichiers ERA5 .nc et sauvegarde en parquet
incluant les précipitations (tp).
"""
import xarray as xr
import numpy as np
import pandas as pd
import os

FILES = [
    "2m temperature.nc",
    "204b296c06adf3404362213266b355e2.nc",
    "5ae7460e0ed681a0d6a1297fab7eeea0.nc",
    "ec89269f184b0caf5801584d6147de65.nc",
    "ef94df0e0e5a0888d0f5c8d11bcec1fa.nc",
]

print("⏳ Chargement des fichiers .nc …")
datasets = []
for f in FILES:
    if os.path.exists(f):
        print(f"   ✅ {f}")
        ds = xr.open_dataset(f).sel(
            latitude=slice(38, 30),
            longitude=slice(-7, 15)
        )
        datasets.append(ds)
    else:
        print(f"   ⚠️  Introuvable : {f}")

ds_reg = xr.merge(datasets, compat="override")
print(f"\n📦 Variables trouvées : {list(ds_reg.data_vars)}")

# Conversion DataFrame
df = ds_reg.to_dataframe().reset_index()

# Renommage
rename_map = {}
for col in df.columns:
    if col in ["valid_time", "time"]:
        rename_map[col] = "date"
    elif col == "t2m":
        rename_map[col] = "t2m_c"
    elif col == "sst":
        rename_map[col] = "sst_c"
df.rename(columns=rename_map, inplace=True)

# Vent
if "u10" in df.columns and "v10" in df.columns:
    df["wind_speed"] = np.sqrt(df["u10"]**2 + df["v10"]**2)

# Précipitations tp : conversion m → mm
if "tp" in df.columns:
    df["tp_mm"] = df["tp"] * 1000
    print("✅ Précipitations converties en mm")
else:
    df["tp_mm"] = np.nan
    print("⚠️  tp absent — tp_mm mis à NaN")

# Conversion Kelvin → Celsius
if "t2m_c" in df.columns and df["t2m_c"].mean() > 100:
    print("🌡️  Conversion Kelvin → Celsius")
    df["t2m_c"] = df["t2m_c"] - 273.15
if "sst_c" in df.columns and df["sst_c"].dropna().mean() > 100:
    df["sst_c"] = df["sst_c"] - 273.15

# Colonnes temporelles
df["date"]   = pd.to_datetime(df["date"])
df["year"]   = df["date"].dt.year
df["month"]  = df["date"].dt.month
df["doy"]    = df["date"].dt.day_of_year
df["season"] = df["month"].map({
    12:"Hiver",1:"Hiver",2:"Hiver",
    3:"Printemps",4:"Printemps",5:"Printemps",
    6:"Été",7:"Été",8:"Été",
    9:"Automne",10:"Automne",11:"Automne",
})

# Garder uniquement les colonnes utiles
cols = ["date","year","month","doy","season",
        "latitude","longitude",
        "t2m_c","sst_c","wind_speed","tp_mm"]
df = df[[c for c in cols if c in df.columns]]

print(f"\n✅ {len(df):,} lignes × {df.shape[1]} colonnes")
print(f"   Période  : {df['year'].min()} → {df['year'].max()}")
print(f"   Colonnes : {list(df.columns)}")
print(df.head(3))

df.to_parquet("era5_data.parquet", index=False)
size_mb = os.path.getsize("era5_data.parquet") / 1024 / 1024
print(f"\n✅ Sauvegardé : era5_data.parquet ({size_mb:.1f} Mo)")
print("➜  Lancez maintenant : python app.py")
