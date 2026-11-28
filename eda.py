import pandas as pd
import numpy as np
import re
import calendar

FILE = "autokz2019.csv"
OUT = "autokz2019_clean.csv"

df = pd.read_csv(FILE, sep=";", decimal=",", encoding="utf-8")

rename_map = {
    "Год": "year",
    "Месяц": "month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Модификация": "modification",
    "Год выпуска": "manufacture_year",
    "Страна-производитель": "country",
    "Вид топлива": "fuel",
    "Объём двиг, л,": "engine_volume",
    "Коробка передач": "transmission",
    "Тип привода": "drive",
    "Сегмент": "segment",
    "Регион": "region",
    "Наименование дилерского центра": "dealer_center",
    "Тип клиента": "client_type",
    "Форма расчета": "payment_type",
    "Количество": "quantity",
    "Цена, USD": "price_usd",
    "Продажа, USD": "total_usd",
    "Область": "oblast",
    "Сегментация 2013": "segmentation_2013",
    "Класс 2013": "class_2013",
    "Сегментация Eng": "segmentation_eng",
    "Локализация производства": "localization",
}
df = df.rename(columns=rename_map)

drop_cols = ["modification", "client_type", "payment_type", "segment", "localization"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])
df = df.dropna(how="all").drop_duplicates()

country_map = {
    "германия": "DEU",
    "республика казахстан": "KAZ",
    "российская федерация": "RUS",
    "сша": "USA",
    "австрия": "AUT",
    "япония": "JPN",
    "корея": "KOR",
}
def country_to_alpha3(x):
    if pd.isna(x):
        return x
    s = str(x).strip().lower()
    return country_map.get(s, str(x).strip().upper()[:3])
df["country"] = df["country"].apply(country_to_alpha3)

fuel_map = {
    "бензин": "F",
    "дизель": "D",
    "электро": "E",
    "гибрид": "HYB",
}
df["fuel"] = df["fuel"].astype(str).str.strip().str.lower().map(fuel_map).fillna(df["fuel"])

def normalize_drive(x):
    if pd.isna(x):
        return x
    s = str(x).strip().lower()
    if any(k in s for k in ["4wd", "полный", "awd", "quattro"]):
        return "4WD"
    if any(k in s for k in ["передний", "fwd", "front"]):
        return "FWD"
    if any(k in s for k in ["задний", "rwd", "rear"]):
        return "RWD"
    return x
df["drive"] = df["drive"].apply(normalize_drive)

for col in ["quantity", "price_usd", "total_usd", "manufacture_year"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

def clean_engine(x):
    if pd.isna(x):
        return np.nan
    s = str(x).replace(",", ".").replace("L", "").replace("л", "").strip()
    s = re.sub(r"[^0-9.]", "", s)
    try:
        return float(s)
    except ValueError:
        return np.nan

df["engine_volume"] = df["engine_volume"].apply(clean_engine)
df.loc[
    (df["brand"].astype(str).str.contains("Chevrolet", case=False, na=False))
    & (df["model"].astype(str).str.contains("Niva", case=False, na=False))
    & (df["engine_volume"] > 10),
    "engine_volume",
] = 1.7
df.loc[
    (df["brand"].astype(str).str.contains("Jaguar", case=False, na=False))
    & (df["engine_volume"] > 10),
    "engine_volume",
] = 3.0

month_map = {
    "январь": 1, "февраль": 2, "март": 3, "апрель": 4,
    "май": 5, "июнь": 6, "июль": 7, "август": 8,
    "сентябрь": 9, "октябрь": 10, "ноябрь": 11, "декабрь": 12,
}
def make_date(row):
    y, m = row.get("year"), row.get("month")
    if pd.isna(y) or pd.isna(m):
        return pd.NaT
    m_num = month_map.get(str(m).strip().lower())
    if m_num is None:
        return pd.NaT
    y = int(y)
    last_day = calendar.monthrange(y, m_num)[1]
    return pd.Timestamp(year=y, month=m_num, day=last_day)

df["sale_date"] = df.apply(make_date, axis=1)
df = df.drop(columns=[c for c in ["year", "month"] if c in df.columns])

def norm_company(x):
    if pd.isna(x):
        return x
    s = str(x).strip().lower()
    if "mercur" in s or "меркур" in s:
        return "Mercur Auto"
    if "бавария" in s:
        return "Автоцентр-Бавария"
    if "бипэк" in s:
        return "БИПЭК АВТО"
    if "вираж" in s:
        return "Вираж"
    return str(x).strip()

df["company"] = df["company"].apply(norm_company)
df["region"] = df["region"].astype(str).str.strip().str.title()
df["oblast"] = df["oblast"].astype(str).str.strip().str.title()

def norm_trans(x):
    if pd.isna(x):
        return x
    s = str(x).strip().lower()
    if any(k in s for k in ["mt", "мт", "механ", "механика"]):
        return "Механика"
    if any(k in s for k in ["at", "ат", "акпп", "автомат", "s-tronic", "tiptronic", "steptronic"]):
        return "Автомат"
    return x

df["transmission"] = df["transmission"].apply(norm_trans)

for col in ["fuel", "transmission", "drive", "segmentation_2013", "class_2013"]:
    if col in df.columns:
        df[col] = df[col].astype("category")

df["sale_date"] = pd.to_datetime(df["sale_date"])
df["is_return"] = df["quantity"] < 0
df["is_wholesale"] = df["quantity"] >= 100

df.to_csv(OUT, sep=";", decimal=",", index=False, encoding="utf-8-sig")
print(f"Сохранено: {OUT}")

clean = df[df["quantity"] > 0].copy()
clean["revenue"] = clean["total_usd"].fillna(clean["price_usd"] * clean["quantity"])
clean["units"] = clean["quantity"]

print("Рынок: выручка =", clean["revenue"].sum())
print("Рынок: units =", clean["units"].sum())
print("Рынок: средний чек =", clean["revenue"].sum() / clean["units"].sum())

print("\nТоп-10 брендов по выручке:")
print(clean.groupby("brand")["revenue"].sum().sort_values(ascending=False).head(10))

print("\nТоп-10 регионов по количеству:")
print(clean.groupby("region")["units"].sum().sort_values(ascending=False).head(10))

mercur = clean[clean["company"] == "Mercur Auto"]
print("\nMercur Auto: units =", mercur["units"].sum())
print("Mercur Auto: revenue =", mercur["revenue"].sum())
print("Mercur Auto: avg check =", mercur["revenue"].sum() / mercur["units"].sum())
print("Доля по выручке =", mercur["revenue"].sum() / clean["revenue"].sum())
print("Доля по количеству =", mercur["units"].sum() / clean["units"].sum())

print("\nMercur Auto по брендам:")
print(mercur.groupby("brand").agg(units=("units", "sum"), revenue=("revenue", "sum")))

print("\nMercur Auto по регионам:")
print(mercur.groupby("region").agg(units=("units", "sum"), revenue=("revenue", "sum")))

print("\nMercur Auto по сегментам:")
print(mercur.groupby("segmentation_2013", observed=True).agg(
    units=("units", "sum"), revenue=("revenue", "sum")
))