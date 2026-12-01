"""
Melatih model Linear Regression dan menyimpannya ke model.pkl.

Jalankan:  python train_model.py

- Kalau ada file data.csv di folder ini, file itu yang dipakai.
  Kolom wajib: luas_tanah, luas_bangunan, kamar_tidur, jarak_pusat, harga
  (harga dalam juta rupiah).
- Kalau tidak ada, dibuat data contoh (sintetis) supaya project bisa langsung jalan.
"""
import csv
import os
import pickle

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FITUR = ["luas_tanah", "luas_bangunan", "kamar_tidur", "jarak_pusat"]
TARGET = "harga"


def buat_data_contoh(n=500, seed=42):
    rng = np.random.default_rng(seed)
    luas_tanah = rng.uniform(60, 300, n)
    luas_bangunan = np.minimum(rng.uniform(36, 250, n), luas_tanah)
    kamar_tidur = rng.integers(1, 6, n)
    jarak_pusat = rng.uniform(1, 25, n)
    harga = (
        100
        + 8 * luas_tanah
        + 6 * luas_bangunan
        + 40 * kamar_tidur
        - 12 * jarak_pusat
        + rng.normal(0, 80, n)
    )
    X = np.column_stack([luas_tanah, luas_bangunan, kamar_tidur, jarak_pusat])
    return X, harga


def baca_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    X = np.array([[float(b[k]) for k in FITUR] for b in baris])
    y = np.array([float(b[TARGET]) for b in baris])
    return X, y


if os.path.exists("data.csv"):
    print("Memakai data.csv")
    X, y = baca_csv("data.csv")
else:
    print("data.csv tidak ditemukan, memakai data contoh")
    X, y = buat_data_contoh()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"R2 : {r2_score(y_test, pred):.3f}")
print(f"MAE: {mean_absolute_error(y_test, pred):.1f} juta rupiah")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model tersimpan di model.pkl")
