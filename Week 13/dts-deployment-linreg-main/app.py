import os
import pickle

from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

def prediksi(fitur):
    """Linear Regression: intercept + jumlah (koefisien x nilai fitur)."""
    return model["intercept"] + sum( c * x for c, x in zip(model["coef"], fitur))


def format_rupiah(juta):
    """Ubah angka (juta rupiah) menjadi teks yang mudah dibaca."""
    if juta >= 1000:
        return f"Rp {juta / 1000:.2f} miliar".replace(".", ",")
    return f"Rp {juta:,.0f} juta".replace(",", ".")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        luas_tanah = float(request.form["luas_tanah"])
        luas_bangunan = float(request.form["luas_bangunan"])
        kamar_tidur = int(request.form["kamar_tidur"])
        jarak_pusat = float(request.form["jarak_pusat"])
    except (KeyError, ValueError):
        return render_template(
            "index.html", error="Semua kolom harus diisi dengan angka."
        )

    if min(luas_tanah, luas_bangunan, jarak_pusat) < 0 or kamar_tidur < 1:
        return render_template(
            "index.html", error="Angka tidak boleh negatif dan kamar minimal 1."
        )

    hasil = prediksi([luas_tanah, luas_bangunan, kamar_tidur, jarak_pusat])
    hasil = max(hasil, 0)

    return render_template(
        "index.html",
        hasil=format_rupiah(hasil),
        input={
            "luas_tanah": luas_tanah,
            "luas_bangunan": luas_bangunan,
            "kamar_tidur": kamar_tidur,
            "jarak_pusat": jarak_pusat,
        },
    )


if __name__ == "__main__":
    app.run(debug=True)
