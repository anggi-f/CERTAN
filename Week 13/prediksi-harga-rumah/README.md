# Prediksi Harga Rumah (Linear Regression)

Aplikasi web Flask yang memprediksi harga rumah dari luas tanah, luas bangunan,
jumlah kamar tidur, dan jarak ke pusat kota.

## Struktur
- `train_model.py` : melatih model dan menyimpannya ke `model.pkl`
- `app.py`         : aplikasi Flask (memuat `model.pkl`)
- `templates/index.html` : tampilan form dan hasil
- `requirements.txt` : daftar library beserta versinya

## Menjalankan di laptop
    conda create --name deploy-rumah python=3.9
    conda activate deploy-rumah
    pip install -r requirements.txt
    python train_model.py
    python app.py
Buka http://127.0.0.1:5000/

## Deploy ke Render
- Build Command : `pip install -r requirements.txt`
- Start Command : `gunicorn app:app`
- Environment Variable : `PYTHON_VERSION` = `3.9.18`
- Instance Type : Free
