# Klasifikasi Pemakaian 16 Zat dari Profil Kepribadian dan Demografi

Demo akademik. Jangan dipakai untuk menilai atau menyaring orang tertentu.

## Menjalankan (Windows, CMD, Python 3.11 atau lebih baru)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn app:app --reload

Buka http://127.0.0.1:8000. Tes: `pytest -v`. Latih ulang: `python train.py Drug_Consumption.csv`.

## Data
Drug Consumptions (UCI) dari Kaggle: 1.884 responden survei daring, 16 zat. 8 responden yang mengaku memakai obat fiktif "Semeron" dibuang, sisa 1.876. Mayoritas dari Inggris (56%) dan Amerika Serikat (30%).

## Metode
- Target per zat: memakai dalam setahun terakhir (CL3 sampai CL6) atau tidak.
- Fitur: usia, jenis kelamin, pendidikan, negara, 7 skor kepribadian. Etnis dan pemakaian zat lain tidak dipakai.
- Tiap zat: latih 80%, uji 20% (376 orang), stratified. Logistic Regression vs Random Forest dipilih dan ambangnya ditentukan lewat validasi silang 5 lipat di data latih.
- Ukuran utama PR-AUC dibanding tebakan dasar (porsi pemakai), bukan akurasi.

## Hasil uji

Lihat tabel lengkap di halaman web atau `models/info.json`. Ringkasnya:
- Model lebih baik dari tebakan dasar untuk semua zat selain alkohol (1,0×).
- Paling bisa dibedakan dari profil: crack (7,4×), heroin (4,5×), amil nitrit (3,0×), inhalan (3,3×). Tetapi pemakainya sedikit (4 sampai 7%), jadi presisinya rendah (15 sampai 21%) dan hasilnya tidak stabil.
- Paling kuat dalam nilai absolut: ganja (PR-AUC 0,90) dan nikotin (0,82), karena pemakainya memang separuh responden.

## Batasan
- Sinyal profil lemah sampai sedang; sebagian besar yang ditandai model sebagai pemakai zat langka ternyata bukan pemakai.
- Zat langka hanya punya sekitar 15 sampai 25 pemakai di data uji, jadi angkanya sangat bergoyang.
- Bukan data Indonesia dan tidak punya tahun, sehingga tidak bisa memprediksi tren atau zat terbanyak tahun depan. Untuk itu pakai survei BNN dan laporan UNODC.
