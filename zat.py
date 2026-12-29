"""Logika data dan model untuk semua zat. Dipakai bersama oleh notebook, training, dan API."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KATEGORI = ["Age", "Gender", "Education", "Country"]
SKOR = ["Nscore", "Escore", "Oscore", "AScore", "Cscore", "Impulsive", "SS"]
FITUR = KATEGORI + SKOR
NAMA = {"Alcohol": "Alkohol", "Amphet": "Amfetamin", "Amyl": "Amil nitrit", "Benzos": "Benzodiazepin",
        "Cannabis": "Ganja", "Coke": "Kokain", "Crack": "Crack", "Ecstasy": "Ekstasi", "Heroin": "Heroin",
        "Ketamine": "Ketamin", "Legalh": "Legal highs (NPS)", "LSD": "LSD", "Meth": "Metamfetamin",
        "Mushrooms": "Jamur ajaib", "Nicotine": "Nikotin", "VSA": "Zat inhalan (VSA)"}
ZAT = list(NAMA)


def muat_data(sumber):
    """Baca Drug_Consumption.csv dan buang responden yang mengaku memakai obat fiktif (Semer)."""
    d = pd.read_csv(sumber)
    return d[d["Semer"] == "CL0"].reset_index(drop=True)


def setahun(d, z):
    """1 = memakai zat itu dalam setahun terakhir (CL3 sampai CL6)."""
    return d[z].isin(["CL3", "CL4", "CL5", "CL6"]).astype(int)


def pernah(d, z):
    return (d[z] != "CL0").astype(int)


def kandidat_model():
    def pipa(m):
        return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), KATEGORI),
                                                     (StandardScaler(), SKOR)), m)
    return {
        "Tebakan dasar": pipa(DummyClassifier(strategy="prior")),
        "Logistic Regression": pipa(LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        "Random Forest": pipa(RandomForestClassifier(n_estimators=150, min_samples_leaf=20,
                                                     class_weight="balanced", random_state=42, n_jobs=1)),
    }


def latih_satu(d, z):
    """Satu zat: pilih model dan ambang lewat validasi silang di data latih, laporkan di data uji."""
    X, y = d[FITUR], setahun(d, z)
    X_l, X_u, y_l, y_u = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    lipat = StratifiedKFold(5, shuffle=True, random_state=42)
    cv, ambang, uji = {}, {}, {}
    for nama, m in kandidat_model().items():
        p_cv = cross_val_predict(m, X_l, y_l, cv=lipat, method="predict_proba")[:, 1]
        cv[nama] = float(average_precision_score(y_l, p_cv))
        if nama == "Tebakan dasar":
            continue
        pr, rc, t = precision_recall_curve(y_l, p_cv)
        f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
        ambang[nama] = float(t[f1.argmax()])
    terpilih = max(ambang, key=cv.get)
    model = kandidat_model()[terpilih].fit(X_l, y_l)
    p = model.predict_proba(X_u)[:, 1]
    yp = (p >= ambang[terpilih]).astype(int)
    dasar = float(y_u.mean())
    pr_auc = float(average_precision_score(y_u, p))
    uji = {"porsi_setahun": float(y.mean()), "porsi_pernah": float(pernah(d, z).mean()),
           "model": terpilih, "ambang": ambang[terpilih], "pr_auc": pr_auc, "pr_auc_dasar": dasar,
           "kali_dasar": pr_auc / dasar, "roc_auc": float(roc_auc_score(y_u, p)),
           "recall": float(recall_score(y_u, yp, zero_division=0)),
           "precision": float(precision_score(y_u, yp, zero_division=0)),
           "f1": float(f1_score(y_u, yp, zero_division=0)), "jumlah_positif_uji": int(y_u.sum())}
    return model, uji


def latih(d):
    modele, hasil = {}, {}
    for z in ZAT:
        modele[z], hasil[z] = latih_satu(d, z)
    info = {"jumlah": int(len(d)), "jumlah_uji": int(round(len(d) * 0.2)), "zat": hasil, "nama": NAMA,
            "pilihan": {k: sorted(d[k].unique().tolist()) for k in KATEGORI},
            "batas_skor": {k: [float(d[k].min()), float(d[k].max())] for k in SKOR},
            "korelasi": pd.DataFrame({z: setahun(d, z) for z in ZAT}).corr().round(3).to_dict()}
    return modele, info
