"""API demo klasifikasi pemakaian zat. Jalankan: uvicorn app:app --reload"""
import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from zat import FITUR, KATEGORI, SKOR

DASAR = Path(__file__).parent
model = joblib.load(DASAR / "models" / "model.joblib")
info = json.loads((DASAR / "models" / "info.json").read_text())
app = FastAPI(title="Klasifikasi Pemakaian Zat (Demo Akademik)")


class Profil(BaseModel):
    Age: str
    Gender: str
    Education: str
    Country: str
    Nscore: float = 0
    Escore: float = 0
    Oscore: float = 0
    AScore: float = 0
    Cscore: float = 0
    Impulsive: float = 0
    SS: float = 0


@app.get("/")
def halaman():
    return FileResponse(DASAR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "jumlah_zat": len(model)}


@app.get("/api/info")
def ambil_info():
    return info


@app.post("/api/predict")
def predict(p: Profil):
    d = p.model_dump()
    for k in KATEGORI:
        if d[k] not in info["pilihan"][k]:
            raise HTTPException(422, f"Nilai {k} tidak dikenal.")
    for k in SKOR:
        lo, hi = info["batas_skor"][k]
        if not lo <= d[k] <= hi:
            raise HTTPException(422, f"{k} harus antara {lo:.2f} dan {hi:.2f}.")
    x = pd.DataFrame([d])[FITUR]
    hasil = []
    for z, m in model.items():
        h = info["zat"][z]
        skor = float(m.predict_proba(x)[0, 1])
        hasil.append({"zat": z, "nama": info["nama"][z], "skor_model": round(skor, 3),
                      "ambang": round(h["ambang"], 3), "di_atas_ambang": skor >= h["ambang"],
                      "porsi_responden": round(h["porsi_setahun"], 3)})
    return sorted(hasil, key=lambda r: -r["skor_model"])
