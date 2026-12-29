import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app, info  # noqa: E402
from zat import FITUR, ZAT, muat_data, setahun  # noqa: E402

klien = TestClient(app)
PROFIL = {k: v[0] for k, v in info["pilihan"].items()}


def test_health():
    assert klien.get("/health").json()["jumlah_zat"] == 16


def test_halaman():
    assert "Pemakaian Zat" in klien.get("/").text


def test_prediksi_semua_zat():
    r = klien.post("/api/predict", json=PROFIL)
    assert r.status_code == 200 and len(r.json()) == 16
    assert all(0 <= x["skor_model"] <= 1 for x in r.json())


def test_input_salah_ditolak():
    for badan in [{}, {**PROFIL, "Age": "12"}, {**PROFIL, "SS": 99}]:
        assert klien.post("/api/predict", json=badan).status_code == 422, badan


def test_fitur_tanpa_zat():
    assert not set(FITUR) & set(ZAT)


def test_data_dan_target(tmp_path):
    f = tmp_path / "x.csv"
    pd.DataFrame({"Semer": ["CL0", "CL0", "CL2"], **{z: ["CL0", "CL3", "CL6"] for z in ZAT}}).to_csv(f, index=False)
    d = muat_data(f)
    assert len(d) == 2 and list(setahun(d, "Meth")) == [0, 1]
