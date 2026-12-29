"""Latih model: python train.py Drug_Consumption.csv"""
import json
import sys
from pathlib import Path

import joblib
import sklearn

from zat import latih, muat_data

folder = Path(__file__).parent / "models"
folder.mkdir(exist_ok=True)
model, info = latih(muat_data(sys.argv[1]))
info["versi_sklearn"] = sklearn.__version__
joblib.dump(model, folder / "model.joblib", compress=3)
(folder / "info.json").write_text(json.dumps(info, indent=2))
for z, h in info["zat"].items():
    print(f"{z:10s} setahun {h['porsi_setahun']*100:5.1f}%  {h['model']:20s} PR-AUC {h['pr_auc']:.2f} (dasar {h['pr_auc_dasar']:.2f}, {h['kali_dasar']:.1f}x)  recall {h['recall']:.2f} precision {h['precision']:.2f}")
