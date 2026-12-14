"""Segmenta cada clase en 'tomas' (disposición estable del racimo) usando diferencia con la foto anterior
y con la de 3 fotos antes (cambios lentos), y lista los picos para revisión."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
A = Path(sys.argv[1]); df = pd.read_csv(A / "inventario_dataset.csv")
def mini(p):
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (80, 60), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)          # sin brillo global: solo estructura
M = {r: mini(r) for r in df.ruta}
out = []
for c, d in df.groupby("clase", sort=False):
    d = d.sort_values("fecha_hora").reset_index(drop=True)
    e1 = [np.nan] + [float(np.abs(M[d.ruta[i]] - M[d.ruta[i - 1]]).mean()) for i in range(1, len(d))]
    d["dif_estr_1"] = e1
    d["dif_estr_6"] = [np.nan] * 6 + [float(np.abs(M[d.ruta[i]] - M[d.ruta[i - 6]]).mean()) for i in range(6, len(d))]
    out.append(d)
df = pd.concat(out, ignore_index=True)
med = df.dif_estr_1.median(); mad = (df.dif_estr_1 - med).abs().median()
U = med + 12 * mad
nueva = df.delta_s.isna() | (df.delta_s > 120) | (df.dif_estr_1 > max(U, .25))
df["toma_n"] = nueva.cumsum()
df["toma"] = df.clase.map({"Pudricion Alta": "A", "Pudricion leve": "L", "Sano": "S"}) + "_T" + df.toma_n.astype(str).str.zfill(3)
df.drop(columns="toma_n").to_csv(A / "inventario_dataset.csv", index=False, encoding="utf-8-sig")
print("umbral", round(max(U, .25), 3), "mediana", round(med, 3))
print(df.groupby("clase").toma.nunique().to_dict())
print(df.groupby(["clase", "toma"]).size().groupby(level=0).describe()[["count", "min", "50%", "max"]])
for c, d in df.groupby("clase"):
    s = d.groupby("toma").agg(n=("archivo", "size"), ini=("fecha_hora", "first"), fin=("fecha_hora", "last"),
                              deriva6=("dif_estr_6", "max"))
    print(c); print(s.to_string())
