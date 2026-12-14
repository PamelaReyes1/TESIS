"""Desglose EXPLORATORIO del conjunto externo por origen y condición de captura (clasificados a mano por inspección
visual de 05_diagnostico/paneles/externas_*.jpg, índice = fila de conjunto_externo incluidas). No se usa para elegir nada."""
import json, math
import numpy as np, pandas as pd
from pathlib import Path
from comun_nuevo import W  # noqa: E402
G = {"esp32": [0, 15, 16, 17, 18, 19, 23, 24, 26, 28, 29, 30, 31, 32, 33, 52],
     "vinedo": [11, 12, 25, 34, 37, 39, 41, 42, 43, 44, 49, 55, 59, 65, 66],
     "movil_empaque_mano_mesa": [1, 2, 3, 4, 5, 6, 7, 9, 10, 14, 21, 51],
     "primer_plano": [8, 20, 22, 46, 47, 48, 50, 53, 54, 57, 58, 69],
     "estudio_internet": [13, 27, 35, 36, 38, 40, 45, 56, 60, 61, 62, 63, 64, 67, 68]}
CAL = {27: "ilustracion_no_foto", 31: "uva_apenas_visible", 32: "uva_apenas_visible", 68: "fondo_transparente", 61: "marca_de_agua",
       23: "muy_oscura", 24: "muy_oscura"}
assert sorted(sum(G.values(), [])) == list(range(70))
e = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); e = e[e.incluida].reset_index(drop=True)
import sys
MOD = sys.argv[1] if len(sys.argv) > 1 else "FINAL_E3_mnv3_R_fondo"
p = pd.read_csv(W / "04_evaluacion/final" / MOD / "predicciones_externo.csv")
assert (p.image_id.values == e.image_id.values).all()
o = {i: g for g, v in G.items() for i in v}
p["origen"] = [o[i] for i in range(70)]; p["calidad"] = [CAL.get(i, "") for i in range(70)]
p["resolucion"] = [f"{int(a)}x{int(b)}" for a, b in zip(e.ancho, e.alto)]
p.to_csv(W / "05_diagnostico" / f"externo_por_origen_{MOD}.csv", index=False, encoding="utf-8-sig")
def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    c = (k + z * z / 2) / (n + z * z); m = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(c - m, 2), round(c + m, 2)]
filas = []
for g, d in list(p.groupby("origen")) + [("TODAS", p)]:
    f = dict(origen=g, n=len(d), aciertos=int(d.acierto.sum()), exactitud=round(d.acierto.mean(), 2), ic95_wilson=wilson(int(d.acierto.sum()), len(d)))
    for c in ["Pudricion Alta", "Pudricion leve", "Sano"]:
        s = d[d.clase_real == c]; f[f"{c} (aciertos/n)"] = f"{int(s.acierto.sum())}/{len(s)}"
    filas.append(f)
t = pd.DataFrame(filas); t.to_csv(W / "05_diagnostico" / f"externo_metricas_por_origen_{MOD}.csv", index=False, encoding="utf-8-sig")
print(t.to_string())
print("\nESP32: matriz real x predicha"); d = p[p.origen == "esp32"]; print(pd.crosstab(d.clase_real, d.clase_predicha))
print("\nESP32 detalle:"); print(d[["image_id", "clase_real", "clase_predicha", "confianza", "calidad"]].to_string())
print("\nsin problemas de calidad:", p[p.calidad == ""].acierto.mean().round(2), "n", (p.calidad == "").sum())
