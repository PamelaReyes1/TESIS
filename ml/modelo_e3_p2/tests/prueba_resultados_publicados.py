"""Comprueba, sin fotos ni modelo, que lo publicado es coherente: huellas de las particiones, separación por tomas,
métricas recalculadas desde las predicciones y, si el .keras está presente, su SHA-256.
Uso: python3 tests/prueba_resultados_publicados.py"""
import hashlib, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

R = Path(__file__).resolve().parents[1]
leer = lambda p: pd.read_csv(R / p, encoding="utf-8-sig")
js = lambda p: json.loads((R / p).read_text(encoding="utf-8"))

for n in ("particion_cv4", "particion_cv4_luz"):
    d = leer(f"01_particiones/{n}.csv")
    h = hashlib.sha256(d[["archivo", "pliegue", "excluida"]].to_csv(index=False).encode()).hexdigest()
    assert h == js(f"01_particiones/{n}.json")["sha256_particion"], n
    assert len(d) == 1218 and d.excluida.isna().sum() == 1217, n
    assert d.groupby("toma").pliegue.nunique().max() == 1, f"{n}: una toma está en dos pliegues"
tabla = leer("04_evaluacion/tabla_comparacion_cv.csv").set_index("experimento")
assert len(tabla) == 11
for e, f in tabla.iterrows():
    p = leer(f"03_experimentos/cv/{e}/predicciones_fuera_de_pliegue.csv")
    assert len(p) == 1217, e
    assert abs(accuracy_score(p.clase_real, p.clase_predicha) - f.accuracy) < 6e-4, e
    assert abs(f1_score(p.clase_real, p.clase_predicha, average="macro") - f.f1_macro) < 6e-4, e
x = leer("04_evaluacion/final/FINAL_E3_P2/predicciones_externo.csv")
assert len(x) == 70 and (x.clase_real == x.clase_predicha).sum() == 34
cfg = js("03_experimentos/final/FINAL_E3_P2/configuracion.json")
assert cfg["sha256_particion"] == js("01_particiones/particion_cv4_luz.json")["sha256_particion"]
m = R / "03_experimentos/final/FINAL_E3_P2" / cfg["modelo"]
estado = "no está en esta copia (repositorio privado)"
if m.exists():
    assert hashlib.sha256(m.read_bytes()).hexdigest() == cfg["sha256_modelo"]; estado = "SHA-256 correcto"
print(f"OK: 2 particiones, 11 experimentos y 70 fotos externas coherentes. Modelo: {estado}.")
