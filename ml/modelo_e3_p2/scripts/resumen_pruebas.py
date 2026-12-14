"""Resume 07_demostracion/registro_pruebas.csv: matriz de confusión y aciertos SOLO de las filas con etiqueta_real_qc.
No filtra ni descarta filas: todas las pruebas registradas cuentan. Uso: python3 scripts/resumen_pruebas.py [--solo-camara]"""
import sys
from pathlib import Path
import pandas as pd
from comun_nuevo import W  # noqa: E402
CL = ["Pudricion Alta", "Pudricion leve", "Sano"]
r = pd.read_csv(W / "07_demostracion/registro_pruebas.csv")
if "--solo-camara" in sys.argv: r = r[r.fuente.str.startswith("esp32cam")]
print(f"Pruebas registradas: {len(r)} | de la cámara en vivo: {int(r.fuente.str.startswith('esp32cam').sum())}")
e = r[r.etiqueta_real_qc.notna() & (r.etiqueta_real_qc.astype(str).str.strip() != "")]
print(f"Con etiqueta real: {len(e)}")
if len(e):
    print(pd.crosstab(pd.Categorical(e.etiqueta_real_qc, CL), pd.Categorical(e.clase_predicha, CL), dropna=False,
                      rownames=["real"], colnames=["predicha"]))
    ok = e.etiqueta_real_qc == e.clase_predicha
    print(f"Aciertos: {int(ok.sum())}/{len(e)}" + ("  (muestra pequeña: solo descriptivo)" if len(e) < 30 else ""))
    print("Confianza media en aciertos / errores:", round(e[ok].confianza.mean(), 3) if ok.any() else "-", "/", round(e[~ok].confianza.mean(), 3) if (~ok).any() else "-")
print("Estados del contexto ambiental:"); print(r.estado_ambiente.str.split(":").str[0].value_counts().to_string())
