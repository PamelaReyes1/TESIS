"""Verificación del modelo final E3_P2: archivos, huella, recarga y reproducibilidad de predicciones.
Recarga el .keras desde disco y vuelve a predecir las 70 externas a partir de la caché; compara con
predicciones_externo.csv (generado en la única evaluación externa). No escribe en el registro de accesos:
no es una nueva evaluación, solo comprueba que el archivo reproduce las mismas salidas."""
import hashlib, json, os, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM  # noqa
F = W / "03_experimentos/final/FINAL_E3_P2"; E = W / "04_evaluacion/final/FINAL_E3_P2"
cfg = json.loads((F / "configuracion.json").read_text(encoding="utf-8"))
r = dict(archivos={})
necesarios = {"modelo": F / cfg["modelo"], "configuracion": F / "configuracion.json", "historial": F / "historial.json",
              "particion_P2_csv": W / "01_particiones/particion_cv4_luz.csv", "particion_P2_json": W / "01_particiones/particion_cv4_luz.json",
              "preregistro": W / "05_diagnostico/PREREGISTRO_P2.md", "oof_cv": W / "03_experimentos/cv/E3_P2/predicciones_fuera_de_pliegue.csv",
              "metricas_cv": W / "03_experimentos/cv/E3_P2/metricas.json", "metricas_externo": E / "metricas_final.json",
              "pred_externo": E / "predicciones_externo.csv", "codigo_preprocesado": W / "scripts/comun_nuevo.py",
              "codigo_prediccion": W / "scripts/predecir_nuevo.py", "codigo_entrenamiento": W / "scripts/entrenar_cv.py",
              "pesos_imagenet": Path.home() / ".keras/models/weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5"}
for k, p in necesarios.items():
    r["archivos"][k] = dict(ruta=str(p), existe=p.exists(), bytes=p.stat().st_size if p.exists() else None,
                            sha256=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() and p.suffix in (".keras", ".csv", ".h5", ".py") else None)
h = r["archivos"]["modelo"]["sha256"]; r["sha256_coincide_con_configuracion"] = h == cfg["sha256_modelo"]
pj = json.loads(necesarios["particion_P2_json"].read_text(encoding="utf-8"))
r["sha256_particion_coincide"] = pj["sha256_particion"] == cfg["sha256_particion"]
r["configuracion"] = {k: cfg[k] for k in ("args", "pesos_iniciales", "modelo_anterior_usado", "tf", "semilla", "fecha")}
import keras, tensorflow as tf
m = keras.models.load_model(necesarios["modelo"], compile=False)
r["modelo"] = dict(entrada=list(m.input_shape), salida=list(m.output_shape), parametros=int(m.count_params()),
                   capa_final=m.layers[-1].get_config()["activation"], keras=keras.__version__)
e = np.load(W / "03_experimentos/cache/externo.npz", allow_pickle=True)
P = m.predict(tf.image.resize(e["R_v1"].astype(np.float32), [TAM, TAM]), batch_size=32, verbose=0)
prev = pd.read_csv(E / "predicciones_externo.csv"); Pp = prev[[f"p_{c}" for c in CLASES]].values
r["recarga"] = dict(n=len(P), max_dif_probabilidad=float(np.abs(P - Pp).max()), misma_clase=int((P.argmax(1) == Pp.argmax(1)).sum()),
                    suma_softmax_ok=bool(np.allclose(P.sum(1), 1, atol=1e-4)))
r["todo_correcto"] = all(a["existe"] for a in r["archivos"].values()) and r["sha256_coincide_con_configuracion"] and \
    r["sha256_particion_coincide"] and r["recarga"]["misma_clase"] == len(P) and r["recarga"]["max_dif_probabilidad"] < 1e-3
(W / "06_tesis/verificacion_modelo_final.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in r.items() if k != "archivos"}, indent=1, ensure_ascii=False))
print("faltan:", [k for k, a in r["archivos"].items() if not a["existe"]])
