"""Comprueba que el preprocesamiento de entrenamiento es idéntico al del microservicio FastAPI.

Uso: python tests/prueba_equivalencia_fastapi.py [ruta servicio-ia-uvas]
Compara píxel a píxel (letterbox y GrabCut) sobre 9 fotos del dataset, a partir
de los BYTES del archivo, tal como los recibe FastAPI.
"""
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uvas_ml import preprocesamiento as pre  # noqa: E402
from uvas_ml.config import CLASES, Config  # noqa: E402

srv = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/mnt/c/Users/ASUS/Desktop/Pamela Tesis/tesisPamela-main/servicio-ia-uvas/app/preprocessing.py")
spec = importlib.util.spec_from_file_location("fastapi_pre", srv)
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)

cfg = Config()
# GrabCut tarda 3-7 s por foto en CPU; 3 fotos por clase bastan para comparar píxel a píxel.
rutas = [p for c in CLASES for p in sorted((cfg.dataset_original / c).glob("*.jpg"))[::150][:3]]
dif = {"ninguna": 0, "grabcut": 0}
for r in rutas:
    rgb_srv = fp.rgb_from_bytes(r.read_bytes())
    assert np.array_equal(rgb_srv, pre.cargar_rgb(r)), f"decodificación distinta: {r.name}"
    a, _ = pre.procesar_imagen(pre.cargar_rgb(r), 224, "ninguna")
    dif["ninguna"] += int(not np.array_equal(a, fp.encuadrar(rgb_srv, 224)))
    b, _ = pre.procesar_imagen(pre.cargar_rgb(r), 224, "grabcut")
    b2, _ = pre.procesar_imagen(pre.cargar_rgb(r), 224, "grabcut")
    assert np.array_equal(b, b2), "GrabCut del pipeline no es determinista"
    # FastAPI actual NO fija la semilla; se fija aquí para emular el parche recomendado
    # (cv2.setRNGSeed(12345) antes de cv2.grabCut en app/preprocessing.py).
    cv2.setRNGSeed(pre.SEMILLA_GRABCUT)
    c, _, _ = fp.procesar_imagen(rgb_srv, 224, "grabcut")
    dif["grabcut"] += int(not np.array_equal(b, c))
print(f"{len(rutas)} imágenes. Diferencias -> letterbox: {dif['ninguna']}, grabcut (con parche): {dif['grabcut']}")
assert dif == {"ninguna": 0, "grabcut": 0}
print("EQUIVALENCIA OK: el tensor de entrenamiento coincide exactamente con el de FastAPI.")
