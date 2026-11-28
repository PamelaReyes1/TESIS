"""Prueba de reanudación a mitad de fase (requiere una carpeta de prueba de humo existente).

Simula una interrupción tras la época 1 del ajuste fino y comprueba que la
ejecución continúa desde la época 2 sin tocar el checkpoint de la fase inicial.
"""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uvas_ml.config import Config  # noqa: E402
from uvas_ml.entrenamiento import Datos, entrenar_configuracion  # noqa: E402

cfg = dataclasses.replace(Config(), modo_particion="diagnostico_intra_sesion", lote=8, bootstrap_iter=50)
serie = sorted(p.name for p in cfg.dir_ejecuciones.glob("PRUEBA_DE_HUMO_*"))[-1]
carpeta = cfg.dir_ejecuciones / serie / "MobileNetV2_visual_s42"
h1 = hashlib.sha256((carpeta / "mejor_cabeza.keras").read_bytes()).hexdigest()
for f in ("resultado.json", "modelo_final.keras"):
    (carpeta / f).unlink(missing_ok=True)
est = json.loads((carpeta / "estado_fina.json").read_text())
est["completada"] = False
(carpeta / "estado_fina.json").write_text(json.dumps(est))
datos = Datos(cfg, limite_por_clase=24)
entrenar_configuracion(cfg, datos, "MobileNetV2", "visual", 42, serie, epocas=(1, 2))
est = json.loads((carpeta / "estado_fina.json").read_text())
assert est["epoca_completada"] == 2, est
assert hashlib.sha256((carpeta / "mejor_cabeza.keras").read_bytes()).hexdigest() == h1, "fase 1 modificada"
assert (carpeta / "resultado.json").exists()
print("REANUDACIÓN OK: fina continuó de la época 1 a la 2; checkpoint de fase 1 intacto.")
