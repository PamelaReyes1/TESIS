"""CLI de validación de MobileNetV2 v3. Una etapa (y un modelo) por proceso.

Ejemplos (WSL):
  python validar_mobilenetv2.py configuracion
  python validar_mobilenetv2.py criterio
  python validar_mobilenetv2.py auditoria --modelo visual
  python validar_mobilenetv2.py todo          # ejecuta todas las etapas en subprocesos
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SIN_TF = ["configuracion", "criterio", "inventario_externo", "protocolo_piloto", "mascaras", "analizar"]
POR_MODELO = ["auditoria", "test", "robustez", "fondo", "gradcam", "ood", "externas", "rendimiento", "fastapi"]
SOLO_MULTIMODAL = ["ambiente"]
ORDEN = (["configuracion", "criterio", "inventario_externo", "protocolo_piloto"]
         + [(e, m) for e in ["auditoria", "test"] for m in ("visual", "multimodal")]
         + ["mascaras"]
         + [(e, m) for e in ["robustez", "fondo", "gradcam", "ood", "externas"] for m in ("visual", "multimodal")]
         + [("ambiente", "multimodal")]
         + [("rendimiento", m) for m in ("visual", "multimodal")]
         + [("rendimiento_cpu", m) for m in ("visual", "multimodal")]
         + [("fastapi", "visual"), ("fastapi", "multimodal"), "analizar"])


def ejecutar(etapa, modelo=None):
    from validacion import analisis, etapas_modelo as em, preparacion as pr
    if etapa in ("configuracion", "criterio", "inventario_externo", "protocolo_piloto"):
        return getattr(pr, etapa)()
    if etapa == "mascaras":
        return em.mascaras()
    if etapa == "ambiente":
        return em.ambiente()
    if etapa == "rendimiento_cpu":
        return em.rendimiento(modelo, cpu=True)
    if etapa == "analizar":
        for f in (analisis.test_diagnostico, analisis.calibracion, analisis.comparacion_estadistica,
                  analisis.robustez, analisis.fondo, analisis.gradcam, analisis.ablacion, analisis.ood,
                  analisis.externas, analisis.rendimiento):
            try:
                f(); print(f"  ok {f.__name__}", flush=True)
            except FileNotFoundError as e:
                print(f"  PENDIENTE {f.__name__}: falta {e.filename}", flush=True)
        return
    return getattr(em, etapa)(modelo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa")
    ap.add_argument("--modelo", choices=["visual", "multimodal"])
    a = ap.parse_args()
    if a.etapa == "todo":
        fallos = []
        for paso in ORDEN:
            e, m = (paso, None) if isinstance(paso, str) else paso
            cmd = [sys.executable, __file__, e] + (["--modelo", m] if m else [])
            print(f"\n=== {e} {m or ''}", flush=True)
            if subprocess.call(cmd) != 0:
                fallos.append(f"{e} {m or ''}")
        print("\nFallos:", fallos or "ninguno")
        return
    ejecutar(a.etapa, a.modelo)


if __name__ == "__main__":
    main()
