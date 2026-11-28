"""CLI: ejecuta UNA etapa por invocación (no hay encadenamiento automático).

Ejemplos (WSL):
  python ejecutar_etapa.py auditoria
  python ejecutar_etapa.py manifiesto
  python ejecutar_etapa.py ambiente
  python ejecutar_etapa.py particiones --modo por_sesion
  python ejecutar_etapa.py particiones --modo diagnostico_intra_sesion
  python ejecutar_etapa.py humo            # prueba corta de todo el pipeline
  python ejecutar_etapa.py entrenar --arquitecturas EfficientNetB0 --modalidades visual multimodal
  python ejecutar_etapa.py comparar
  python ejecutar_etapa.py test-final --modo por_sesion   # una sola vez, tras fijar la selección
  python ejecutar_etapa.py entrenar --serie <carpeta existente>   # reanudar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from uvas_ml.config import ARQUITECTURAS, MODALIDADES, Config  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["auditoria", "manifiesto", "ambiente", "particiones",
                                     "humo", "entrenar", "comparar", "test-final"])
    p.add_argument("--salida", type=Path)
    p.add_argument("--modo", choices=["por_sesion", "diagnostico_intra_sesion"])
    p.add_argument("--segmentacion", choices=["ninguna", "grabcut"])
    p.add_argument("--arquitecturas", nargs="+", default=list(ARQUITECTURAS), choices=ARQUITECTURAS)
    p.add_argument("--modalidades", nargs="+", default=list(MODALIDADES), choices=MODALIDADES)
    p.add_argument("--semillas", nargs="+", type=int)
    p.add_argument("--serie", help="Nombre de una serie existente para REANUDAR (carpeta en 04_ejecuciones)")
    a = p.parse_args(argv)
    cfg = Config()
    if a.salida:
        cfg.salida = a.salida
    if a.modo:
        cfg.modo_particion = a.modo
    if a.segmentacion:
        cfg.segmentacion = a.segmentacion
    if a.semillas:
        cfg.semillas = tuple(a.semillas)

    if a.etapa == "auditoria":
        from uvas_ml.auditoria import auditar_imagenes
        auditar_imagenes(cfg)
    elif a.etapa == "manifiesto":
        from uvas_ml.manifiesto import construir_manifiesto
        construir_manifiesto(cfg)
    elif a.etapa == "ambiente":
        from uvas_ml.auditoria import auditar_ambiente_y_atajos
        auditar_ambiente_y_atajos(cfg)
    elif a.etapa == "particiones":
        from uvas_ml.particiones import crear_particion
        crear_particion(cfg)
    elif a.etapa == "humo":
        from uvas_ml.entrenamiento import prueba_de_humo
        prueba_de_humo(cfg)
    elif a.etapa == "entrenar":
        from uvas_ml.entrenamiento import ejecutar_matriz
        ejecutar_matriz(cfg, a.arquitecturas, a.modalidades, serie=a.serie)
    elif a.etapa == "comparar":
        from uvas_ml.evaluacion import comparar_ejecuciones
        comparar_ejecuciones(cfg)
    elif a.etapa == "test-final":
        from uvas_ml.entrenamiento import evaluar_seleccionado_en_test
        evaluar_seleccionado_en_test(cfg)


if __name__ == "__main__":
    main()
