# %% [markdown]
# # Pipeline auditado v3 — uvas de mesa (visual y multimodal)
# Copie cada celda (separadas por `# %%`) en Jupyter dentro de WSL.
# Cada celda ejecuta UNA etapa y se detiene: revise sus evidencias antes de pasar a la siguiente.

# %% Celda 0 — importar el paquete y la configuración
import sys
from pathlib import Path
RAIZ_ML = Path("/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml")
sys.path.insert(0, str(RAIZ_ML))
from uvas_ml.config import Config
cfg = Config()                      # rutas por defecto; edite aquí si cambian
print(cfg.dataset_original, "->", cfg.salida)

# %% Celda 1 — auditoría de imágenes (solo lectura del dataset original)
from uvas_ml.auditoria import auditar_imagenes
inventario = auditar_imagenes(cfg)
# Revise: 01_auditoria/figuras/*.png, resumen_auditoria_imagenes.json,
# conflictos_etiqueta_para_revision.csv y PLANTILLA_anotacion_racimos_QC.csv

# %% Celda 2 — manifiesto multimodal (imagen + temperatura + humedad reales)
from uvas_ml.manifiesto import construir_manifiesto
manifiesto = construir_manifiesto(cfg)

# %% Celda 3 — auditoría ambiental y diagnóstico de atajos
from uvas_ml.auditoria import auditar_ambiente_y_atajos
resumen_ambiental = auditar_ambiente_y_atajos(cfg)
# Si 'solo_hora_de_captura' o 'color_global_sin_forma' separan las clases, NO hay
# partición válida para estimar generalización con estos datos.

# %% Celda 4a — partición por sesión (la única válida para la tesis)
from uvas_ml.particiones import crear_particion, ErrorConfusionSesion
cfg.modo_particion = "por_sesion"
try:
    crear_particion(cfg)
except ErrorConfusionSesion as e:
    print(e)     # con el dataset actual se detiene aquí, a propósito

# %% Celda 4b — SOLO para depurar el pipeline: partición intra-sesión (no generalizable)
cfg.modo_particion = "diagnostico_intra_sesion"
crear_particion(cfg)

# %% Celda 5 — prueba de humo (pocas fotos, 1+1 épocas, las 6 configuraciones)
from uvas_ml.entrenamiento import prueba_de_humo
prueba_de_humo(cfg)

# %% Celda 6 — entrenamiento completo (solo validación; el test NO se toca)
from uvas_ml.entrenamiento import ejecutar_matriz
cfg.semillas = (42, 7, 2026)        # repetición con varias semillas
comparacion = ejecutar_matriz(cfg, ["MobileNetV2", "EfficientNetB0", "ResNet50"], ["visual", "multimodal"])

# %% Celda 7 — comparación y selección con la regla fijada de antemano
from uvas_ml.evaluacion import comparar_ejecuciones, REGLA_SELECCION
print(REGLA_SELECCION)
comparar_ejecuciones(cfg)

# %% Celda 8 — (una sola vez) evaluación en test del modelo seleccionado
# Ejecutar solo cuando exista una partición 'por_sesion' y la selección esté congelada.
# from uvas_ml.entrenamiento import evaluar_seleccionado_en_test
# cfg.modo_particion = "por_sesion"
# resultado_test = evaluar_seleccionado_en_test(cfg)   # queda registrado en REGISTRO_ACCESOS_TEST.jsonl
