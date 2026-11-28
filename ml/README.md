# `ml/` — Pipeline auditado v3 (visual y multimodal)

Este pipeline sustituye al script de `~/Untitled7.ipynb`. **No modifica** el dataset
original ni los experimentos anteriores. Todo se escribe en
`Pamela Tesis/experimentos_v3/`.

**Antes de usarlo, lea `docs/DIAGNOSTICO_TECNICO.md`.** Con el dataset actual, cada
clase es una sola sesión continua, de modo que ninguna métrica puede estimar la
generalización. El pipeline lo detecta y bloquea la partición válida.

## Etapas (una por ejecución)

| Etapa | CLI (WSL) | Salida |
|---|---|---|
| 1. Auditoría de imágenes | `python ejecutar_etapa.py auditoria` | `01_auditoria/` (inventario, SHA-256, pHash/dHash, calidad, sesiones, escenas, mosaicos, plantilla de QC) |
| 2. Manifiesto multimodal | `python ejecutar_etapa.py manifiesto` | `02_manifiesto/manifiesto_multimodal.csv` + huella SHA-256 |
| 3. Ambiente y atajos | `python ejecutar_etapa.py ambiente` | Boxplots, dispersión, series, correlación, `diagnostico_atajos.csv` |
| 4. Partición congelada | `python ejecutar_etapa.py particiones --modo por_sesion` | `03_particiones/` (se bloquea si hay confusión) |
| 4b. Solo depuración | `python ejecutar_etapa.py particiones --modo diagnostico_intra_sesion` | Partición marcada como «no generalizable» |
| 5. Prueba de humo | `python ejecutar_etapa.py humo --modo diagnostico_intra_sesion` | 6 configuraciones × (1+1) épocas con 24 fotos por clase |
| 6. Entrenamiento | `python ejecutar_etapa.py entrenar --modo <modo> --semillas 42 7 2026` | `04_ejecuciones/<serie>/<arq>_<modalidad>_s<seed>/` |
| 6b. Reanudar | `python ejecutar_etapa.py entrenar --modo <modo> --serie <carpeta>` | Continúa desde el último checkpoint |
| 7. Comparación | `python ejecutar_etapa.py comparar` | `05_comparacion/` (regla de selección fijada de antemano) |
| 8. Test final (una vez) | `python ejecutar_etapa.py test-final --modo por_sesion` | Registro en `REGISTRO_ACCESOS_TEST.jsonl` |

Para Jupyter, copie las celdas de `cuaderno_jupyter.py` (código Python, sin comandos de shell).

## Contenido de cada ejecución

`mejor_cabeza.keras`, `mejor_fina.keras`, `ultimo_*.keras`, `estado_*.json`,
`modelo_final.keras` (recargado y verificado), `historial_ambas_fases.csv`,
`curvas_entrenamiento.png`, `figuras_validacion/` (matrices, ROC/PR, calibración,
cobertura), `gradcam_validacion.png`, `sensibilidad_brillo.csv`,
`sensibilidad_humedad.csv` (multimodal), `predicciones_validacion.csv` y
`resultado.json` (métricas, IC95 % por grupos, ablaciones, latencia, tamaño, parámetros).

## Pruebas

```bash
python tests/prueba_equivalencia_fastapi.py   # preprocesamiento idéntico a FastAPI (con parche de GrabCut)
python tests/prueba_reanudacion.py            # reanudación a mitad de fase (requiere prueba de humo)
```

## Entorno verificado (28/11/2026)

WSL2 Ubuntu, Python 3.12.3, TensorFlow 2.21.0, scikit-learn 1.8.0, OpenCV 5.0.0,
scikit-image 0.26.0, NVIDIA RTX 3050 Laptop (4 GB), `mixed_float16`.
Intérprete: `/home/daniel/danielt/bin/python3`. No se instalaron dependencias nuevas.
