# `ml/validacion/` — Validación de MobileNetV2 v3 (sin reentrenar)

Este paquete evalúa los dos modelos de la serie
`20261128_diagnostico_intra_sesion_letterbox_v1_224_v3.0.0`:

* `MobileNetV2_visual_s42/modelo_final.keras`
* `MobileNetV2_multimodal_s42/modelo_final.keras`

Lo que hace y lo que no:

* **No modifica** pesos, checkpoints, particiones, el dataset original ni el modelo desplegado en FastAPI.
* Comprueba el SHA-256 de cada `.keras` antes y después de cada carga.
* Escribe todo en `Pamela Tesis/validacion_mobilenetv2_v3/` (carpetas `00` a `14`).

## Uso (WSL)

```bash
cd /mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml
python validar_mobilenetv2.py todo            # todas las etapas, cada una en su propio proceso
python validar_mobilenetv2.py robustez --modelo visual
python validar_mobilenetv2.py analizar        # solo recalcula tablas y figuras (sin TensorFlow)
```

Para Jupyter, use las celdas de `../cuaderno_validacion_mobilenetv2.py`. La herramienta manual
está en `herramienta_manual.Probador`.

## Etapas

| Etapa | Qué produce |
|---|---|
| `configuracion` | Hashes de los modelos, la partición y el manifiesto; conteos y grupos de test (`00_configuracion`) |
| `criterio` | `criterio_congelado.json`, escrito **antes** del test; no se sobrescribe |
| `auditoria` | Entradas y salidas, preprocesamiento interno, normalización ambiental, reproducibilidad, recarga de una copia temporal |
| `test` | Predicciones de validación y test; cada acceso queda en `REGISTRO_ACCESOS_TEST.jsonl` |
| `inventario_externo` | Manifiesto de fotos externas (grupos A/B/C/D), plantilla y catálogo ciegos |
| `protocolo_piloto` | Carpetas y registro para capturas nuevas con la clase anotada antes de inferir |
| `mascaras` | GrabCut determinista sobre los originales de test y control visual de las máscaras |
| `robustez` | 14 transformaciones × 4–6 intensidades |
| `fondo` | Fondo neutro, fondo e iluminación de otra clase, fondo solo, racimo ocultado a medias |
| `gradcam` | Grad-CAM y oclusión (cuantitativo sobre 144 fotos y casos seleccionados) |
| `ambiente` | Ablaciones A–I sobre el multimodal congelado; barridos dentro y fuera del rango de entrenamiento |
| `ood` | Entradas sin racimo: confianza, entropía y propuesta de rechazo derivada de validación |
| `externas` | Inferencia sobre fotos externas; en el multimodal, T/H imputadas e **identificadas como tales** |
| `rendimiento` / `rendimiento_cpu` | Carga, latencias, RAM y VRAM durante 200 inferencias |
| `fastapi` | Compatibilidad con `InferenceEngine` v1 sin tocar su modelo; desajuste GrabCut frente a letterbox |
| `analizar` | Métricas, IC por grupos, calibración, McNemar, bootstrap emparejado y figuras a 300 DPI |
