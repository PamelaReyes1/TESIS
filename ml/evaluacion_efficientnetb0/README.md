# Evaluaciones del EfficientNetB0 (modelo anterior, en producción)

Evidencia experimental del 10/12/2026 que motivó el entrenamiento de un modelo nuevo (`../modelo_e3_p2/`).

| Carpeta | Pregunta | Resultado principal |
|---|---|---|
| `grabcut_vs_sin_grabcut/` | ¿Conviene quitar GrabCut? | No: exactitud 0,892 con GrabCut y 0,367 sin él (398 fotos reservadas, con TTA) |
| `alternativa_b/` | ¿Basta con corregir la segmentación? | No: ninguna variante mejora de forma demostrada; al cambiar solo la semilla de GrabCut cambia de clase el 5,5 % de las fotos |
| `fase1_fondo/` | ¿Depende del fondo? | Ver `INFORME_FASE1.md` |

Los scripts necesitan `UVAS_FASTAPI_DIR` (copia de `servicio-ia-uvas`), `UVAS_AUDITORIA_DIR` (particiones de ese modelo) y
`UVAS_DATOS_DIR` (datos privados). Los paneles con fotografías no se publican.
