# Modelo E3_P2: clasificación visual del racimo de uva

MobileNetV3Large entrenado desde pesos de ImageNet, sin usar el modelo anterior (EfficientNetB0). Clasifica una fotografía en
**Pudrición alta**, **Pudrición leve** o **Sano**. La temperatura y la humedad no intervienen en la clase.

> **Uso experimental.** Funciona bien con fotos parecidas a las del dataset (racimo sobre la misma mesa), pero con fotos de otras
> escenas acertó menos de la mitad. Una confianza alta no demuestra que la predicción sea correcta.

## Resultados

| Evaluación | Fotos | Exactitud | F1 macro |
|---|---|---|---|
| Validación cruzada interna (partición P2, por tomas) | 1217 | 0,910 | 0,909 |
| Externa exploratoria, con etiquetas provisionales | 70 | 0,486 | 0,400 |
| EfficientNetB0 anterior, en las mismas 70 | 70 | 0,314 | 0,319 |

Limitaciones principales:
- Cada clase se fotografió en una sola sesión, siempre sobre la misma mesa, y no hay identificadores de racimo.
- La prueba con fondos de otra clase dio 0,103, por encima del límite previo de 0,10 (desviación declarada en `05_diagnostico/PREREGISTRO_P2.md`).
- En las fotos externas reconoció 1 de 6 casos de pudrición leve y acertó 8 de 16 fotos de la ESP32-CAM.

## El modelo

| Dato | Valor |
|---|---|
| Archivo | `modelo_nuevo_mobilenetv3large_R_fondo_20261211.keras` (32 475 858 bytes) |
| SHA-256 | `0306a7e1681d97f9ec7a3e14871ee57575ea1084a0e94108dd7db5d70a47fdfe` |
| Dónde está | Repositorio **privado** `servicio-ia-uvas`, carpeta `models/`. Aquí no se duplica |
| Entrada | Recorte del racimo con su entorno real, 224 × 224, RGB de 0 a 255 |
| Salida | Probabilidades en este orden: Pudricion Alta, Pudricion leve, Sano |

Para usarlo aquí, copie el `.keras` en `03_experimentos/final/FINAL_E3_P2/`.

## Uso

```bash
pip install -r requirements.txt
python3 scripts/predecir_nuevo.py 03_experimentos/final/FINAL_E3_P2/modelo_nuevo_mobilenetv3large_R_fondo_20261211.keras foto.jpg
python3 scripts/herramienta_prueba.py --guardar resultados_locales     # http://127.0.0.1:8765
python3 tests/prueba_resultados_publicados.py                          # huellas y métricas, sin fotos ni modelo
```

## Contenido

| Carpeta | Contenido |
|---|---|
| `scripts/` | Auditoría, máscaras, particiones, entrenamiento, evaluación, Grad-CAM y herramientas |
| `00_auditoria/`, `01_particiones/` | Resumen del dataset (1218 fotos, 1217 usadas) y particiones P1 y P2 |
| `03_experimentos/` | Configuración, métricas y predicciones de los 11 experimentos, y configuración del modelo final |
| `04_evaluacion/`, `05_diagnostico/` | Tabla comparativa, evaluación externa, diagnóstico y preregistro |
| `06_tesis/` | **Capítulo experimental definitivo**, con tablas y figuras |
| `07_demostracion/` | Guía de demostración y registro de pruebas |
| `historico/` | Informes de la fase anterior (partición P1, modelo E3). No describen el modelo final |

## Reproducibilidad

- **Con lo publicado** se pueden recalcular las métricas, comprobar las particiones y, con el `.keras`, clasificar fotos nuevas.
- **El entrenamiento completo no es reproducible solo con este repositorio:** faltan el dataset privado, las máscaras, la caché y una GPU.
- Los CSV de partición están reducidos a las columnas necesarias. `sha256_particion` se calcula con `archivo, pliegue, excluida`, no con el archivo completo.
- `UVAS_E3P2_DIR` indica la carpeta de trabajo con los datos intermedios y `UVAS_DATOS_DIR` la que contiene `dataset/`.

No se publican fotografías, máscaras, caché ni modelos intermedios.
