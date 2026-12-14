# Modelo nuevo: resultados del entrenamiento y la evaluación

- **Fecha:** 10/12/2026.
- **Complementa** `INFORME_AUDITORIA_Y_PLAN.md`; el plan, las particiones y los criterios se fijaron antes de entrenar.
- **Pesos de partida:** solo ImageNet de Keras, descargados con autorización:
  - MobileNetV3Large: `weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5`, 12,7 MB;
  - EfficientNetV2B0: `efficientnetv2-b0_notop.h5`, 24,3 MB.
- **Qué no se tocó:** `modelo_ganador.keras`, Render, FastAPI y MariaDB.

## 1. Resumen

1. **Ninguna configuración cumple a la vez los criterios C1–C7.**
2. **En los 8 experimentos, las 79 fotos de "Pudrición leve" tomadas a oscuras se clasifican como "Sano"** (prueba de luz equiparada, C2 ≈ 0,50 = azar).
   - **Normalizar la luz no lo corrige** (E7, E7b).
   - Con estas fotos **no hay evidencia de que un modelo distinga "leve" de "Sano" por la uva**: la diferencia que aprende es la de la sesión.
3. **"Pudrición alta" sí se reconoce de forma consistente dentro del dataset** (recall 0,95 fuera de pliegue). En el conjunto externo baja a 0,74.
4. **Candidato elegido: E3, MobileNetV3Large con recorte del racimo y sustitución de fondo.**
   - **Dentro del dataset:** F1 macro 0,87 fuera de pliegue (IC 95 %: 0,77–0,93).
   - **En el conjunto externo:** F1 0,42 (IC 95 %: 0,32–0,51) y exactitud 0,50 (IC 95 %: 0,39–0,61).
5. **Frente al modelo anterior** (mediciones de la Fase 1, conjuntos no idénticos):
   - el nuevo **depende mucho menos del fondo**: sigue al fondo donante en el 10 % de los casos, frente al 63–67 % del anterior;
   - **en fotos externas acierta más**: 0,50 en 70 fotos, frente a 0,34 en 65.
   - Aun así, **ninguno de los dos está validado** para uso real.

## 2. Validación cruzada agrupada por tomas (4 pliegues, fotos que el modelo no vio)

| Exp. | Arquitectura | Entrada | Fondo | Luz | F1 macro (IC 95 %) | Recall A / L / S | ECE | C2 luz equip. | C3 estable / donante | C4 re-ilum. | C5 Grad-CAM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | MobileNetV3L | completa | – | – | **0,93** (0,85–0,98) | 1,00 / 0,79 / 1,00 | 0,06 | 0,50 | 0,02 / **0,68** | 1,00 | 0,21 |
| E2 | MobileNetV3L | recorte | – | – | 0,90 (0,81–0,95) | 0,99 / 0,74 / 0,99 | 0,09 | 0,49 | 0,10 / 0,52 | 0,87 | 0,23 |
| **E3** | **MobileNetV3L** | **recorte** | **0,5** | – | **0,87** (0,77–0,93) | 0,95 / 0,80 / 0,87 | 0,12 | 0,49 | **0,60 / 0,10** | 0,84 | 0,44 |
| E4 | MobileNetV3L | fondo neutro | 0,5 | – | 0,77 (0,62–0,85) | 0,79 / 0,70 / 0,82 | 0,09 | 0,50 | 0,50 / 0,01 | 0,97 | 0,69 |
| E5 | EfficientNetV2B0 | recorte | 0,5 | – | 0,75 (0,53–0,88) | 0,64 / 0,75 / 0,85 | 0,12 | 0,49 | 0,62 / 0,08 | 0,91 | 0,54 |
| E6 | MobileNetV2 | recorte | 0,5 | – | 0,74 (0,54–0,88) | 0,64 / 0,76 / 0,83 | 0,11 | 0,45 | 0,58 / 0,06 | 0,86 | 0,62 |
| E7 | MobileNetV3L | recorte | 0,5 | normalizada | 0,80 (0,65–0,91) | 0,74 / 0,76 / 0,90 | 0,06 | 0,49 | 0,49 / 0,15 | 1,00 | 0,43 |
| E7b* | MobileNetV3L | fondo neutro | 0,5 | normalizada | 0,71 (0,47–0,86) | 0,51 / 0,72 / 0,91 | 0,12 | 0,50 | 0,47 / 0,03 | 1,00 | 0,69 |

\* E7b no estaba pre-registrado; lo añadí después de ver E1–E4.

**Umbrales** (C1–C5: definidos antes de entrenar):
- C1: F1 ≥ 0,80.
- C2: ≥ 0,70.
- C3: estable ≥ 0,90 y donante ≤ 0,05.
- C4: ≥ 0,85.
- C5: ≥ 0,70.

**Datos completos:** `03_experimentos/cv/<exp>/metricas.json` (matrices de confusión, F1 por pliegue, calibración, prueba con solo el fondo) y `04_evaluacion/tabla_comparacion_cv.csv`.

**Lectura:**
- **E1 (foto completa) tiene el mejor F1, pero porque usa la escena:**
  - con solo cambiar el fondo, el 98 % de sus predicciones cambia;
  - el 68 % de las veces predice la clase de la mesa pegada;
  - solo el 21 % de su atribución cae dentro del racimo.
  - Es exactamente el atajo del modelo anterior.
- **Aislar el racimo y sustituir el fondo (E3, E4)** reduce mucho la dependencia del fondo, a costa de F1.
- **E4** es el más "honesto" con el fondo (donante 1 %, atribución 69 % dentro del racimo), pero no llega a C1.
- **EfficientNetV2B0 y MobileNetV2 (E5, E6)** quedaron por debajo de MobileNetV3Large con la misma entrada, sobre todo en "alta".
- **Sin fondo, el modelo sigue opinando con seguridad:** con el racimo borrado, E1–E3 y E5–E7 responden con confianza media de 0,78–0,83 (en E4 y E7b, con fondo neutro, la prueba no aplica). Esto confirma que la escena sigue aportando información.

## 3. Selección

- **Regla pre-registrada:** el mayor F1 entre los candidatos que cumplen C2. **Ninguno lo cumple.**
- **Regla de respaldo** (la decidí al ver los resultados y así se declara): el mayor F1 entre los candidatos que **no** siguen al fondo (donante ≤ 0,10) y superan C1. **Resultado: E3.**
- **Modelo final:** MobileNetV3Large con recorte del racimo y sustitución de fondo, reentrenado con las 1217 fotos durante 12 + 7 épocas (la mediana de la validación cruzada).
  - Archivo: `03_experimentos/final/FINAL_E3_mnv3_R_fondo/modelo_nuevo_mobilenetv3large_R_fondo_20261210.keras`.
  - SHA-256: `b2c7d27b3e66a08de6a56f834bc8088815cca8bf724a2457dfe27e251c6f6eac`.
  - Tamaño: 31 MB.
  - Su `configuracion.json` registra la semilla 2026, los argumentos, el SHA-256 de la partición `626d32a2…`, los pesos iniciales ImageNet y `modelo_anterior_usado = false`.

**Métricas por clase de E3 (fuera de pliegue):**

| | Precision | Recall | F1 |
|---|---|---|---|
| Pudrición alta | 0,99 | 0,95 | 0,97 |
| Pudrición leve | 0,83 | 0,80 | 0,81 |
| Sano | 0,80 | 0,87 | 0,83 |

- **Global:** exactitud 0,87 (IC 95 %: 0,78–0,94), Brier 0,24.
- **Calibración:** confianza media en los errores de 0,74, así que el modelo se equivoca con bastante seguridad.

## 4. Conjunto externo (una sola evaluación, registrada en `01_particiones/REGISTRO_ACCESOS_EXTERNO.jsonl`)

70 fotos: Alta 23, leve 6, Sano 41. Las etiquetas son **provisionales** y estas fotos ya se habían inspeccionado con el modelo anterior.

| | Precision | Recall |
|---|---|---|
| Pudrición alta | 0,49 | 0,74 |
| Pudrición leve | 0,06 | 0,17 (n = 6) |
| Sano | 0,90 | **0,41** |

- **Global:** exactitud 0,50 (IC 95 %: 0,39–0,61), F1 macro 0,42 (IC 95 %: 0,32–0,51).
- **Calibración:** ECE 0,31. La confianza media en los errores es 0,76, casi igual a la de los aciertos.
- **Matriz de confusión** (filas = clase real; columnas = A / L / S predichas):
  - Alta: 17 / 5 / 1;
  - leve: 4 / 1 / 1;
  - Sano: 14 / 10 / 17.
- **Criterio C6 (Recall de Sano y Alta ≥ 0,70): no se cumple** por Sano.
- **Por qué falla en "Sano"** (paneles en `04_evaluacion/final/FINAL_E3_mnv3_R_fondo/paneles_externo/`):
  - la mayoría de las fotos de "Sano" son **de viñedo**: muchos racimos en la planta, a plena luz;
  - la máscara no aísla ningún racimo, y el modelo, que solo vio racimos sueltos sobre una mesa, las asigna a "alta", la clase más iluminada.
  - **Es un problema de dominio**, no de umbral.
- **Desglose por origen** (descriptivo, no pre-registrado):

| Origen | Aciertos |
|---|---|
| Fotos de la ESP32 (320×240) | 8/16 (Alta 2/4, leve 1/1, Sano 5/11) |
| Fotos de móvil o internet | 27/54 |

  Ni siquiera en las fotos de la propia cámara el resultado es bueno.

## 5. Tiempo por imagen (20 fotos, mediana)

| | Máscara (GrabCut 320 + color, CPU) | Modelo | Total |
|---|---|---|---|
| CPU | 537 ms | 89 ms (p90: 105) | ≈ 0,63 s |
| GPU (RTX 3050) | 579 ms | 67 ms | ≈ 0,65 s |

- **C7 (modelo ≤ 1 s en CPU) se cumple.**
- **Frente al flujo actual:** el GrabCut de producción tarda unos 10 s en este PC.

## 6. Conclusión y recomendación

1. **Para la tesis, el resultado defendible es metodológico.** Una partición aleatoria del dataset (como la usada antes) da exactitudes cercanas al 100 %, pero **las pruebas controladas demuestran que buena parte de ese acierto viene de la sesión** (luz y escena), no de la pudrición:
   - luz equiparada;
   - sustitución de fondo;
   - foto con solo el fondo;
   - conjunto externo.

   Es un hallazgo válido y reproducible; los scripts y los registros están en esta carpeta.
2. **Qué sí se puede afirmar:**
   - un MobileNetV3Large entrenado con el racimo aislado y fondos variados **reconoce los signos de "pudrición alta"** de estas sesiones (recall 0,95 en tomas no vistas);
   - depende mucho menos del fondo que el modelo anterior.
3. **Qué no se puede afirmar:**
   - que distinga "pudrición leve" de "sano" por la uva;
   - que funcione en otras condiciones (externo: 0,50).
4. **Implementación:**
   - **No recomiendo sustituir todavía el modelo de Render.** Si se quiere sustituir, entre los dos el nuevo (E3) es preferible por la evidencia de robustez y por el conjunto externo, pero **manteniendo los criterios de incertidumbre** del servicio y declarando las limitaciones anteriores.
   - Esa decisión y el despliegue son tuyos; **no he cambiado nada en producción**.
5. **Lo único que cambiaría la conclusión sobre "leve"** (sin tomar fotos nuevas no hay forma de comprobarlo):
   - que QC confirme que los racimos de leve, sobre todo los de 19:05–19:44, tienen signos visibles;
   - o al menos una sesión en la que haya racimos sanos y con pudrición leve **bajo la misma luz**. El protocolo v4 ya está preparado para eso.

## 7. Archivos nuevos

| Ruta | Contenido |
|---|---|
| `03_experimentos/cv/E1…E7b/` | Configuración, historial, modelos por pliegue, predicciones fuera de pliegue (clase y 3 probabilidades), `metricas.json` |
| `03_experimentos/final/FINAL_E3_mnv3_R_fondo/` | Modelo final y su configuración |
| `04_evaluacion/tabla_comparacion_cv.csv` | Tabla del apartado 2 |
| `04_evaluacion/final/FINAL_E3_mnv3_R_fondo/` | `metricas_final.json`, `predicciones_externo.csv`, 70 paneles (original, entrada, Grad-CAM, clase y 3 probabilidades) |
| `scripts/evaluar_cv.py`, `evaluar_final.py`, `predecir_nuevo.py`, `lanzar.sh` | Evaluación y predicción local; la predicción siempre muestra la clase y sus 3 probabilidades |

**Probar fotos sueltas** (WSL):

```
python3 scripts/predecir_nuevo.py 03_experimentos/final/FINAL_E3_mnv3_R_fondo/modelo_nuevo_mobilenetv3large_R_fondo_20261210.keras <foto o carpeta>
```
