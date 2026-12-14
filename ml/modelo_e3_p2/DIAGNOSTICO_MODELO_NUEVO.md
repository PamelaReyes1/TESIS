# Diagnóstico del dataset y del modelo nuevo E3

- **Fecha:** 11/12/2026.
- **Complementa** `RESULTADOS_MODELO_NUEVO.md`.
- **Qué se conserva:** todos los modelos y resultados anteriores (P1, E1–E7b, FINAL_E3). Antes de editar `entrenar_cv.py` y `evaluar_cv.py` hice copias `*.antes_P2.bak`; los cambios solo añaden opciones, y por defecto el comportamiento es el mismo.
- **Qué no se tocó:** FastAPI, Render, MariaDB y el sistema IoT.
- **Conjunto externo:** no se usó para entrenar ni para elegir nada.

## 0. Resumen

1. **Los 8 experimentos están bien evaluados, E5 incluido.**
2. **El fallo de las 79 fotos de "leve" oscura era sobre todo un error de diseño de mi partición (P1),** no una prueba de que sean inseparables. Las 79 fotos estaban todas en el pliegue 1, así que ningún modelo había visto "leve" oscura al evaluarla.
3. **Con la partición corregida (P2), E3 sube a F1 0,91,** pero:
   - con la misma luz solo reconoce el 44 % de la "leve" oscura;
   - ningún experimento cumple los tres criterios pre-registrados.
4. **Por esa regla no entrené un modelo final nuevo** ni volví a usar las fotos externas.
5. **Hallazgo nuevo:** con el fondo neutro (E8N_P2), "leve" y "Sano" se separan bien con la misma luz (0,92). En cambio, "alta" se confunde con "leve" (recall de "alta" 0,53). Una parte del acierto en "alta" de E3 procede de la escena (orientación de la cámara y mesa de esa sesión), no de la uva.

## 1. Verificación de los ocho experimentos

- **Mismas condiciones en E1–E7b:** cada uno tiene la misma partición (SHA-256 `626d32a2…`), la semilla 2026, 4 modelos de pliegue y 1217 predicciones fuera de pliegue, una por foto y sin repetir.
- **E5:** tiene `metricas.json` y está en `04_evaluacion/tabla_comparacion_cv.csv`. Al principio faltaba en la tabla porque su primera evaluación se cortó; la repetí.
- **Fila de prueba quitada de la tabla:** PRUEBA_DE_HUMO (y, a partir de ahora, PRUEBA_DE_HUMO_P2) no son experimentos; sus carpetas se conservan.

## 2. Las 79 fotos de "leve" oscura (L_T013–T017, 19:05–19:44)

- **Paneles** (en `05_diagnostico/paneles/`):

  | Archivo | Contenido |
  |---|---|
  | `leve_oscura_1..3.jpg` | Las 79 fotos, con el racimo a resolución completa y aclarado con CLAHE solo para verlo |
  | `comparacion_sano_oscura.jpg`, `comparacion_leve_iluminada.jpg`, `comparacion_alta.jpg` | Comparación con las otras clases y luces |
  | `entrada_exacta_E3_…jpg` | Lo que recibe el modelo, sin aclarar |

- **Tabla:** `05_diagnostico/leve_oscura_79.csv` (predicción y p(leve) de los 8 modelos).

| Hipótesis | Evidencia | Conclusión |
|---|---|---|
| **Partición** | En P1 las 5 tomas oscuras de "leve" estaban todas en el pliegue 1 y la "Sano" oscura en los pliegues 3–4. Al evaluarse, ningún modelo había visto "leve" oscura. Con P2 (repartidas), E3 pasa de 0/79 a 35/79 | **Causa principal. Error mío de diseño**, ya corregido en P2 |
| **Iluminación** | Mesa y racimo muy oscuros (brillo de la mesa ≤ 45), con un tono verde más apagado. Al entrenar con "leve" iluminada y "Sano", una sonda lineal acierta 0/79 en "leve" oscura | **Hay un cambio de dominio real por la luz.** Normalizar la luz no lo resuelve |
| **Lesiones visibles** | Incluso aclaradas, casi no se ven manchas: alguna mancha parda tenue en T013 y nada claro en T014–T017. En "leve" iluminada sí se ven puntos pardos en algunas bayas (T027, T032, T037). La fracción de píxeles pardos en la máscara no es mayor en "leve" que en "Sano" (0,25 % frente a 0,22 % con poca luz) | **Lesiones apenas visibles a esta resolución y con esta luz** |
| **Recorte** | La entrada exacta de E3 contiene el racimo entero con margen. La máscara no corta bayas | **El recorte no elimina información** |
| **Etiquetado** | No hay evidencia de un error. Pero los racimos oscuros de "leve" son más pequeños (10–15 bayas, frente a 20–30 en "Sano"), lo que puede ser una pista que no es la pudrición | **No he cambiado ninguna etiqueta.** Recomiendo que QC confirme con los racimos físicos o con fotos de mejor resolución |

**Prueba de separabilidad** (`scripts/separabilidad.py` y `05_diagnostico/separabilidad.json`):
- **Método:** sonda lineal sobre características ImageNet congeladas, validada dejando fuera una toma cada vez.
- **"Leve" oscura frente a "Sano" oscura** (16 tomas, 227 fotos): exactitud balanceada 0,90.
  - Por toma, acierta entre el 67 % y el 100 % de la "leve" oscura.
  - Hay algo visual que separa ambas clases con la misma luz.
  - **Pero son solo 5 tomas de "leve" oscura** (probablemente pocos racimos físicos), y pueden influir el tamaño del racimo o la hora.
- **Control "leve" iluminada frente a "alta":** 1,00.

## 3. Conjunto externo por origen (EXPLORATORIO)

- **Cómo lo clasifiqué:** a mano, según el aspecto (`paneles/externas_*.jpg`).
- **Archivos:** `05_diagnostico/externo_por_origen.csv` y `externo_metricas_por_origen.csv`.
- **Limitaciones:** las muestras son muy pequeñas, las etiquetas son provisionales y estas fotos ya se habían visto. **No permite conclusiones firmes.**

| Origen | n | Aciertos | Exactitud (IC 95 % Wilson) | Alta | leve | Sano |
|---|---|---|---|---|---|---|
| **ESP32-CAM 320×240** (caja de cartón, mano, poca luz) | 16 | 8 | 0,50 (0,28–0,72) | 2/4 | 1/1 | 5/11 |
| Viñedo (racimos en la planta) | 15 | 6 | 0,40 (0,20–0,64) | 5/5 | 0/1 | **1/9** |
| Móvil: caja o mano | 12 | 6 | 0,50 (0,25–0,75) | 2/4 | 0/1 | 4/7 |
| Primer plano | 12 | 7 | 0,58 (0,32–0,81) | 5/6 | 0/3 | 2/3 |
| Estudio o internet (fondo blanco) | 15 | 8 | 0,53 (0,30–0,75) | 3/4 | – | 5/11 |
| **Total** | 70 | 35 | 0,50 (0,39–0,61) | 17/23 | 1/6 | 17/41 |

**Fotos de la ESP32-CAM:**
- En 4 de las 16 apenas se ve la uva (2 muy oscuras y 2 en las que casi no aparece).
- Las 11 "Sano" se repartieron así: 5 como "Sano", 4 como "alta" y 2 como "leve".
- Son de otra escena (caja de cartón, mano) y no de la mesa del dataset.
- Con 16 fotos (4 de "alta" y 1 de "leve"), **no se puede estimar** el rendimiento por clase en este escenario.

## 4. Comparación con las mismas fotos y particiones

- **Partición P1:** E1–E7b, las mismas 1217 fotos (tabla en `RESULTADOS_MODELO_NUEVO.md`, §2).
  - Con la misma entrada (R + fondo), MobileNetV3Large (E3, F1 0,87) supera a EfficientNetV2B0 (E5, 0,75) y a MobileNetV2 (E6, 0,74).
- **Partición P2:** los experimentos de la tabla de abajo, con las mismas 1217 fotos.
- **No se mezclan** resultados de P1 con los de P2, ni conjuntos externos distintos. El 0,34 del modelo anterior se midió en otras 65 fotos externas y es solo una referencia.

## 5. Último experimento (pre-registrado en `05_diagnostico/PREREGISTRO_P2.md` antes de entrenar)

- **Partición P2:** `01_particiones/particion_cv4_luz.csv`, SHA-256 `3b2233b1…`.
  - Separa las tomas oscuras y las iluminadas de "leve" y "Sano" en bloques contiguos entre los 4 pliegues.
  - "Alta" no cambia.
  - Cada toma está en un único pliegue.
- **Configuración común:** MobileNetV3Large con pesos ImageNet, semilla 2026 e hiperparámetros de E3.
- **Aumentos nuevos** (`--aug_captura`, que imita a la ESP32):
  - oscurecimiento ×0,3–0,6;
  - baja resolución de 96–160 px y JPEG de calidad 25–70.
  - Son solo transformaciones geométricas y fotométricas y se aplican en línea durante el entrenamiento; no se generan copias.

| Exp. (P2) | Entrada | F1 (IC 95 %) | Recall A / L / S | C2 luz equiparada (recall leve oscura) | C3 donante | C4 | C5 | ECE |
|---|---|---|---|---|---|---|---|---|
| E3_P2 | recorte | **0,91** (0,80–0,96) | 0,94 / 0,84 / 0,95 | 0,71 (0,44) | 0,103 | 0,84 | 0,45 | 0,08 |
| E8_P2 | recorte + aug_captura | 0,90 (0,79–0,95) | 0,94 / 0,82 / 0,93 | 0,70 (0,46) | 0,122 | 0,94 | 0,42 | 0,06 |
| E8N_P2 | fondo neutro + aug_captura | 0,76 (0,55–0,91) | **0,53** / 0,82 / 0,94 | **0,92 (0,84)** | **0,009** | 0,99 | **0,71** | 0,11 |

**Criterios pre-registrados:**
- C1: F1 ≥ 0,80.
- C2: ≥ 0,70.
- C3: donante ≤ 0,10.

**Ninguno cumple los tres:**
- **E3_P2** falla C3 por muy poco (0,103). Además, su C2 de 0,71 se apoya en que acierta casi toda la "Sano" oscura; de la "leve" oscura solo reconoce el 44 %.
- **E8_P2** falla C3.
- **E8N_P2** falla C1 porque confunde 194 de 417 fotos de "alta" con "leve".

**Conclusión:** según la regla fijada, **no hay modelo final nuevo**. No relajé los umbrales después de ver los resultados. La decisión de aceptar E3_P2 con un donante de 0,103 es tuya, y si se acepta habría que declararla como desviación del pre-registro.

**Qué aportó cada cambio:**
- **Partición corregida (E3 → E3_P2):** + 0,04 de F1 y "leve" oscura de 0/79 a 35/79. Es el cambio más útil.
- **Aumentos tipo ESP32 (E8_P2):** casi no cambian el F1. Mejoran la estabilidad ante cambios de luz (C4 de 0,84 a 0,94) y la calibración, a costa de depender un poco más del fondo.
- **Corrección de luz** (E7 y E7b, en P1): no ayudó.
- **Equilibrio entre clases:** ya se aplicaba con pesos por clase, y el dataset está equilibrado (417 / 405 / 395).
- **Recorte:** ya conserva el racimo completo. El fondo neutro reduce al mínimo la dependencia de la escena (donante 1 %, Grad-CAM 71 % dentro del racimo), pero deja al descubierto que "alta" se separaba en parte gracias a la escena.

## 6. Diagnóstico separado

| Tipo | Problema | Gravedad |
|---|---|---|
| **Calidad del dataset** | Cada clase es una sola sesión con su propia luz (y "alta", además, con otra orientación de la cámara) | Alta: es la raíz de los atajos |
| | "Leve" oscura: lesiones apenas visibles y racimos más pequeños; pocos racimos físicos (5 tomas oscuras) | Alta para "leve" |
| | Sin identificador de racimo, la independencia entre pliegues es por disposición (toma), no por racimo físico | Media: las métricas internas pueden ser optimistas |
| **Preprocesamiento y diseño** | Partición P1 que concentraba la "leve" oscura en un pliegue (corregido en P2) | Alta, resuelto |
| | Con el recorte, el modelo todavía usa la mesa del borde (sigue al donante el 10 % de las veces; con solo el fondo responde con una confianza de 0,80) | Media |
| | La máscara falla en escenas con muchos racimos (viñedo) | Alta fuera del dominio |
| **Generalización** | Externo: 0,50 en conjunto y 0,40 en viñedo; ESP32 en otra escena: 8/16 | Alta: el modelo solo conoce un racimo sobre esta mesa |
| | Confianza alta en los errores (ECE externo 0,31) | Alta: la confianza no prueba que acierte |

## 7. Recomendación

1. **No publicar ni sustituir el modelo de producción.** Ninguna configuración clasifica bien las tres clases a la vez:
   - con el racimo recortado, "leve" oscura se reconoce mal;
   - con el fondo neutro, falla "alta".
2. **El mejor candidato interno es E3_P2** (F1 0,91 con P2).
   - Si decides aceptar la desviación mínima en C3, el siguiente paso sería entrenarlo con todas las fotos y hacer **una** evaluación externa, declarada no independiente.
   - Para el escenario de la ESP32, E8_P2 es igual de preciso y más estable ante la luz.
3. **Con las imágenes existentes ya no queda margen razonable sin forzar los datos:**
   - las pistas de la escena y las lesiones poco visibles de "leve" no se resuelven con más ajustes de hiperparámetros;
   - seguir probando con el mismo conjunto acabaría en sobreajuste a la validación.
4. **Para la tesis, el resultado defendible es el diagnóstico:**
   - el defecto de partición encontrado y corregido;
   - las pruebas controladas de luz y fondo;
   - la evidencia de que "alta" se apoya en parte en la escena.

## 8. Modelo final E3_P2 (11/12/2026, desviación declarada en `05_diagnostico/PREREGISTRO_P2.md`)

- **Archivo:** `03_experimentos/final/FINAL_E3_P2/modelo_nuevo_mobilenetv3large_R_fondo_20261211.keras`.
  - Configuración: MobileNetV3Large con pesos ImageNet, recorte del racimo, fondo 0,5 y semilla 2026.
  - Entrenado con las 1217 fotos durante 12 + 5 épocas.
- **SHA-256:** `0306a7e1681d97f9ec7a3e14871ee57575ea1084a0e94108dd7db5d70a47fdfe`. Tamaño: 31 MB.
  - Su `configuracion.json` registra la partición P2 y `modelo_anterior_usado = false`.
- **Estimación interna:** la de E3_P2 fuera de pliegue (F1 0,91; recall 0,94 / 0,84 / 0,95; "leve" oscura 44 %).
- **Conjunto externo** (una sola evaluación, registrada; **no independiente**):

  | Modelo | Exactitud | F1 macro (IC 95 %) | Recall A / L / S | Matriz (filas reales A, L, S) |
  |---|---|---|---|---|
  | FINAL_E3 (P1) | 0,50 | 0,42 (0,32–0,51) | 0,74 / 0,17 / 0,41 | [17,5,1] [4,1,1] [14,10,17] |
  | **FINAL_E3_P2** | 0,49 | 0,40 (0,30–0,50) | 0,74 / 0,17 / 0,39 | [17,5,1] [4,1,1] [17,8,16] |

  - Las dos filas se calculan **sobre las mismas 70 fotos**, así que son comparables entre sí.
  - Externamente son **prácticamente iguales**: corregir la partición mejora lo que el modelo aprende de la sesión, pero no amplía el dominio.
  - **Por origen** (exploratorio, `05_diagnostico/externo_metricas_por_origen_FINAL_E3_P2.csv`):

    | Origen | Aciertos |
    |---|---|
    | ESP32 | 8/16 |
    | Viñedo | 6/15 (Sano 1/9) |
    | Resto | 20/39 |

- **Tiempo por imagen en CPU:** máscara 538 ms + modelo 69 ms (p90 85 ms).

**Conclusión:** E3_P2 es el mejor modelo **interno** que se puede obtener con estas fotos y conviene documentarlo como tal. **Fuera de la mesa y la sesión del dataset sigue acertando solo la mitad**, así que no está listo para producción.
