# Alternativa B: corregir la segmentación sin reentrenar

- **Fecha:** 2026-12-10.
- **Modelo:** el mismo `modelo_ganador.keras` (SHA-256 `06add122…`), verificado sin cambios. No se tocó Render, FastAPI, MariaDB ni las fotos originales.
- **Datos:** las mismas 398 fotos reservadas (36 grupos) y las 29 fotos reales sin etiqueta.
- **Variante de producción:** todas las cifras usan TTA 0,75/0,25, como en producción.
- **Comprobación previa:** la variante B0, con semilla fija, produce **exactamente** la misma entrada que `procesar_imagen` de FastAPI.

## 1. Variantes probadas

Todas conservan el formato que vio el modelo en el entrenamiento: recorte con padding, máscara suavizada, fondo gris 127 y letterbox a 224. Solo cambia cómo se calcula la máscara.

| Variante | Resolución de la máscara | Iteraciones | Margen del rectángulo | Semilla |
|---|---|---|---|---|
| B0_actual_s0 | 640 (actual) | 5 | 5,5 % | 0 |
| B0_actual_s1 | 640 (actual) | 5 | 5,5 % | 1 |
| B1_mask320 | 320, aplicada sobre la imagen de 640 | 5 | 5,5 % | 0 |
| B2_mask320_3it | 320 | 3 | 5,5 % | 0 |
| B3_margen2 | 640 | 5 | **2 %** | 0 |
| B4_mask320_margen2 | 320 | 5 | 2 % | 0 |

**Método para no "elegir con el examen":** se declaró de antemano que la variante se elige con los grupos `test` (251 fotos) y se confirma con los grupos `reserva_manual` (147 fotos).

## 2. Resultados

| Variante | Acc. selección (test) | Acc. confirmación (reserva) | Acc. total | F1 macro total | Acc. por grupo | Tiempo serial / foto* |
|---|---|---|---|---|---|---|
| B0 actual, semilla 0 | **0,928** | 0,844 | 0,897 | 0,882 | 0,889 | 5,3 s |
| B0 actual, semilla 1 | 0,928 | 0,864 | 0,905 | 0,888 | 0,889 | 5,0 s |
| B1 máscara 320 | 0,247 | 0,701 | 0,415 | 0,392 | 0,694 | 0,65 s |
| B2 máscara 320, 3 it | 0,243 | 0,708 | 0,415 | 0,391 | 0,694 | 0,49 s |
| B3 margen 2 % | 0,912 | **0,918** | **0,915** | **0,889** | **0,944** | 4,8 s |
| B4 máscara 320 + margen 2 % | 0,873 | 0,837 | 0,859 | 0,834 | 0,806 | 0,97 s |

\*Tiempo en un núcleo de este PC, solo la segmentación. En Render (0,1 CPU) es varias veces mayor.

### Matrices de confusión totales

Filas = real, columnas = predicho, orden [Alta, leve, Sano].

```
B0 s0: [[180,16,1],[0,83,15],[1,8,94]]
B3   : [[195, 2,0],[0,77,21],[1,10,92]]
B1   : [[  1,170,26],[0,82,16],[1,20,82]]
```

### Estabilidad (el GrabCut actual no fija la semilla)

- Al cambiar solo la semilla, el **5,5 % de las predicciones cambia de clase**.
- La accuracy varía entre 0,897 y 0,905, y la IoU mediana de la máscara entre semillas es 0,93.
- En producción, **la misma foto puede dar clases distintas** en dos llamadas.
- Cualquier diferencia entre variantes de 1 a 2 puntos queda dentro de este ruido.

## 3. Hallazgo principal: el modelo depende de los artefactos de la máscara

- **Con máscara a 320 (B1, B2):** la Pudrición Alta pasa de 180 aciertos a **1**; casi todas se predicen "leve".
- **El motivo, visto en los paneles** (`paneles/discrepan_entre_variantes/`, por ejemplo `uva_2026-10-22_03-05-22_318495.png`):
  - En la sesión de Pudrición Alta, el GrabCut actual deja como "primer plano" **la tabla de madera y parte del fondo**, además de las uvas. El modelo responde "Alta" con un 92 % de confianza.
  - Cuando la máscara recorta **solo el racimo**, que sería una segmentación *mejor*, el mismo modelo responde "leve".
- **Conclusión:** una parte importante de lo que el modelo aprendió como "Pudrición Alta" es **"imagen con madera / fondo segmentado de esa sesión"**, no la lesión de la uva.
- **Coherencia con lo anterior:** encaja con la sección 5 del informe previo. Cada clase se fotografió en una sesión distinta, y el GrabCut del entrenamiento produjo recortes característicos de cada sesión.

**Implicación:** "corregir" la segmentación sin reentrenar **no puede** mejorar la generalización real. Si la máscara mejora, el modelo pierde el atajo del que depende; si se mantiene la máscara actual, el atajo sigue ahí.

## 4. ¿B3 (margen 2 %) es mejor?

**Datos a favor:**
- Mejor resultado total: 0,915 frente a 0,897–0,905.
- Mejor en la reserva: 0,918.
- Mejor por grupo: 0,944.
- Corrige casi toda la Pudrición Alta (195 de 197).

**Datos en contra:**
- En el conjunto de selección (test) es **peor** que B0: 0,912 frente a 0,928.
- Empeora el recall de "leve": 77 aciertos frente a 83.
- La ventaja total (+1 a 2 puntos) es del mismo tamaño que el ruido por semilla.
- En las fotos reales coincide con B0 solo en el 86 %, y sin etiquetas no se sabe cuál acierta.

**Veredicto:** con el criterio declarado de antemano, **no se demuestra una mejora**. B3 no debe publicarse como "mejor segmentación".

## 5. Fotos reales sin etiqueta (29)

| Variante | Coincide con B0 actual |
|---|---|
| B3 margen 2 % | 86 % |
| B2 máscara 320, 3 it | 83 % |
| B1 máscara 320 | 79 % |
| B4 | 72 % |

Las máscaras de las 29 fotos, en todas las variantes, están en `paneles/reales_sin_etiqueta/`. Sin las etiquetas no puede decirse cuál acierta más.

## 6. Recomendación

1. **No cambiar la segmentación en producción.** Ninguna variante B mejora de forma demostrada. Las más rápidas (320) destruyen la clase Pudrición Alta.
2. **Único cambio seguro y recomendable: fijar la semilla de GrabCut** (`cv2.setRNGSeed(0)` antes de `grabCut`).
   - No cambia la exactitud esperada (B0 s0 y s1 son equivalentes).
   - Elimina que la misma foto reciba clases distintas en llamadas distintas.
   - Es un cambio de una línea en FastAPI; **no se ha aplicado**: requiere tu autorización y un despliegue.
3. **La solución de fondo es la alternativa D (reentrenar),** con estos cambios:
   - las tres clases fotografiadas en las **mismas** sesiones, superficies y luces;
   - validación por sesión;
   - idealmente, una segmentación que recorte solo el racimo, aplicada igual en entrenamiento y en producción.

   Así se elimina el atajo "madera = Pudrición Alta" y, además, se podría usar la máscara a 320, que es unas 5 veces más rápida, cuidando que la de producción coincida exactamente con la del entrenamiento.
4. **Etiquetar las 29 fotos reales** (`..\evaluacion_fotos_reales_sin_etiqueta_20261210\PLANTILLA_ETIQUETADO.csv`). Sigue siendo necesario para medir cualquier alternativa fuera del dataset.

## 7. Archivos

| Archivo / carpeta | Contenido |
|---|---|
| `metricas_alternativa_b.json` | Métricas de selección, confirmación, total, por grupo, estabilidad y tiempos |
| `tabla_alternativa_b.csv` | Predicción, confianza y estado de la máscara para cada foto y variante (incluye las 29 reales) |
| `paneles/discrepan_entre_variantes/` | 40 fotos donde las variantes no coinciden: entrada 224 y máscara de cada variante |
| `paneles/reales_sin_etiqueta/` | Los mismos paneles para las 29 fotos reales |
| `scripts/alternativa_b.py` | El script usado |
