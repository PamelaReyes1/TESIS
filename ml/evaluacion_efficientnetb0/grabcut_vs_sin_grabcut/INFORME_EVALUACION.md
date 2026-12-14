# Evaluación de EfficientNetB0: con GrabCut frente a sin GrabCut

- **Fecha:** 2026-12-10.
- **Modelo evaluado:** `servicio-ia-uvas/models/modelo_ganador.keras` (SHA-256 `06add122…`). El modelo solo se leyó: el SHA se verificó antes y después y no cambió.
- **Lo que no se tocó:** Render, MariaDB, el frontend, las fotografías originales y los pesos del modelo. No se reentrenó nada.
- **Preprocesamiento:** el mismo que usa FastAPI (`app/preprocessing.py`): `procesar_imagen(..., "grabcut")` y `encuadrar`.
- **TTA:** igual que en producción, 0,75 de la imagen original y 0,25 de la imagen reflejada horizontalmente.

---

## 1. Resumen ejecutivo

En el conjunto de imágenes reservadas, que el modelo nunca vio, **la entrada CON GrabCut es mucho mejor que la entrada SIN GrabCut**:

| Variante | Accuracy (foto) | F1 macro (foto) | IC95 % accuracy* | Accuracy (grupo) | F1 macro (grupo) | Errores |
|---|---|---|---|---|---|---|
| Con GrabCut | **0,887** | **0,869** | 0,70 – 0,97 | 0,833 | 0,781 | 45 / 398 |
| Con GrabCut + TTA | **0,892** | **0,874** | 0,71 – 0,97 | **0,861** | **0,801** | 43 / 398 |
| Sin GrabCut | 0,374 | 0,369 | 0,16 – 0,79 | 0,611 | 0,514 | 249 / 398 |
| Sin GrabCut + TTA | 0,367 | 0,359 | 0,17 – 0,77 | 0,611 | 0,514 | 252 / 398 |

\*Intervalo bootstrap que remuestrea **grupos** (36), no fotos, porque las fotos de un mismo grupo no son independientes.

- **Por qué la variante sin GrabCut "parecía" mejor:** esa impresión no viene de este conjunto etiquetado. Viene de las fotos reales tomadas fuera del dataset (móvil, gaveta verde, mano), que **no tienen etiqueta**. Sobre ellas no se puede afirmar qué variante acierta.
- **Indicio sobre esas fotos:** en las que se revisaron, el Grad-CAM sin GrabCut se concentra en el fondo y en los bordes (ver sección 6).
- **Limitación importante del dataset:** cada clase se fotografió en una sesión distinta, con horario e iluminación diferentes. Esto infla las métricas y hace que **ninguna** variante tenga demostrada su generalización a condiciones nuevas (sección 5).

---

## 2. Conjunto de evaluación

- **Fuente:** `PT\dataset` (1218 fotos ESP32 de 640×480). Particiones de `~/comparacion_modelos_uvas_profesional_01/auditoria/`.
- **Imágenes usadas:** todas las de los grupos pHash asignados a `test` (251 fotos) o a `reserva_manual` (147 fotos).
  - Total: **398 fotos en 36 grupos**.
  - Por clase: Pudrición Alta 197, Pudrición leve 98, Sano 103.
- **Separación respecto al entrenamiento:** ningún grupo de este conjunto aparece en train ni en validation. Las etiquetas son las de las carpetas originales; no se inventó ninguna.
- **Por qué se dan métricas por foto y por grupo:** las fotos de un mismo grupo son casi duplicados. Por eso se reportan los dos niveles. El nivel de grupo (n = 36) es el más honesto.

### Fotos reales sin etiqueta

- **Origen:** las 29 fotos de `pruebas_manual\entrada`. Ninguna tiene etiqueta.
- **Dónde están sus predicciones:** se generaron por separado en `..\evaluacion_fotos_reales_sin_etiqueta_20261210\PLANTILLA_ETIQUETADO.csv`, con la columna `clase_real` vacía para que la completes tú.
- **Lo que se observa sin etiquetas:**
  - Las dos variantes coinciden solo en el **72 %** de esas fotos (21 de 29).
  - Sin GrabCut se predice "Sano" 16 veces; con GrabCut, 8 veces.

---

## 3. Métricas completas

Las matrices de confusión tienen las filas = clase real y las columnas = clase predicha, en el orden [Alta, leve, Sano].

### 3.1 Con GrabCut (+TTA entre paréntesis)

```
             Alta  leve  Sano
Alta  (197)   180   17     0      TTA: 182 15 0
leve   (98)     0   82    16
Sano  (103)     1   11    91
```

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| Pudrición Alta | 0,99 | 0,91 | 0,95 |
| Pudrición leve | 0,75 | 0,84 | 0,79 |
| Sano | 0,85 | 0,88 | 0,87 |

### 3.2 Sin GrabCut

```
             Alta  leve  Sano
Alta  (197)     2  195     0
leve   (98)     0   98     0
Sano  (103)     1   53    49
```

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| Pudrición Alta | 0,67 | **0,01** | 0,02 |
| Pudrición leve | 0,28 | 1,00 | 0,44 |
| Sano | 1,00 | 0,48 | 0,64 |

Sin GrabCut, el modelo **colapsa hacia "Pudrición leve"**: casi toda la Pudrición Alta y la mitad de las uvas sanas se predicen como leve.

### 3.3 Comparación pareada (por foto)

| Resultado | Fotos |
|---|---|
| Aciertan ambas | 125 |
| Solo acierta con GrabCut | **228** |
| Solo acierta sin GrabCut | 24 |
| Fallan ambas | 21 |

- **Diferencia de accuracy (sin − con):** −0,513, con IC95 % por grupos de −0,79 a +0,02.
- **Por qué el intervalo es tan amplio:** pocos grupos (36). El efecto, sin embargo, es grande y en la misma dirección en casi todos los grupos.

### 3.4 Calibración y errores con confianza alta

| Variante | ECE | Confianza media en aciertos | Confianza media en errores | Errores con conf ≥ 0,80 | Errores con conf ≥ 0,90 |
|---|---|---|---|---|---|
| Con GrabCut | 0,033 | 0,95 | 0,69 | 16 | 10 |
| Con GrabCut + TTA | 0,039 | 0,94 | 0,70 | 17 | 10 |
| Sin GrabCut | 0,395 | 0,86 | 0,71 | 24 | 1 |
| Sin GrabCut + TTA | 0,447 | 0,85 | 0,73 | 19 | 0 |

- **Con GrabCut** el modelo está bien calibrado en este conjunto. Aun así, comete **10 errores con confianza ≥ 90 %**: una confianza alta no prueba que la predicción sea correcta.
- **Sin GrabCut** la calibración es mala: ECE de 0,40.

### 3.5 Tiempos (mediana por foto, en este PC y no en Render)

| Paso | Tiempo |
|---|---|
| GrabCut | 9,7 s (p95 18,8 s); 10 procesos en paralelo compitiendo por la CPU, así que es una cota alta |
| Letterbox sin GrabCut | 0,003 s |
| Una pasada del modelo en CPU, lote 1 | 0,37 s |

| Variante | Tiempo total por foto |
|---|---|
| Con GrabCut | ≈ 10,1 s |
| Con GrabCut + TTA | ≈ 10,4 s |
| Sin GrabCut | ≈ 0,38 s |
| Sin GrabCut + TTA | ≈ 0,75 s |

GrabCut es casi todo el costo, lo mismo que se midió en Render (`AUDITORIA_RENDIMIENTO.md`).

---

## 4. Análisis de errores

### 4.1 Con GrabCut (45 errores)

| Confusión | Fotos |
|---|---|
| Alta → leve | 17 |
| leve → Sano | 16 |
| Sano → leve | 11 |
| Sano → Alta | 1 |

- No hay confusiones Alta ↔ Sano, salvo un caso. Las confusiones son entre **clases vecinas**, lo esperable en una escala de severidad.
- En las fotos que fallan con GrabCut, la fracción de primer plano detectada es menor (mediana 0,28 frente a 0,40 en los aciertos): la máscara recorta menos uva.
- **Paneles "fallan ambas":** el 80 % de la activación Grad-CAM con GrabCut cae **fuera** de la máscara, es decir, sobre el fondo gris neutro. En esos casos, o la máscara dejó fuera la parte relevante, o el modelo no encontró evidencia en la uva.

### 4.2 Sin GrabCut (249 errores)

- El 78 % de los errores son Alta → leve y el resto Sano → leve.
- En los paneles "solo falla sin GrabCut" (228), la activación Grad-CAM se concentra en:
  - el **15 % exterior de la imagen** (mediana 67 %);
  - las **franjas grises del letterbox** (mediana 39 %).

  En los aciertos de referencia esos valores son 40 % y 13 %.
- Lectura: el modelo atiende a bordes, fondo y relleno, no al racimo.

### 4.3 Condiciones de imagen (variante sin GrabCut)

| Condición | Aciertos | Errores |
|---|---|---|
| Nitidez (var. laplaciana) | 122 | 89 |
| Reflejos especulares (%) | 0,02 | 0,72 |

Las fotos más borrosas o con reflejos fallan más. Aun así, estas diferencias son pequeñas frente al efecto principal, que es la falta de segmentación.

---

## 5. Revisión del entrenamiento

| Aspecto | Hallazgo | Evaluación |
|---|---|---|
| Partición antes del aumento | Sí. Primero se agrupó por pHash y se repartió por grupos; después GrabCut; el aumento ocurre dentro del modelo y solo en entrenamiento | Correcto; no hay copias aumentadas en test |
| Fotos distintas usadas para entrenar | Solo **72** (1 canónica por grupo): Alta 11, leve 29, Sano 32 | Muy pocas, sobre todo de Pudrición Alta |
| Test original de la tesis | 12 imágenes (1 por grupo), accuracy 0,833 | Muestra muy pequeña |
| Umbral pHash | 3 (estricto) | El **52,5 %** de las fotos evaluadas está a menos de 5 min de una foto de entrenamiento de la misma clase |
| Sesiones por clase | Alta: 22-oct de 03 a 06 h. Leve: 21-oct de 19 a 22 h. Sano: 21-oct de 15 a 19 h. Solo se solapan en la hora 19 | **Clase confundida con sesión** |
| Brillo medio por clase | Alta 108,6 · leve 93,7 · **Sano 52,3** | Las sanas se fotografiaron mucho más oscuras: posible atajo |
| Entrada vista en entrenamiento | GrabCut → JPEG q96 → bilinear a 224 (casi identidad). Siempre con fondo gris 127 | Sin GrabCut, el fondo real está **fuera de distribución** |
| Semilla de GrabCut | Ni el entrenamiento ni FastAPI fijan `cv2.setRNGSeed` | Pequeña variación entre ejecuciones |

**Contaminación entre particiones:** no la hay a nivel de grupo. Sí hay **proximidad temporal y de sesión**, por lo que las métricas de las secciones 1 y 3 son **optimistas** respecto a fotos tomadas otro día, con otra luz u otro fondo.

---

## 6. Por qué la variante sin GrabCut "parece" funcionar mejor

1. **El modelo solo aprendió con fondo gris neutro.** Todas las imágenes de entrenamiento pasaron por GrabCut. Sin GrabCut recibe madera, mano, gaveta y franjas de relleno, una distribución que nunca vio. En el conjunto etiquetado eso lo hunde (37 %).

2. **En las fotos reales del móvil, GrabCut a veces recorta mal**, con objetos grandes y fondos verdes. Sin GrabCut, el modelo cae en "Sano" porque el fondo claro o verde y la alta confianza se parecen al patrón de la sesión "Sano".
   - Ejemplo: `imagen-1785271088778` da 99,6 % "Sano" sin GrabCut, con el Grad-CAM sobre la gaveta verde y los bordes.
   - Si esas uvas eran efectivamente sanas, la variante sin GrabCut **acertó por un motivo incorrecto**.

3. **La impresión de "mejor" no está medida.** Esas 29 fotos no tienen etiqueta, así que "parece mejor" significa "coincide con lo que esperaba quien miró la foto". Para comprobarlo hay que etiquetarlas (plantilla preparada).

4. **El dataset confunde clase con sesión e iluminación.** Esto puede hacer fallar a cualquier variante en condiciones nuevas, y explicaría por qué ninguna convence con fotos del mundo real.

---

## 7. Alternativas (evaluadas, ninguna implementada)

| Alt. | Descripción | Ventajas | Limitaciones y riesgos | Resultado esperado o medido |
|---|---|---|---|---|
| **A** | Usar la imagen sin GrabCut como entrada principal | Rápido (≈ 0,4 s), sin fallos de máscara | El modelo no fue entrenado así; en datos etiquetados **0,374** frente a 0,887 | **No recomendada** con este modelo |
| **B** | Mantener EfficientNetB0 y corregir la segmentación (semilla fija, rectángulo inicial adaptado, tamaño de trabajo menor, revisión de la fracción de primer plano) | Mantiene la distribución de entrenamiento; puede reducir errores en fotos de móvil y el tiempo | Requiere validar que la máscara nueva siga siendo igual de "gris neutro"; sin etiquetas reales no se mide la mejora | Probable mejora en fotos reales; hay que medirla |
| **C** | Ajustar el preprocesamiento sin reentrenar (p. ej., sin GrabCut pero con recorte central y fondo gris, o normalización de brillo) | Barato y reversible | Es "parchear" una entrada para imitar el entrenamiento; riesgo de sobreajustar a pocas fotos | Incierto; se puede medir con este mismo script |
| **D** | Fine-tuning adicional con fotos representativas de los errores y de condiciones nuevas | Ataca la causa real (pocas fotos, sesiones únicas por clase) | Necesita fotos **nuevas etiquetadas**, de cada clase en varias sesiones, luces y fondos; requiere tu autorización para reentrenar | Mejor generalización, si se valida en fotos de sesiones no vistas |
| **E** | Combinar las predicciones con y sin GrabCut | Fácil de implementar | **Medido:** peso 1,0 / 0,9 / 0,75 / 0,5 en GrabCut da accuracy 0,892 / 0,879 / 0,867 / 0,847 | **Empeora** en el conjunto evaluado: no se justifica |

---

## 8. Recomendación

**Mantener la variante actual de producción: con GrabCut + TTA** (accuracy 0,892; F1 macro 0,874; 0,861 por grupo). Conservar también los criterios de incertidumbre ("revisión manual"): hay errores con confianza ≥ 90 %.

No pasar a la variante sin GrabCut. La única evidencia a su favor son fotos sin etiquetar, y en las fotos etiquetadas su rendimiento cae a menos de la mitad.

## 9. Plan de mejora sin perder lo existente

1. **Etiquetar** las 29 fotos reales (`PLANTILLA_ETIQUETADO.csv`) y volver a ejecutar la comparación con ellas. Es la prueba que falta.
2. **Capturar un conjunto de validación nuevo:** las tres clases fotografiadas en las **mismas** sesiones y luces, y también con fondos distintos (ESP32 y móvil). Mínimo unos 10 racimos por clase en 2–3 días distintos.
3. **Alternativa B (segmentación):** probarla offline con este mismo script, sin tocar Render.
4. **Si (1) y (2) muestran que el problema es la generalización, alternativa D (fine-tuning):**
   - partir de los pesos actuales, en una carpeta nueva, sin sobrescribir el modelo publicado;
   - validar por sesión ("leave-one-session-out");
   - se hará solo con tu autorización.
5. **Herramienta local:** las tablas y los paneles de este informe ya muestran siempre la clase predicha y su confianza; los avisos de incertidumbre quedan en columnas aparte. Si quieres, se adapta `probar_carpeta_imagenes_uvas_wsl.py` para hacer lo mismo.

---

## 10. Archivos entregados (en esta carpeta)

| Archivo / carpeta | Contenido |
|---|---|
| `tabla_fotografias.csv` | Las 398 fotos con predicción, confianza y probabilidades de las 4 variantes; estado y fracción de GrabCut; tiempos; brillo, reflejos y nitidez; distancia temporal al entrenamiento |
| `metricas.json` | Todas las métricas, matrices, IC bootstrap, calibración y condiciones |
| `errores/<variante>/real_X__predicho_Y/` | **Copias** de los originales mal clasificados; el nombre empieza con la confianza |
| `visualizaciones/<categoría>/` | 281 paneles: original, entrada 224 con y sin GrabCut, máscara, Grad-CAM de ambas y probabilidades de las 4 variantes |
| `visualizaciones/resumen_gradcam.csv/.json` | Fracción de la activación en bordes, en el relleno gris y fuera de la máscara |
| `..\evaluacion_fotos_reales_sin_etiqueta_20261210\` | Predicciones, plantilla de etiquetado y 29 paneles de las fotos reales sin etiqueta |

Grad-CAM es una herramienta de diagnóstico. Indica qué zonas influyen en la salida; no demuestra que el modelo haya reconocido una lesión.
