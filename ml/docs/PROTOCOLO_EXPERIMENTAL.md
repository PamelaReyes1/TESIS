# Protocolo experimental v3 (definido antes de entrenar)

Este protocolo fija las decisiones **antes** de ver resultados. Cualquier cambio
posterior se registra con su fecha y su motivo.

## 1. Preguntas de investigación (alineadas con los objetivos específicos 2, 3 y 5)

* P1. ¿Qué arquitectura (MobileNetV2, EfficientNetB0, ResNet50) clasifica mejor el
  **estado visual presente** del racimo (Sano / Pudrición leve / Pudrición alta) en
  **sesiones de captura nuevas**?
* P2. ¿Mejora la clasificación al añadir temperatura y humedad contemporáneas, con las
  mismas fotos y las mismas particiones?
* P3. ¿Cuánto se puede predecir solo con el ambiente? (línea base: regresión logística)
* P4 (solo con datos longitudinales). ¿Puede anticiparse la aparición de deterioro en un
  horizonte H con información disponible antes del evento?

## 2. Adquisición de datos nuevos (necesaria para que P1-P3 sean válidas)

El dataset actual tiene **una sesión por clase**, de modo que no permite responder P1-P3
(ver `DIAGNOSTICO_TECNICO.md` §1). Protocolo mínimo propuesto:

1. **Unidad experimental: el racimo.** Cada racimo recibe una etiqueta física con su
   `bunch_id` y se registra su lote de origen (`lote_id`).
2. **Etiqueta asignada por control de calidad (QC)** de PIAGPRA antes de fotografiar,
   con un criterio escrito (por ejemplo: % de bayas con lesión o moho visible).
   Lo ideal son dos evaluadores, para medir el acuerdo entre ellos con kappa.
3. **Sesiones intercaladas.** En cada sesión se fotografían racimos de las **tres**
   clases en orden aleatorio. Ninguna clase debe ocupar un bloque horario propio.
4. **Tamaño orientativo:** ≥ 10 sesiones en días distintos, ≥ 8 racimos por clase y
   sesión, 3-5 fotos por racimo (girándolo y moviéndolo). La frecuencia de 30 s no
   aporta fotos independientes.
5. **Variación controlada:** iluminación (lámpara encendida y apagada, hora del día),
   distancia y orientación. Esta variación debe darse **dentro de cada clase**.
6. **Ambiente:** lectura cada ≤ 30 s, con su marca de tiempo del mismo reloj (NTP) y su
   `id_medicion`. Se recomienda un sensor SHT31/SHT40 y registrar dónde está el sensor.
7. **Reserva externa:** 2-3 sesiones completas que no se miran hasta el final (test
   externo), más fotos reales de la ESP32-CAM en planta.
8. **Para P4 (riesgo futuro):** fotografiar los mismos racimos una vez al día durante
   5-10 días en condiciones ambientales distintas, y registrar el día en que aparece el
   deterioro según QC.

## 3. Construcción y partición

1. `auditoria` → `manifiesto` → `ambiente`. Revisar las figuras y la plantilla de QC.
2. `particiones --modo por_sesion`: StratifiedGroupKFold con `grupo = bunch_id`, o
   `session_id` si no hay anotación. Se usan ≈ 60/20/20 grupos. La partición se congela
   con la huella SHA-256 del manifiesto y **no se regenera** al cambiar de arquitectura.
   La etapa se niega a continuar si una clase tiene menos de 3 unidades o si la clase
   es una función de la hora.
3. Solo se usan **fotos originales** en validación y test. La aumentación es en línea,
   dentro del modelo, y actúa solo durante el entrenamiento.
4. Visual y multimodal usan el **mismo subconjunto** de fotos (las que tienen medición
   válida). Un modelo visual con todas las fotos sería un experimento aparte.
5. Con ≤ 15 grupos, se usa validación cruzada agrupada (5 pliegues) para elegir la
   arquitectura, y la reserva externa para la prueba final.

## 4. Entrenamiento (idéntico para las 6 configuraciones)

| Elemento | Decisión | Justificación |
|---|---|---|
| Entrada | RGB 224×224, letterbox sin deformar (`segmentacion=ninguna`); GrabCut v2 determinista como variante con la misma partición | GrabCut asume que el racimo está centrado y puede recortar lesiones; hay que demostrar que aporta |
| Preprocesamiento | Dentro del modelo: MobileNetV2 [−1,1]; EfficientNetB0 [0,255] con su normalización interna; ResNet50 «caffe» BGR con medias | Coincide con los pesos ImageNet de Keras 3 / TF 2.21 |
| Aumentación | Volteos, rotación ±18°, zoom 8 %, traslación 4 %, brillo ±10 %, contraste ±10 % | Moderada, para no borrar los cambios de color del deterioro |
| Fase 1 | Backbone congelado, AdamW lr 1e-3, weight decay 1e-4, ≤ 15 épocas | Transfer learning estándar |
| Fase 2 | Se descongela el 20 % superior con **BatchNorm congelada**, lr 1e-5, ≤ 15 épocas | Evita alterar las estadísticas de BN con lotes de 16 |
| Regularización | Dropout 0,35/0,30, L2 1e-4, label smoothing 0,05, pesos de clase balanceados | Ayuda a calibrar la confianza y limita la sobreconfianza |
| Rama ambiental | Normalización con media/varianza de train guardada en el modelo → Dense 16 → Dense 8 → concatenación → Dense 64 → Softmax. **Dropout de modalidad 30 %** | Evita que el ambiente sustituya a la imagen |
| Criterio único | Checkpoint, parada temprana (paciencia 5) y selección de fase: F1 macro de validación, desempate por log loss | Un solo criterio, sin contradicciones |
| Semillas | 42, 7, 2026 (media ± desviación) | Varianza entre ejecuciones |
| GPU (RTX 3050, 4 GB) | `memory_growth`, `mixed_float16`, lote 16, `clear_session` entre modelos, Grad-CAM de una imagen por paso | La prueba de humo pasó con las 6 configuraciones |
| Reanudación | `ultimo_<fase>.keras` + `estado_<fase>.json` por época, escritura atómica; `mejor_cabeza.keras` no se borra nunca | Probado en `tests/prueba_reanudacion.py` |

## 5. Estado actual frente a riesgo futuro (cómo presentarlo en la tesis)

| Nivel | Qué es | Datos necesarios | Estado |
|---|---|---|---|
| 1 | Clasificación del **estado visual actual** | Fotos con etiqueta QC | Implementado; su validez depende de §2 |
| 2 | Clasificación **multimodal del estado actual** | Lo anterior más el ambiente contemporáneo | Implementado; hoy la contribución ambiental no es demostrable |
| 3 | **Indicador de riesgo ambiental** (reglas) | Umbrales con fuente bibliográfica, validados con datos de planta | Las reglas de `server.js` no tienen fuente: hay que citarlas o marcarlas como provisionales |
| 4 | **Alertas preventivas** | Nivel 3 más persistencia (`alertas`) | Tabla en la BD; el backend no la usa |
| 5 | **Predicción futura** a H días | Seguimiento longitudinal (§2.8) | **No hay datos.** No debe afirmarse |

Las probabilidades Softmax **no** son el porcentaje de superficie podrida ni la
probabilidad validada de que el racimo se pudra.

## 6. Evaluación

* En validación, para cada configuración: accuracy, balanced accuracy, precisión,
  recall y F1 (macro, weighted y por clase), matrices de confusión absoluta y
  normalizada, ROC-AUC OvR, curvas PR, log loss, kappa, MCC, Brier, ECE, IC95 % por
  bootstrap **de grupos**, errores graves (Alta→Sano, Leve→Sano, Sano→deterioro),
  errores con confianza > 0,9, latencia, tamaño y parámetros.
* Diagnósticos: Grad-CAM (y fracción de activación en el borde, como aproximación del
  fondo), sensibilidad al brillo (×0,6…×1,4) y, en multimodal, ambiente permutado,
  ambiente fijado a la media de train y barrido de humedad.
* **Regla de selección** (`evaluacion.REGLA_SELECCION`): F1 macro de validación →
  log loss → errores graves → ECE → latencia. El test no interviene.
* **Test:** una sola vez, con `test-final`. Cada acceso queda en
  `REGISTRO_ACCESOS_TEST.jsonl`. El test histórico de 210 fotos y la «reserva» de
  `profesional_01` ya se usaron para tomar decisiones y no sirven como evaluación externa.
* **Rechazo y revisión manual:** el umbral de confianza se elige en validación con la
  curva cobertura-error (`calibracion_cobertura.png`). Se informa la cobertura y el
  error de las predicciones aceptadas. Se evalúa también con fotos sin uvas, borrosas y
  sobreexpuestas.

## 7. Uso del dataset actual mientras llegan datos nuevos

Con `--modo diagnostico_intra_sesion` se pueden depurar el pipeline y comparar las
variantes **entre sí**. Todo informe derivado debe incluir esta frase: *«Partición
intra-sesión: train, validación y test comparten sesión, racimos e iluminación; las
métricas no estiman el desempeño ante capturas nuevas.»*
