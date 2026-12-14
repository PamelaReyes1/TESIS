# Modelo nuevo e independiente: auditoría del dataset y plan de entrenamiento

- **Fecha:** 10/12/2026.
- **Carpeta de trabajo:** `Pamela Tesis\modelo_nuevo_20261210\`.
- **Dataset auditado:** `Pamela Tesis\dataset`.

**Qué no se ha hecho:**
- No se modificó ni eliminó ningún original.
- No se cargó `modelo_ganador.keras` ni se usaron sus pesos o sus predicciones.
- No se tocó Render, FastAPI ni MariaDB (solo se leyeron exportaciones de la BD ya existentes).
- No se ha lanzado ningún entrenamiento real: solo una prueba de humo de 1 época por fase para verificar el código.

---

## 1. Informe real de la carpeta `dataset`

### 1.1 Qué hay

| Dato | Valor |
|---|---|
| Archivos | 1218 JPEG (no hay otros tipos ni subcarpetas extra) |
| Por clase | Pudrición alta 418, Pudrición leve 405, Sano 395 |
| Resolución | 640×480 en las 1218 (ESP32-CAM en VGA); todas se decodifican |
| Duplicados exactos (SHA-256) | 0 |
| Copias aumentadas dentro de `dataset` | 0 |
| Marca de tiempo | Nombre de archivo (`uva_AAAA-MM-DD_HH-MM-SS_*.jpg`), una foto cada 30 s |

**Copias aumentadas:** existen fuera de esta carpeta, en `dataset_uvas_preparado` (2553 aumentadas, todas en el train de la división antigua). Allí la división se hizo **antes** de aumentar y ningún original aparece en dos particiones, pero esa división era aleatoria dentro de la sesión.

### 1.2 Cuántas fotografías independientes hay realmente

Cada clase es **una sola captura continua**, en una sesión distinta:

| Clase | Intervalo | Tomas | Fotos por toma (mín / mediana / máx) |
|---|---|---|---|
| Sano | 21-oct 15:31 → 19:03 | 42 | 1 / 10 / 40 |
| Pudrición leve | 21-oct 19:05 → 22:28 | 27 | 1 / 8 / 74 |
| Pudrición alta | 22-oct 03:04 → 06:33 | 12 | 1 / 10 / 171 |

- Una **toma** es una disposición estable del racimo: el operador lo recolocaba, en "Sano" casi exactamente cada 5 minutos. Dentro de una toma las fotos son casi idénticas (diferencia estructural mediana entre fotos consecutivas de 0,03, frente a más de 0,25 en un cambio de toma). Archivo: `00_auditoria/inventario_dataset.csv`, columna `toma`.
- **Unidades realmente distintas:** 81 tomas, no 1218 fotos. Hay muchas menos **racimos físicos** que tomas, pero no se pueden contar sin la persona que los fotografió.
- **Estimación visual de racimos** (hojas `00_auditoria/hojas/tomas_*.jpg`):
  - Pudrición alta: unos 4–6 racimos (T001–T007, T008, T009, T011–T012).
  - Pudrición leve: varios, de tamaños muy diferentes (algunos de 3–4 bayas).
  - Sano: pocos racimos recolocados muchas veces.
- **Casi duplicados entre pliegues:** 674 pares de pHash muy parecidos, todos en "leve". Comprobé a simple vista que son **racimos distintos en el mismo sitio de la misma mesa**: el parecido lo da la escena fija, no hay fotos repetidas.

### 1.3 Fondos e iluminación (corrige una afirmación anterior)

Las tres clases están sobre **la misma mesa de madera con manchas de pintura azul**. La madera, por sí sola, no distingue las clases.

> **Corrección:** en el documento 11 del protocolo v4 escribí "en el v3, madera = Alta/leve y escena oscura = Sano". Es incorrecto: Sano también está sobre madera, solo que mucho más oscura.

Lo que sí cambia con la clase es la **luz** y, en "alta", la **orientación de la cámara** (vista girada). Datos de `00_auditoria/iluminacion_por_toma.csv`; brillo 0–255, medianas:

| Clase | Brillo de la mesa | Brillo del racimo | Azul/rojo de la mesa | Qué pasó |
|---|---|---|---|---|
| Sano | 48 (64 → 38) | 62 | 1,04 | Luz de día que se apaga de 15:47 a 19:03 |
| Pudrición leve | 106 | 110 | 0,97 | 19:05–19:44 a oscuras (≈ 41, como el final de Sano); a las 19:44 se enciende una lámpara |
| Pudrición alta | 107 | 119 | 0,95 | De madrugada con la lámpara |

**Consecuencias:**
- **Leve frente a Sano:** solo es comparable con la misma luz en un tramo: 79 fotos de "leve" a oscuras frente a unas 140 del final de "Sano". Ese tramo es la **prueba clave** de si un modelo distingue las clases por la uva o por la luz.
- **Alta frente a leve iluminada:** comparten luz parecida, así que esa comparación sí depende sobre todo del racimo.
- **Coherencia con estudios anteriores:** ya se había comprobado que un clasificador que solo ve el color global separa las clases con una exactitud balanceada de 0,92, y la hora de captura sola, con 0,95.

### 1.4 Calidad y etiquetas

- **Una foto excluida:** A_T010 tiene una **mano** en la escena. Se conserva en el inventario, marcada como "excluida".
- **Fotos menos nítidas** (5 % inferior de nitidez): 25 de leve y 36 de Sano, todas oscuras. Se conservan: son reales y los aumentos cubren esa condición.
- **Exposición:** ninguna foto quemada ni totalmente negra.
- **Objeto ajeno:** un trozo de papel blanco junto al racimo en tomas de leve y Sano.
- **Etiquetas:**
  - **Pudrición alta:** se ven manchas marrones y bayas oscuras arrugadas en T001–T008. En las tomas largas (T009 y T012, con 292 fotos) las lesiones son pequeñas.
  - **Pudrición leve:** a tamaño completo se ven algunas manchas pequeñas, pero en muchas tomas el racimo parece sano a simple vista.
  - **No inventé etiquetas.** Este es el **mayor riesgo de validez** de la tesis: necesita la confirmación de QC (los racimos de "leve", y si T009/T012 son realmente "alta").

### 1.5 Metadatos y registros que ya existían

| Fuente | Contenido | Uso en el modelo nuevo |
|---|---|---|
| `experimentos_v3/01_auditoria` | Inventario, pHash, escenas, atajos | Contrastado; coincide |
| `experimentos_v3/02_manifiesto/manifiesto_multimodal.csv` | Temperatura y humedad por foto, del registro de captura (Δ ≈ 0,5 s) | Solo contexto (apartado 5) |
| `experimentos_v3/03_particiones` | Partición intra-sesión `seed42`. Su test ya se examinó (`REGISTRO_ACCESOS_TEST.jsonl`) | **No se reutiliza** |
| `dataset_uvas_preparado` | División antigua 851/183/184 + 2553 aumentadas; grupos provisionales | **No se reutiliza** |
| `PLANTILLA_anotacion_racimos_QC.csv` | Plantilla para asignar `bunch_id` | Sigue vacía: **0 racimos anotados** |

### 1.6 ¿Se puede evaluar de forma independiente?

| Nivel | ¿Posible? | Por qué |
|---|---|---|
| Por sesión | **No** | Hay una sola sesión por clase: dejar una sesión fuera es dejar una clase fuera |
| Por racimo | **No se puede certificar** | No hay identificadores de racimo |
| Por toma / bloque temporal | **Sí** | Validación cruzada agrupada de 4 pliegues (apartado 2.2) |
| Con la luz equiparada | **Sí, parcial** | Leve a oscuras frente al final de Sano |
| Externa (otras fotos) | **Sí, con salvedades** | 70 fotos (Sano 41, Alta 23, leve 6) con etiqueta **provisional**, ya inspeccionadas al evaluar el modelo anterior, así que **no son completamente nuevas**. Se usan **una sola vez** y se informan como tales |

---

## 2. Plan de aprovechamiento de las imágenes existentes

### 2.1 Qué se usa

- **1217 fotos**, todas las del dataset salvo la de la mano.
- Todas las fotos de una toma van **siempre juntas** en el mismo pliegue.
- No se descarta nada por "repetitivo". El peso de cada toma se equilibra con el muestreo y la ponderación por clase.

### 2.2 Particiones (fijadas antes de entrenar)

Archivo `01_particiones/particion_cv4.csv`, SHA-256 `626d32a2…`. Cada pliegue reúne un bloque contiguo de tomas de **cada** clase:

| Pliegue | Alta | Leve | Sano | Qué contiene |
|---|---|---|---|---|
| 1 | 171 (T012) | 97 (incluye las 79 a oscuras) | 98 | Prueba de luz: el modelo nunca vio "leve" oscura |
| 2 | 121 (T009) | 128 | 100 | |
| 3 | 73 (T008, T011) | 72 | 90 | |
| 4 | 52 (T001–T007) | 108 | 107 | Racimos de "alta" con lesiones más visibles |

- **Por pliegue de prueba k:** se entrena con 2 pliegues, se detiene (early stopping) con el pliegue k+1 y se evalúa en k. El pliegue de prueba no interviene ni en el entrenamiento ni en la parada.
- **Comprobaciones superadas** (`03_experimentos/cache/verificacion_particiones.json`):
  - cada toma está en un solo pliegue;
  - ningún SHA-256 se repite;
  - ninguna foto externa está dentro del dataset.

### 2.3 Máscaras del racimo

| Versión | Método | Uso |
|---|---|---|
| v1 | GrabCut a 320 px (semilla fija 0) + color de baya + filtro de componentes | **Evaluación y producción** (no necesita nada de la sesión) |
| v2 | v1 + modelo de "mesa vacía" de la sesión (la cámara está fija y el racimo cambia de sitio entre tomas) | **Solo entrenamiento**: elimina las tablas claras que v1 incluía en "leve" |

- **Revisión:** las revisé en hojas de contacto (`02_mascaras/hojas/`).
- **Límites:**
  - una lesión **en el borde** del racimo podría quedar recortada en parte; las máscaras se dilatan 7–9 px para reducirlo;
  - la variante N (fondo neutro) depende de esa precisión; la variante R (recorte) no.

---

## 3. Arquitecturas y experimentos propuestos

**Recursos reales del equipo:** RTX 3050 Laptop con 4 GB, 7 GB de RAM en WSL y 12 núcleos. Una época tarda unos 8 s, así que una validación cruzada completa tarda 10–25 min.

| Arquitectura | Pesos | Estado |
|---|---|---|
| **MobileNetV3Large** | ImageNet (Keras) | **Falta descargar** `weights_mobilenet_v3_large_224_1.0_float_no_top_v2.h5` (≈ 12 MB, storage.googleapis.com) |
| **EfficientNetV2B0** | ImageNet (Keras) | **Falta descargar** `efficientnetv2-b0_notop.h5` (≈ 24 MB, storage.googleapis.com) |
| MobileNetV2 (alternativa ligera) | ImageNet (Keras) | Ya en caché; con estos pesos se hizo la prueba de humo |

- **EfficientNetB0 queda excluida**, aunque sus pesos ImageNet estén en caché, para que la arquitectura sea independiente de la del modelo anterior.
- **Nunca** se cargan pesos de `modelo_ganador.keras`. El script se detiene si faltan los pesos, en vez de descargarlos sin autorización.

**Entrenamiento** (`scripts/entrenar_cv.py`):
- **Transfer learning:** cabeza GAP + Dropout 0,3 + Dense(3) con L2.
- **Fine-tuning progresivo:** fase 1 con la base congelada (lr 1e-3, hasta 12 épocas); fase 2 con el 30 % final de la base descongelado y BatchNorm congelado (lr 1e-4 con decaimiento coseno, hasta 40 épocas).
- **Regularización:** early stopping por `val_loss` (paciencia 4/6, recuperando los mejores pesos), label smoothing 0,05, pesos por clase y semillas fijas.

**Aumentos** (en línea, solo en entrenamiento y después de dividir):
- **Luz:** ×0,55–1,6, contraste, gamma 0,65–1,5, temperatura de color por canal, saturación y tono ±3°.
- **Geometría:** escala 78–100 %, giros de 90°, reflejos y ruido.
- **Lo que no se usa:** cutout ni borrados, para no eliminar lesiones.
- **Control visual:** `03_experimentos/control_aumentos.jpg` muestra que las manchas se conservan.

**Sustitución controlada de fondo:**
- Con la máscara v2, el racimo se pega sobre otro fondo con probabilidad p.
- **Banco de fondos:** 120 imágenes; 90 recortes de las tres mesas vacías (por ejemplo, un racimo de "alta" sobre la mesa oscura de "Sano") y 30 fondos sintéticos.

**Experimentos (pre-registrados, en este orden):**

| # | Arquitectura | Entrada | Fondo | Luz | Pregunta |
|---|---|---|---|---|---|
| E1 | MobileNetV3Large | O completa | – | – | Línea base sin aislar el racimo |
| E2 | MobileNetV3Large | R recorte | – | – | ¿Aislar el racimo ayuda? |
| E3 | MobileNetV3Large | R recorte | p = 0,5 | – | ¿Sustituir el fondo reduce el atajo? |
| E4 | MobileNetV3Large | N neutro | p = 0,5 | – | ¿Neutralizar el fondo es mejor que recortar? |
| E5 | EfficientNetV2B0 | la mejor de E1–E4 | ídem | – | Arquitectura |
| E6 | MobileNetV2 | ídem | ídem | – | Alternativa ligera |
| E7 | la mejor | ídem | ídem | normalizada | ¿Normalizar la luz quita el atajo de iluminación? |

- **Regla de selección, fijada antes de ver resultados:**
  1. el mayor F1 macro fuera de pliegue, siempre que se cumpla el criterio C2 (luz equiparada);
  2. si dos candidatos quedan a menos de 0,02 de F1, se elige el más ligero o el más robusto al fondo.
- **Modelo final:** se reentrena con las 1217 fotos durante la mediana de épocas de la validación cruzada. Se guarda como `modelo_nuevo_<arq>_<entrada>_<fecha>.keras` con su configuración, SHA-256, semillas y partición. **Nunca** con el nombre `modelo_ganador.keras`.

---

## 4. Procedimiento reproducible de evaluación

1. **Métricas fuera de pliegue:**
   - Accuracy y F1 macro, con IC 95 % por bootstrap **por toma**;
   - Precision y Recall por clase y matriz de confusión;
   - calibración: ECE, Brier y diagrama de fiabilidad.
2. **Siempre se muestran la clase predicha y sus tres probabilidades**, aunque la confianza sea baja (el script ya lo guarda así).
3. **Sensibilidad:**
   - subconjunto con la **luz equiparada** (leve oscura frente a Sano tardía);
   - **re-iluminación**: imponer a cada foto la luz de otra clase;
   - **sustitución de fondo**: 8 fondos, incluidas las mesas de las otras clases;
   - **solo fondo**: el racimo borrado.
4. **Grad-CAM:** fracción de la atribución que cae dentro del racimo.
5. **Tiempo por imagen** en CPU y GPU, separando máscara e inferencia.
6. **Conjunto externo:** **una sola vez**, al final, con el modelo final, y con acceso registrado en `REGISTRO_ACCESOS_EXTERNO.jsonl`.

**Criterios de aceptación** (propuestos; aprobación pendiente):

| | Criterio | Umbral |
|---|---|---|
| C1 | F1 macro fuera de pliegue | ≥ 0,80 |
| C2 | Exactitud balanceada leve/Sano con la luz equiparada | ≥ 0,70. Si no se cumple, la separación entre leve y Sano **se atribuye a la luz** y así debe constar en la tesis |
| C3 | Predicción estable ante 8 fondos / sigue al fondo donante | ≥ 90 % / ≤ 5 % |
| C4 | Predicción estable ante re-iluminación | ≥ 85 % |
| C5 | Atribución dentro del racimo | ≥ 70 % |
| C6 | Externo: Recall de Sano y de Alta | ≥ 0,70 (leve, con n = 6, solo de forma descriptiva) |
| C7 | Inferencia en CPU (sin máscara) | ≤ 1 s por imagen |

No se acepta ninguna mejora que solo aparezca en imágenes aumentadas o ya vistas: todas las métricas se calculan sobre fotos originales que no estaban en el entrenamiento.

---

## 5. Temperatura y humedad (NodeMCU + DHT11)

**Lo que hay:**

| Fuente | Contenido |
|---|---|
| Fotos del dataset | 1217/1218 con temperatura y humedad del **registro de captura** (Δ ≈ 0,5 s). Temperatura 31,0–32,9 °C, humedad 67–72 % en **toda** la serie |
| `mediciones` (exportación del 28-nov) | 6561 lecturas, **1 sensor** (ubicación "Prototipo IoT de monitoreo de uvas", sin zona), del 20 al 28-nov (6 días con datos), cada 30 s. **No hay ninguna del 21–22 oct**, así que la BD no puede emparejarse con las fotos del dataset |
| `imagenes` / `analisis_imagen` | 18 / 18 (fotos de pruebas de producción); 9 imágenes tienen `id_medicion` |

**Problemas comprobados:**
1. **Rango del sensor:** el DHT11 mide de 20 a 90 % de humedad con ±5 %, y de 0 a 50 °C con ±2 °C, en pasos de 1 unidad.
   - En la BD, el **79 % de las lecturas de humedad es > 90 %** (mediana 96 %), es decir, fuera de especificación: saturación o condensación.
   - Hay 14 lecturas con humedad 0 (fallos de lectura).
2. **Diferencias entre clases menores que la precisión del sensor:** en el dataset, la temperatura entre clases varía menos de 2 °C y la humedad menos de 5 %, ambas por debajo de la precisión del DHT11.
   - Además, la humedad "separa" las clases (0,63) solo porque cambia con la hora: la hora sola llega a 0,95.
   - Usarla como variable de entrenamiento **enseñaría la sesión, no la pudrición**.
3. **Lógica de asociación del backend** (`telemetria-iot/services/diagnosticosRepository.js`):
   - toma la **última** medición (`ORDER BY fecha_hora DESC LIMIT 1`) **sin ventana de tiempo**, así que si el sensor se cae se asocia una lectura vieja;
   - viene **desactivada** por defecto (`asociarMedicion = false`).
4. **Zona horaria:** la BD usa la hora del sistema en **UTC+1** y Ecuador está en UTC−5, una diferencia de 6 h. Cualquier emparejamiento por fecha tiene que corregirla.
5. **Zona:** no existe ningún campo de zona o ubicación por medición; solo hay un sensor.

**Conclusión:**
- **No hay datos multimodales válidamente emparejados ni suficientes** para un experimento imagen frente a imagen + ambiente.
- La temperatura y la humedad se quedan como **módulo de monitoreo independiente**. Este dataset reproduce el resultado de la ablación ambiental anterior: el atajo de sesión.

**Diseño de integración propuesto** (no implementado):
- La clase visual y sus tres probabilidades salen **solo de la imagen**. Ninguna regla ambiental puede cambiar la clase (una temperatura o humedad alta **nunca** produce "Pudrición alta").
- Junto al diagnóstico se muestra la medición más cercana **dentro de ±60 s**, con la hora corregida a UTC−5. Fuera de esa ventana: "sin medición".
- Un **indicador de condiciones** separado, con, por ejemplo:
  - horas con humedad > 85 % en las últimas 24 h;
  - temperatura media;
  - lecturas fuera del rango del sensor (marcadas como "no fiables", no como riesgo).
- **Alertas de desviación** respecto al rango de almacenamiento que defina QC, como contexto para estudiar factores de deterioro.
- **Para un estudio multimodal futuro** harían falta:
  - un sensor más preciso (SHT31/SHT40, ±2 % de humedad);
  - varias sesiones con las **tres clases** bajo condiciones ambientales distintas;
  - el historial ambiental de **cada racimo** durante su almacenamiento, no la lectura del instante de la foto.

---

## 6. Recomendación (provisional, hasta tener los resultados)

- **Candidato principal: MobileNetV3Large con recorte del racimo, sustitución de fondo y aumentos de luz** (E3). Es ligero para el CPU de Render y aísla el racimo sin depender de que la máscara sea perfecta.
- **Alternativa: EfficientNetV2B0**, si mejora el F1 en más de 0,02 sin empeorar C2–C5.
- La decisión se tomará con la regla del apartado 3 y los criterios C1–C7, no con la exactitud sola.
- **Riesgo que hay que decir con franqueza:**
  - es probable que el modelo nuevo separe bien "alta" del resto, porque sus lesiones son visibles;
  - **"leve" frente a "Sano" puede no ser separable con estas fotos**: casi siempre difieren en la luz, y las lesiones de "leve" son pequeñas;
  - el criterio C2 lo dirá.
  - Si C2 falla, el modelo puede seguir entregando las tres clases, pero la tesis debe declarar esa limitación. No debe presentarse una exactitud alta como prueba de que detecta la pudrición leve.

## 7. Archivos

| Carpeta | Contenido |
|---|---|
| `00_auditoria/` | `inventario_dataset.csv` (1218 filas: hash, pHash, toma, nitidez, luz, fondo), `resumen_auditoria.json`, `iluminacion_por_toma.csv`, `hojas/` |
| `01_particiones/` | `particion_cv4.csv/.json` (pliegues y huella), `conjunto_externo.csv` (70 incluidas, 1 excluida) |
| `02_mascaras/` | `png/` (v1), `png2/` (v2), `indice_mascaras.csv`, `fondos/` (mesas vacías), `hojas/` |
| `03_experimentos/` | `cache/` (entradas O/R/N a 256 px, banco de fondos, verificación), `control_aumentos.jpg`, `cv/PRUEBA_DE_HUMO/` |
| `scripts/` | `auditoria_dataset.py`, `tomas.py`, `mascaras.py`, `mascaras_fondo.py`, `particiones.py`, `externas.py`, `comun_nuevo.py`, `preparar_entradas.py`, `entrenar_cv.py`, `ver_aumentos.py` y hojas de contacto |

**Reproducir** (WSL, en este orden): `auditoria_dataset.py` → `tomas.py` → `mascaras.py` → `mascaras_fondo.py` → `particiones.py` → `externas.py` → `preparar_entradas.py` → `entrenar_cv.py`.
