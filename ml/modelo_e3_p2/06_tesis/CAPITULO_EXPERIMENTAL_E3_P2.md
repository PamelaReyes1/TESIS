# Evaluación experimental del modelo E3_P2 (material para el capítulo de resultados)

- **Fecha de cierre:** 11/12/2026.
- **Qué incluye:** solo resultados que ya se calcularon y están guardados en la carpeta `modelo_nuevo_20261210`.
  - Cada cifra indica de qué archivo sale.
  - Las rutas se dan **relativas a esa carpeta**; `06_tesis/` es la carpeta de este documento.
- **Qué no se hizo:** no se reentrenó ningún modelo ni se modificaron Render, FastAPI, MariaDB, el sistema IoT o los modelos anteriores.

## 1. Qué es E3_P2

| Elemento | Valor |
|---|---|
| Arquitectura | MobileNetV3Large con pesos ImageNet genéricos de Keras; cabeza GAP → Dropout 0,3 → Dense(3, softmax) |
| Pesos de partida | Solo ImageNet; **no** se usó el EfficientNetB0 anterior (`modelo_anterior_usado = false`) |
| Entrada | Recorte cuadrado del racimo (máscara GrabCut + semilla de color), 224 × 224 px |
| Entrenamiento | Fase 1 con la base congelada: 12 épocas, Adam 1e-3. Fase 2 ajustando el 30 % final de la base (BatchNorm congelado): 5 épocas, coseno 1e-4. Suavizado de etiquetas 0,05 y pesos por clase |
| Aumentos | En línea, después de dividir los datos: rotaciones de 90°, espejo, recorte del 78–100 %, luz, contraste, gamma, color, ruido, y **sustitución del fondo** con probabilidad 0,5. No se generaron copias en disco. Las transformaciones solo mueven o reiluminan las lesiones; no las alteran |
| Semilla | 2026 |
| Partición de la validación | P2 (`01_particiones/particion_cv4_luz.csv`, SHA-256 `3b2233b1…`) |
| Archivo | `03_experimentos/final/FINAL_E3_P2/modelo_nuevo_mobilenetv3large_R_fondo_20261211.keras` (31 MB; 2 999 235 parámetros) |
| SHA-256 | `0306a7e1681d97f9ec7a3e14871ee57575ea1084a0e94108dd7db5d70a47fdfe` |
| Pre-registro | `05_diagnostico/PREREGISTRO_P2.md`, con la **desviación declarada**: el modelo sigue al fondo donante en el 10,3 % de los casos y el umbral era ≤ 10 % |

### 1.1 Verificación del modelo
Archivo: `06_tesis/verificacion_modelo_final.json`.
- **Archivos necesarios:** están los 14 (modelo, configuración, historial, partición, pre-registro, predicciones, código y pesos ImageNet).
- **Huellas:** el SHA-256 del modelo y el de la partición coinciden con los registrados.
- **Recarga:** el modelo se vuelve a cargar desde disco y reproduce las 70 predicciones externas guardadas. La diferencia máxima de probabilidad es 1,2 × 10⁻⁷ y las 70 clases coinciden.
- **Limitación de reproducibilidad:** volver a entrenarlo con la misma semilla en GPU no garantiza pesos idénticos bit a bit (cuDNN no es determinista). Lo que se reproduce exactamente es la **inferencia** del archivo guardado.

## 2. Procedencia de los datos y contaminación

Archivos: `06_tesis/auditoria_procedencia.json` y `00_auditoria/inventario_dataset.csv`.

| Aspecto | Resultado |
|---|---|
| Archivos en `dataset/` | 1218 JPG de 640 × 480, todos con el nombre automático de captura `uva_AAAA-MM-DD_hh-mm-ss_*.jpg` |
| Aumentos guardados en disco | **Ninguno**: ningún nombre indica aumento y no hay duplicados exactos (SHA-256) |
| Origen | **Tres sesiones continuas**, una por clase, con una foto cada 30 s sobre la misma mesa de madera |
| Excluidas | 1 (toma A_T010: una mano en la escena) → **1217 fotos usadas** |
| Unidad de independencia | La **toma** (disposición de un racimo): 80 tomas usadas, 81 contando la excluida. No existe identificador del racimo físico |
| Fotos casi idénticas (pHash ≤ 4) | 27 230 pares en la misma toma (fotos consecutivas) y 360 pares entre pliegues distintos |
| Toma en un único pliegue | **Sí**: 0 tomas repartidas entre pliegues |
| Pares entre pliegues, revisados a ojo | Cuatro pares de tomas (L_T026–T030, L_T026–T031, L_T030–T032 y S_T073–T077) se parecen por **la mesa y la luz**, pero el racimo es distinto: cambian el número, la forma y la posición de las bayas (`figuras/pares_casi_identicos_entre_pliegues.jpg`) |
| Externas frente al dataset | 0 SHA-256 compartidos; distancia pHash mínima de 16 (ninguna ≤ 8) |
| Banco de fondos | 120 fondos sin uvas: mesas vacías de las 3 sesiones y fondos sintéticos |

**Limitaciones de independencia:**
- **Racimos repetidos:** al no haber identificador de racimo físico, no se puede descartar que el mismo racimo, recolocado, aparezca en tomas de pliegues distintos. Hay 19 fronteras entre tomas consecutivas de pliegue distinto. Las métricas internas pueden ser algo optimistas.
- **Clase y sesión van juntas:** cada clase es una sesión distinta, con su hora, luz y orientación de la cámara. La validación por tomas **no** separa clase y sesión. Por eso se añadieron pruebas controladas (apartado 3.3).
- **Fondos de mesa vacía:** el modelo de mesa vacía se calculó con una foto de cada toma, también de las tomas de prueba. Solo contiene la mesa, sin uvas; su efecto se considera despreciable, pero queda declarado.

## 3. Validación interna (fotos no vistas por su modelo)

**Método:**
- Validación cruzada agrupada en 4 pliegues con la partición P2.
- Para cada pliegue de prueba k, el modelo se entrena con dos pliegues, se detiene con el pliegue k % 4 + 1 y se evalúa en k.
- Así se obtienen 1217 predicciones fuera de pliegue (`03_experimentos/cv/E3_P2/predicciones_fuera_de_pliegue.csv`).
- **Matiz:** estas cifras estiman el rendimiento de la *configuración* E3_P2. El modelo final usa la misma configuración, entrenado con todas las fotos.

### 3.1 Métricas globales (`tablas/resumen_interno_vs_externo_E3_P2.csv`)

| Evaluación | n | Exactitud | F1 macro (IC 95 % por tomas) | ECE | Brier |
|---|---|---|---|---|---|
| **Interna** (validación cruzada P2) | 1217 | **0,910** | **0,909** (0,798–0,958) | 0,077 | 0,158 |
| Externa exploratoria | 70 | 0,486 | 0,400 (0,305–0,503) | 0,321 | 0,817 |

### 3.2 Por clase, interna (`tablas/rendimiento_por_clase_interno_E3_P2.csv`)

| Clase | n | Precisión | Recall | F1 |
|---|---|---|---|---|
| Pudrición alta | 417 | 0,963 | 0,938 | 0,950 |
| Pudrición leve | 405 | 0,907 | 0,840 | 0,872 |
| Sano | 395 | 0,862 | 0,952 | 0,905 |

**Matriz de confusión interna** (filas = clase real; columnas = predicha A / L / S; `figuras/fig1_matrices_confusion_E3_P2.png`):

| Clase real | Alta | Leve | Sano |
|---|---|---|---|
| Alta | 391 | 16 | 10 |
| Leve | 15 | 340 | 50 |
| Sano | 0 | 19 | 376 |

### 3.3 Pruebas controladas (`tablas/pruebas_controladas_E3_P2.csv`)

| Prueba | Resultado | Lectura |
|---|---|---|
| Luz equiparada: "leve" y "Sano" fotografiadas con la mesa igual de oscura | Exactitud balanceada 0,711 | "Sano" oscura bien (0,98, n = 148), pero **"leve" oscura solo 0,44** (35/79) |
| Misma predicción con 8 fondos distintos | 0,666 | En un tercio de las fotos, cambiar el fondo cambia la clase |
| Sigue la clase del fondo donante | 0,103 | Límite pre-registrado: 0,10 (desviación declarada) |
| Re-iluminación | 0,835 | |
| Grad-CAM dentro del racimo | 0,446 | Más de la mitad de la atribución cae fuera del racimo |
| Confianza con solo el fondo (racimo borrado) | 0,80 | La escena aún contiene información de la sesión |

### 3.4 Errores internos (`tablas/errores_internos_por_toma_E3_P2.csv`)
Hay 110 errores, concentrados en **16 de 80 tomas**:

| Toma | Errores | Se predice como | Nota |
|---|---|---|---|
| L_T014 | 26/26 | Sano | "leve" oscura |
| L_T016 | 11/11 | Sano | "leve" oscura |
| L_T017 | 6/6 | Sano | "leve" oscura |
| L_T026 | 15/47 | Alta | |
| A_T011 | 13/13 | leve | |
| S_T050 | 9/9 | leve | |
| S_T053 | 7/9 | leve | |

- **Los errores se agrupan por toma:** cuando el modelo falla una disposición, la falla casi entera.
- **Confianza:** la confianza media en los errores es de 0,5–0,85, así que **una confianza alta no garantiza acierto**.

### 3.5 Comparación de configuraciones con las mismas fotos y pliegues

Archivos: `tablas/comparacion_experimentos_cv.csv` y `figuras/fig3_experimentos_P2.png`.

**Partición P2:**

| Exp. | F1 | C2 luz equiparada | Sigue al donante | Grad-CAM dentro del racimo |
|---|---|---|---|---|
| **E3_P2** (recorte) | 0,909 | 0,711 | 0,103 | 0,45 |
| E8_P2 (recorte + aumentos tipo ESP32) | 0,897 | 0,704 | 0,122 | 0,42 |
| E8N_P2 (fondo neutro + aumentos) | 0,760 | 0,918 | 0,009 | 0,71 |

**Partición P1** (no comparable con P2; ver el apartado 6): EfficientNetV2B0 (F1 0,745) y MobileNetV2 (F1 0,740) quedaron por debajo de MobileNetV3Large (F1 0,871) con la misma entrada.

E8N_P2 separa "leve" y "Sano" con la misma luz, pero confunde "alta" con "leve" (recall de "alta" 0,53). Esto indica que **parte del acierto en "alta" del recorte procede de la escena de esa sesión**.

## 4. Evaluación externa EXPLORATORIA (70 fotos)

**Por qué no es una prueba independiente:**
- Las etiquetas son provisionales y no las ha validado QC.
- Las fotos ya se habían inspeccionado con modelos anteriores.
- Se evaluaron una sola vez, sin ajustar nada después.
- El registro de accesos está en `01_particiones/REGISTRO_ACCESOS_EXTERNO.jsonl`.

**Rendimiento por clase** (`tablas/rendimiento_por_clase_externo_E3_P2.csv`):

| Clase | n | Precisión | Recall | F1 |
|---|---|---|---|---|
| Pudrición alta | 23 | 0,447 | 0,739 | 0,557 |
| Pudrición leve | **6** | 0,071 | 0,167 | 0,100 |
| Sano | 41 | 0,889 | 0,390 | 0,542 |

**Matriz de confusión externa** (filas = clase real; columnas = predicha A / L / S):

| Clase real | Alta | Leve | Sano |
|---|---|---|---|
| Alta | 17 | 5 | 1 |
| Leve | 4 | 1 | 1 |
| Sano | 17 | 8 | 16 |

**Por origen** (clasificado a mano según el aspecto; `05_diagnostico/externo_metricas_por_origen_FINAL_E3_P2.csv`):

| Origen | n | Aciertos | IC 95 % (Wilson) |
|---|---|---|---|
| ESP32-CAM | 16 | 8 | 0,28–0,72 |
| Viñedo | 15 | 6 | 0,20–0,64 |
| Móvil: caja o mano | 12 | 6 | 0,25–0,75 |
| Primer plano | 12 | 6 | 0,25–0,75 |
| Estudio o internet | 15 | 8 | 0,30–0,75 |

**Errores** (`tablas/errores_externos_E3_P2.csv`; paneles en `04_evaluacion/final/FINAL_E3_P2/paneles_externo/`):
- **"Sano" como "alta":** 17 de 41. En el viñedo y con varios racimos, la máscara no aísla un racimo.
- **Calibración:** el modelo se equivoca con confianza alta (ECE 0,32; `figuras/fig2_calibracion_E3_P2.png`).

## 5. Fotografías de la ESP32-CAM (16)

Archivos: `tablas/esp32_16_fotos_E3_P2.csv` y `figuras/fig5_esp32_16_fotos_E3_P2.jpg`.

| | Alta | Leve | Sano | Total |
|---|---|---|---|---|
| n | 4 | 1 | 11 | 16 |
| Aciertos de E3_P2 | 2 | 1 | 5 | **8** (50 %, IC 95 % 0,28–0,72) |
| Aciertos del EfficientNetB0 antiguo | – | – | – | 2 |

**Qué se observa en los paneles:**
- **Condiciones de captura:** todas son de 320 × 240, en otra escena (caja de cartón, mano, tela), no en la mesa del dataset.
  - En 2 fotos la luz es muy escasa y en otras 2 la uva apenas aparece.
  - En varias el racimo llena el encuadre, así que el recorte equivale a la foto completa.
- **Aciertos con lesiones visibles:** dos racimos de "alta" con bayas pardas y deshidratadas (0,87 y 0,99) y una "leve" con una mancha visible (0,91).
- **Errores:** sobre todo "Sano" que pasa a "alta" o "leve" en fotos oscuras, muy cercanas o en las que casi no se ve la uva. En 5 de los errores, la confianza es ≥ 0,75.

**Lo que se puede y no se puede afirmar:**
- **No** se puede afirmar nada general sobre el rendimiento del sistema con la ESP32-CAM. Con 16 fotos (4 de "alta" y 1 de "leve") el intervalo de confianza va de 0,28 a 0,72, y no se puede estimar el rendimiento por clase.
- Lo único que sí se puede afirmar es que **fuera de la escena de entrenamiento el modelo no es fiable** y que la calidad de la captura (luz y encuadre) influye mucho.
- El propio dataset también se capturó con la ESP32-CAM, en VGA de 640 × 480, con la cámara fija sobre la mesa. El F1 interno de 0,91 corresponde a **ese** escenario controlado de la ESP32-CAM. Las 16 fotos externas son de la ESP32-CAM en otras escenas y a 320 × 240.

## 6. Comparación con el EfficientNetB0 antiguo (mismas 70 fotos)

**Cómo se hizo:** `scripts/comparar_antiguo_nuevo.py`; resultados en `06_tesis/comparacion_antiguo_nuevo.json`, `tablas/comparacion_antiguo_nuevo_externo.csv` y `figuras/fig4_antiguo_vs_nuevo_externo.png`.
- **Modelo antiguo:** `modelo_ganador.keras` (SHA-256 `06add122…`), ejecutado **solo para inferencia**.
- **Su propio flujo del servicio:** GrabCut grabcut_v1 y TTA con reflejo (0,75 / 0,25).
- **Su regla de producción por defecto:** confianza ≥ 0,80, margen ≥ 0,20 y sin desacuerdo con el TTA; si no se cumple, "revisión manual".

| Métrica (n = 70) | EfficientNetB0 antiguo | MobileNetV3Large E3_P2 |
|---|---|---|
| Exactitud | 0,314 | **0,486** |
| F1 macro (IC 95 %) | 0,319 (0,211–0,423) | **0,400** (0,297–0,502) |
| Recall alta / leve / sano | 0,26 / 0,83 / 0,27 | 0,74 / 0,17 / 0,39 |
| ECE | 0,416 | 0,321 |
| Aceptadas con la regla de producción | 29, de las que acierta el 24 % | 39, de las que acierta el 51 % |
| ESP32-CAM (n = 16) | 2/16 | 8/16 |

- **Prueba de McNemar exacta** (descriptiva, no pre-registrada): solo el nuevo acierta en 21 fotos y solo el antiguo en 9 (p = 0,043).
- **El recall de "leve" del antiguo (0,83) no indica que detecte mejor "leve":** predice "leve" en 45 de las 70 fotos.

**Limitaciones de esta comparación:**
1. **Las fotos no son una prueba independiente:** son las mismas 70 externas, con etiquetas provisionales y ya vistas antes. Es una comparación exploratoria.
2. **Cada modelo se usa con su sistema completo:** el antiguo con GrabCut de producción y TTA, el nuevo con su máscara, su recorte y sin TTA. Se comparan sistemas, no solo arquitecturas.
3. **No es posible una comparación interna válida:** el antiguo se entrenó con fotos de este mismo dataset (su test original tenía n = 12).
4. **Lectura de las fotos:** el nuevo lee con OpenCV (sin rotación EXIF) y el antiguo con PIL y rotación EXIF. Afecta a pocas fotos de móvil.
5. **Mediciones anteriores del modelo antiguo** (otras 65 fotos; Fase 1): exactitud 0,339, y seguía al fondo donante en el 63–67 % de los casos. Se citan solo como referencia, sin compararlas como equivalentes.

## 7. Integración con temperatura y humedad (NodeMCU + DHT11)

**Principio:** la clase de pudrición sale **solo de la imagen**. Temperatura y humedad son **variables ambientales independientes**: se muestran como contexto y **nunca** cambian, fuerzan ni ponderan la clase. Una temperatura o humedad elevadas **no** producen "Pudrición alta".

**Por qué no se integran en el modelo:**

| Motivo | Detalle |
|---|---|
| No hay datos emparejados válidos | La base `mediciones` (6561 lecturas, 20–28/11) no contiene lecturas del 21–22/10, cuando se tomaron las fotos del dataset |
| Diferencias por debajo de la precisión del sensor | En el dataset, la temperatura (31,0–32,9 °C) y la humedad (67–72 %) varían entre clases menos que la precisión del DHT11 (±2 °C, ±5 %) y siguen a la hora de la sesión. Como variable, enseñarían la sesión, no la pudrición |
| Lecturas fuera de especificación | El 79 % de la humedad en la base es > 90 %, fuera del rango del DHT11 (20–90 %), y hay 14 lecturas de 0 % |
| Desfase horario | La base usa UTC+1 y Ecuador está en UTC−5, una diferencia de 6 h |

**Diseño de integración propuesto** (documentado, no implementado):
1. **Diagnóstico visual:** la clase y sus tres probabilidades se muestran siempre, con aviso si la confianza es < 0,60 y con la regla de revisión manual del servicio.
2. **Lectura ambiental asociada:** la medición del NodeMCU **más cercana dentro de ±60 s** a la hora de la foto, con la hora corregida a UTC−5. Fuera de esa ventana se muestra "sin medición", en lugar de la última lectura disponible (que es lo que hace hoy el backend cuando se activa la asociación).
3. **Indicador de condiciones**, separado del diagnóstico:
   - horas con humedad > 85 % en las últimas 24 h;
   - temperatura media;
   - lecturas fuera del rango del sensor, marcadas como "no fiables".
4. **Uso en la tesis:** solo como contexto de almacenamiento y monitoreo. Un estudio multimodal futuro necesitaría:
   - un sensor más preciso (SHT31/SHT40);
   - las tres clases bajo condiciones ambientales distintas;
   - el historial ambiental de cada racimo, no solo la lectura del instante de la foto.

## 8. Herramienta visual de prueba

**Archivo:** `scripts/herramienta_prueba.py`. Es un servidor local que solo escucha en 127.0.0.1 y no guarda las fotos.

**Cómo usarla:** desde WSL, ejecutar `python3 scripts/herramienta_prueba.py` y abrir `http://127.0.0.1:8765`.

**Qué muestra por cada foto elegida:**
- la clase predicha (siempre, con aviso si la confianza es < 60 %);
- las tres probabilidades;
- la entrada exacta del modelo (224 × 224);
- el Grad-CAM de la clase predicha;
- la fracción segmentada y los tiempos.

**Comprobación:** se probó con una foto del dataset y con un dibujo sintético. El dibujo, que **no es una uva**, se clasificó como "Sano" con un 89,8 %. Es un buen ejemplo para la tesis: el modelo siempre elige una de las tres clases y la confianza no indica que la entrada sea válida.

## 9. Conclusiones defendibles

1. **Qué logró E3_P2:** en el escenario controlado del dataset (racimo suelto sobre la mesa, cámara del prototipo), y con disposiciones nunca vistas, alcanza un F1 macro de 0,91 (IC 0,80–0,96), con recall de 0,94 / 0,84 / 0,95.
   - Depende mucho menos del fondo que el modelo anterior.
   - En las mismas 70 fotos externas supera al EfficientNetB0 antiguo (0,49 frente a 0,31; exploratorio).
2. **En qué condiciones funciona:** racimo aislado, sobre una superficie similar, con luz suficiente y el racimo ocupando una parte de la imagen. Tarda unos 0,6 s por foto en CPU: 0,54 s de máscara y 0,07 s del modelo.
3. **Limitaciones:**
   - **"Pudrición leve" con poca luz** se reconoce mal (0,44).
   - **Parte del acierto en "alta" procede de la escena** de su sesión: con el fondo neutro, ese recall cae a 0,53.
   - **Fuera del dominio** (viñedo, otras escenas o fotos ESP32 en otro contexto), el acierto es de alrededor del 50 % y la confianza no es fiable (ECE 0,32).
   - **Cada clase procede de una sola sesión**, sin identificador de racimo y con etiquetas de "leve" aún pendientes de revisión de QC.
4. **Recomendación:**
   - E3_P2 es el mejor modelo que se puede obtener con las imágenes existentes. Se puede presentar como **prototipo validado en condiciones controladas**.
   - **No** se debe presentar como sistema de diagnóstico generalizable ni desplegar sin revisión manual.
   - Para generalizar harían falta sesiones en las que las tres clases compartan luz y escena.
