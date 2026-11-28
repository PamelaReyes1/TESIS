# Diagnóstico técnico — Etapa 1 (28/11/2026)

Revisión hecha sobre los archivos reales. Cada afirmación indica su evidencia. Las
cifras se generan con `ml/ejecutar_etapa.py` y quedan en
`Pamela Tesis/experimentos_v3/01_auditoria` y `02_manifiesto`.

## 0. Qué se revisó y qué no se encontró

| Elemento | Ubicación real | Estado |
|---|---|---|
| Repositorio | `Desktop/tesisPamela-github` (rama `main`, 8 commits) | Revisado: backend, frontend, firmware, SQL, pruebas |
| Microservicio FastAPI | `Pamela Tesis/tesisPamela-main/servicio-ia-uvas` (**fuera del repo**) | Revisado: `app/*.py`, modelo y metadatos desplegados |
| Tesis | `Downloads/Capitulo 1 Pamela (2).docx` | Leída entera (923 párrafos, 20 figuras); figuras 1-8 revisadas a ojo |
| Último entrenamiento («Texto pegado.txt») | **No se encontró el archivo.** El código equivalente está en `~/Untitled7.ipynb` (WSL) y generó `~/comparacion_modelos_uvas_profesional_01` | Revisado línea por línea |
| Dataset original | `Pamela Tesis/dataset` (1218 JPG, 640×480) | Auditado |
| `dataset_uvas_corregido_v2` | **No existe** en la ruta indicada ni en Desktop/Documents/Downloads/WSL `~` | No se pudo verificar `asignacion_grupos_y_particiones.csv` ni `INFORME_FINAL.TXT` |
| Dataset de 127 fotos (tesis §2.9) | No se encontró (`tesisPamela-main/dataset_uvas` tiene carpetas vacías) | No verificable |
| Registro ambiental | `Pamela Tesis/registro_dataset_aumentado.xlsx` (12 000 filas; 1218 «Real») | Usado como fuente; el original `registro_fotos.xlsx` **no existe** |
| Foto `imagen-1784689445183.jpg` | No está en `tesisPamela-main/telemetria-iot/Imagenes` (405 fotos, ninguna con ese nombre) | No disponible |

## 1. Hallazgo principal: la clase está confundida con el instante de captura

**Evidencia** (`resumen_auditoria_imagenes.json`, `figuras/cronologia_clase_brillo.png`):

| Clase | Primera foto | Última foto | Fotos |
|---|---|---|---|
| Sano | 21/10 15:31:22 | 21/10 19:03:54 | 395 |
| Pudrición leve | 21/10 19:05:24 | 21/10 22:28:26 | 405 |
| Pudrición alta | 22/10 03:04:52 | 22/10 06:33:24 | 418 |

* Cada clase es **un único tramo continuo** de unas 3,5 h con una foto cada 30 s.
  En orden temporal hay exactamente 3 rachas de clase. La etiqueta se puede deducir
  de la hora.
* Sano y Pudrición leve son **una misma captura continua**: entre la última foto
  «Sano» y la primera «leve» pasan 90 s.
* Fotos consecutivas: diferencia media absoluta mediana 0,0040 (escala 0-1), SSIM
  mediano 0,984. Hay 24 582 pares casi idénticos (pHash ≤ 4 bits), ninguno entre clases.
* Se detectan 34 «escenas» (colocaciones estables del racimo): 8 en Sano, 12 en
  leve y 14 en alta. **No hay identificador de racimo, lote ni muestra.**
* El brillo medio cambia mucho entre clases: Sano 52,3, leve 93,8, alta 108,7.
  `cronologia_clase_brillo.png` muestra que, durante «Sano», el brillo baja de forma
  continua (de 66 a 40) a medida que cae la luz natural de la tarde. Hacia las 19:50,
  a mitad de «leve», el brillo salta de 40 a 107: la iluminación artificial se enciende
  y sigue encendida durante toda la sesión «Pudrición alta». La iluminación cambia
  **con la clase**, no dentro de ella.

**Prueba de atajos** (`diagnostico_atajos.csv`, regresión logística, exactitud balanceada; el azar es 0,333):

| Variables usadas (ninguna mira la uva) | División aleatoria | Bloques temporales dentro de la sesión |
|---|---|---|
| Solo hora de captura | **1,000** | 0,947 |
| Solo 7 estadísticas globales de color (brillo, contraste, saturación, tono, RGB medio) | **0,985** | 0,920 |
| Solo humedad | 0,711 | 0,629 |
| Solo temperatura | 0,364 | 0,245 |
| Temperatura + humedad | 0,708 | 0,623 |

**Conclusión comprobada.** Un clasificador que conoce solo la hora acierta el 100 %.
Uno que conoce solo el color medio de la foto acierta el 98,5 %, más que la CNN
anterior (94,3 %). Por tanto, el 94 % del primer experimento **no demuestra que la red
reconozca pudrición**: lo explica igual de bien la iluminación o el momento de la
sesión. Esto explica también lo que pasó con la foto nueva: una uva sana bajo otra
iluminación cae en la región de color que el modelo asoció a «Pudrición alta», con
96 % de confianza.

**Consecuencia.** Con estos datos **no existe una partición que mida la generalización**.
Si se separa por sesión, cada conjunto de prueba contiene clases que el modelo nunca
vio. Si se separa dentro de la sesión, train y test comparten racimo, luz y hora.
`particiones.py` bloquea el modo `por_sesion` con este mensaje, a propósito.

## 2. Temperatura y humedad

Fuente: `registro_dataset_aumentado.xlsx`. Para las 1217 fotos con lectura, la lectura
se tomó entre −0,97 s y +2,46 s respecto de la foto (mediana 0,46 s). La
sincronización es correcta. Una foto (`uva_2026-10-21_15-31-22_663568.jpg`) no tiene medición.

| | Pudrición alta | Pudrición leve | Sano |
|---|---|---|---|
| Temperatura media (°C) | 32,46 | 32,45 | 32,39 |
| Rango de temperatura | 32,0-32,9 | 32,0-32,9 | 31,0-32,9 |
| Humedad media (% HR) | 70,7 | 70,3 | 68,6 |
| Valores distintos de humedad | 3 | 3 | 6 |

* **La temperatura no contiene información.** El entero se mantiene en 32 °C durante
  15 h (también de 03:00 a 06:30). El decimal es ruido: autocorrelación lag-1 entre
  −0,01 y 0,24, cuando una variable física medida cada 30 s tendría un valor cercano a 1.
  Los decimales 32,0…32,9 aparecen casi con la misma frecuencia en todas las clases.
  El DHT11 tiene resolución de 1 °C y exactitud de ±2 °C, así que el decimal no tiene
  significado físico. Con solo temperatura se acierta al nivel del azar (0,36).
* **La humedad es real** (autocorrelación 0,87-0,94), pero solo varía entre 67 y 72 % HR.
  Ese rango cae dentro de la exactitud del DHT11 (±5 % HR). Las diferencias entre
  clases (68,6 frente a 70,7) coinciden con el cambio de sesión y de hora, no con un
  mecanismo de pudrición. La humedad permite separar en parte las clases (0,71) porque
  **identifica la sesión**.
* El Excel **aumentado** repite la medición de la foto original en cada imagen
  aumentada. Eso infla de forma artificial el número de «mediciones», aunque no las
  falsifica.

**Conclusión.** Hoy no es posible demostrar que la rama multimodal aporte información
sobre la pudrición. Si un modelo multimodal mejora la métrica con estos datos, lo que
aprende es a reconocer la sesión. El pipeline sí entrena la variante multimodal y la
compara con ablaciones (ambiente permutado, ambiente fijado a la media), pero el
resultado no puede presentarse como un aporte de la temperatura y la humedad.

## 3. Problemas comprobados en el código y en los experimentos anteriores

| # | Problema | Evidencia | Corrección en v3 |
|---|---|---|---|
| 1 | Partición aleatoria foto a foto en el Excel aumentado (70/15/15) | `Nueva carpeta/guardar_fotos.py`, `dividir_imagenes()` baraja archivos sueltos | Partición por unidad experimental, congelada con SHA-256 |
| 2 | La unión transitiva (UnionFind sobre pHash ≤ 3) encadena sesiones enteras: 1218 fotos quedaron en 120 «grupos», con solo 19 en «Pudrición alta» | `profesional_01/auditoria/conteos_particiones.csv`: test = 2/5/5 fotos, validación = 2/5/5 | Solo se informan pares, sin transitividad; la unidad es la sesión o el racimo anotado |
| 3 | La última ejecución eligió con **12 fotos de validación** (EfficientNet F1 = 1,000) y probó con **12 de test** (F1 = 0,830). Ese es el modelo desplegado en FastAPI | `metadata_modelo_ganador.json` (`n_test: 12`) | Se exigen ≥ 5 fotos por clase y partición, IC por grupos y varias semillas |
| 4 | Checkpoint guardado por `val_loss` y selección por F1 macro | `callbacks_fase()` / `max(candidatos…f1_macro)` | Un solo criterio: F1 macro de validación, desempate por log loss (callback propio) |
| 5 | **GrabCut no es determinista** en el servicio desplegado: la misma foto procesada 5 veces cambia el 55 % de los píxeles (hasta 159 niveles) | `tests/prueba_equivalencia_fastapi.py`; `cv2.grabCut` usa el RNG global de OpenCV | `cv2.setRNGSeed(12345)` antes de GrabCut (versión `grabcut_v2_determinista`). **Hay que aplicar el mismo parche en FastAPI** |
| 6 | El entrenamiento leía JPEG recomprimidos (calidad 96) y la inferencia recibe el arreglo en memoria | `preparar_imagenes()` → `Image.save(..., quality=96)` | Caché `.npy` sin pérdida: entrenamiento e inferencia ven el mismo tensor |
| 7 | El script anunciaba una CLI (`argparse`), pero ejecutaba un `SimpleNamespace` y entrenaba al terminar la auditoría | Final de `Untitled7.ipynb` | CLI real con una etapa por invocación (`ejecutar_etapa.py`) y celdas separadas |
| 8 | La «reserva» salió del mismo inventario y del mismo agrupamiento | `RESERVA_MANUAL_NO_UTILIZADA.csv` | Se documenta como no externa. La evaluación externa exige sesiones nuevas |
| 9 | `predecir_imagen.py` (repo, `Nueva carpeta (3)`) convierte clases en «% de afectación» y fuerza «leve» si «Sano» < 40 % | Líneas 153-176 | Está obsoleto (el backend ya usa FastAPI). No debe citarse en la tesis |
| 10 | Las reglas de riesgo de `server.js` (25/30 °C, 70/80 % HR) no tienen fuente. Con las lecturas reales (32 °C, 68-72 % HR), cualquier uva sana daría riesgo «Medio» o «Alto» | `calcularRiesgo()` | Se deben justificar con bibliografía postcosecha o presentarse como reglas provisionales (ver protocolo §6) |
| 11 | «Pudrición leve» y «Pudrición alta» producen el mismo riesgo («Alto») | `calcularRiesgo()` | Decisión de negocio por documentar |

**Funciona correctamente y debe mantenerse:** la autenticación de dispositivos
(`X-Device-Key`, `timingSafeEqual`); la cola de capturas en MariaDB; la persistencia
transaccional de la foto en LONGBLOB; la revisión manual (HTTP 202) que no inventa un
diagnóstico; la validación de rangos en `/mediciones`; el mapeo de clases a la BD
(`inferenceClient.js`); el orden de clases `[Pudricion Alta, Pudricion leve, Sano]`;
y el preprocesamiento por arquitectura dentro del modelo (sin doble normalización).

**Falta implementar:** inicio de sesión y usuarios (RF-01, RF-02). El frontend no
tiene login y el backend no usa la tabla `usuarios`. Tampoco se usan las tablas
`alertas`, `predicciones` y `modelos_ml`. Por defecto no se asocia ninguna medición a
la foto (`ASOCIAR_MEDICION_IMAGEN=false`). Cuando se activa, se toma la **última**
medición sin comprobar cuánto tiempo tiene.

## 4. Inconsistencias en el documento de tesis

1. **Base de datos.** El marco conceptual (§2.2) describe PostgreSQL. La implementación
   real es **MariaDB 10.11** (driver `mysql2`, migraciones para phpMyAdmin, base
   `danieltesis_pame`). La Figura 8 muestra el esquema `pame_uvaaaa`. Conviene sustituir
   PostgreSQL por MariaDB/MySQL.
2. **Clases.** Coexisten `sano/pudricion_leve/pudricion_alta` (§2.9),
   `Sano/Pudricion leve/Pudricion Alta` (modelos), `Sana/Con deterioro/Podrida` (BD y
   RF-07) y «signos de deterioro» (casos de uso). Conviene presentar una tabla única de
   equivalencias, como `CLASE_A_BD` en `config.py`.
3. **Dataset.** §2.9 documenta 127 fotos (44/45/38) aumentadas con `ImageDataGenerator`
   ×5 (762). El dataset real tiene 1218 fotos del 21 y 22/10/2026. El Excel aumentado
   (PIL, hasta 4000 por clase) es otra versión, y `corregido_v2` (×3) es una tercera.
   Son **etapas distintas**. La tesis debe contar esta evolución y dejar claro que las
   métricas actuales corresponden a las 1218 fotos.
4. **Hardware.** §2.8.2 dice que el NodeMCU envía por Wi-Fi. El firmware del repo
   (`nodemcu_dht11.ino`) imprime por puerto **serie** cada 2 s, y el registro del
   dataset se hizo por USB. No hay firmware Wi-Fi del NodeMCU en el repo. Hay que
   indicar qué versión se usó en cada etapa.
5. **Figura 2.** No incluye sensores, NodeMCU, ESP32-CAM, backend ni FastAPI, aunque
   §2.13 los describe. La Figura 5 («riesgo») muestra una clasificación solo con la
   imagen. Ver diagramas propuestos en `INTEGRACION_Y_TRAZABILIDAD.md`.
6. **Diseño «no experimental» frente a entrenamiento.** Es coherente si se aclara que
   no se manipulan las condiciones de las uvas. La comparación de modelos sí es un
   diseño comparativo controlado (mismas particiones).
7. **§1.4 y §1.7.** Hablan de «predicción del riesgo de pudrición a partir de datos
   ambientales». Con los datos actuales solo se puede **clasificar el estado visual
   presente**. No hay seguimiento temporal de racimos ni etiquetas futuras (ver
   protocolo §5).

## 5. Datos adicionales imprescindibles

1. **Sesiones nuevas con las tres clases intercaladas** en cada sesión (no una clase
   por tarde). Mínimo 3 sesiones por clase para entrenar, más sesiones externas
   reservadas. Protocolo en `PROTOCOLO_EXPERIMENTAL.md` §2.
2. **Un identificador de racimo y de lote** por foto, y una etiqueta asignada por
   personal de control de calidad de PIAGPRA, con criterio escrito.
3. Variación real de iluminación, distancia y orientación **dentro de cada clase**.
4. Un sensor ambiental con resolución útil (SHT31/SHT40: ±0,2 °C, ±2 % HR) o el
   DHT11 calibrado. Hacen falta condiciones ambientales distintas, no solo 67-72 % HR.
5. Para el riesgo **futuro**: seguir los mismos racimos durante varios días, con su
   historial ambiental y la fecha en que aparece el deterioro.
6. Completar `01_auditoria/PLANTILLA_anotacion_racimos_QC.csv` (34 escenas) con el
   `bunch_id` y la etiqueta revisada. Esto **no resuelve** la confusión con la hora,
   pero permite documentarla.
