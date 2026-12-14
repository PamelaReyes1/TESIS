# Guía de demostración: ESP32-CAM → E3_P2 (local) + contexto del DHT11

- **Verificado el:** 11/12/2026, entre 11:40 y 11:50 (hora de Ecuador).
- **Qué no se tocó:** el firmware, Render, FastAPI, MariaDB y las variables de entorno.
- **Cómo se consultó el sistema publicado:** solo con lecturas: `GET /health`, `GET /mediciones` y `GET /imagenes`.

> **Actualización del 13/12/2026** (comprobada con lecturas de la API)
> - **Desfase horario verificado:** el reloj de MariaDB va **1 hora adelantado** respecto a UTC (tres lecturas con el NodeMCU enviando: 3602, 3581 y 3590 s).
> - **El NodeMCU y la ESP32-CAM están en otra red** y envían por Internet. La captura local (`/capture`) solo sirve si el PC está en la misma red que la cámara.
> - La tabla siguiente describe lo observado el 11/12 y se conserva como registro de ese día.

## 1. Estado real de los componentes

| Componente | Estado verificado | Evidencia |
|---|---|---|
| Backend Node en Render (`api-tesis-pamela`) | ✅ Responde | `GET /health` → 200 (`diagnosticos_mysql_sin_sensor_v2`) |
| FastAPI en Render (`servicio-ia-uvas`, EfficientNetB0 antiguo) | ✅ Responde | `GET /health` → 200 `model_loaded: true`. Arranque en frío de 78 s |
| Frontend Ionic (`tesis-pamela`) | ✅ Sirve la aplicación | `GET /` → 200 |
| MariaDB (lectura a través del backend) | ✅ | Ver las filas siguientes |
| NodeMCU + DHT11 → `POST /mediciones` | ⚠️ Envió hoy, pero **ahora no** | Última serie: 9 lecturas cada 30 s, de 15:30:40 a 15:34:39 (hora de la base de datos). Antes había un hueco del 30/11 al 11/12 |
| Calidad del DHT11 | ⚠️ | Las 50 últimas lecturas tienen la humedad > 90 %, fuera del rango del DHT11 (20–90 %). Hay 2 lecturas con humedad 0 y una con temperatura 0,3 °C: probables fallos de lectura que el backend aceptó |
| Firmware del NodeMCU **en el repositorio** | ❗ No coincide con lo que funciona | `nodemcu_dht11/nodemcu_dht11.ino` solo imprime `DATOS:t,h` por el puerto serie y no envía nada por HTTP. El programa que publica en `/mediciones` no está en el repositorio, así que hay que localizarlo para la tesis |
| ESP32-CAM (firmware `firmware/ESP32CAM_Remota`) | ⚠️ No accesible ahora | `esp32cam.local` no resuelve y en la red local solo responde el router; no hay ningún adaptador USB-serie conectado. Hoy hizo una captura en producción (imagen 35, 15:33:33 hora de la BD) |
| Asociación foto ↔ medición en producción | ❌ Asocia datos antiguos | Está **activada** (`ASOCIAR_MEDICION_IMAGEN=true`). 16 fotos del 10/12 (ids 19–34) llevan la medición 10573, tomada unas 239 h (≈ 10 días) antes. Solo la imagen 35 queda dentro de ±60 s (−24 s). Detalle en `auditoria_asociacion_ambiental.csv` |
| Diagnóstico en producción | ⚠️ | 18 de 35 fotos muestran «Revision manual» **en lugar de** la clase (la clase solo queda en `clase_propuesta`). Sigue siendo el EfficientNetB0 antiguo |
| **E3_P2 local: herramienta visual** | ✅ Funciona | Probada en el navegador con 3 fotos reales (la captura no se publica porque contiene fotografías) |
| **E3_P2 local: flujo de captura y clasificación** | ✅ Con fotos de archivo / ⏳ en vivo | 2 fotos ESP32 reales clasificadas y registradas. El paso de captura en vivo falta por probar porque la cámara no está accesible |

**Resultados de la herramienta visual** (clase siempre visible, tres probabilidades, original, entrada exacta, Grad-CAM y tiempos):

| Foto | Predicción | Probabilidades (A / L / S) | Máscara | Modelo |
|---|---|---|---|---|
| Dataset, Alta (vista en el entrenamiento: solo comprueba el funcionamiento) | Pudrición alta 99,3 % | 0,993 / 0,002 / 0,005 | 824 ms | 85 ms |
| Dataset, Sano (ídem) | Sano 94,0 % | 0,034 / 0,026 / 0,940 | 551 ms | 88 ms |
| ESP32 320×240, Alta (externa) | Pudrición alta 88,2 % | 0,882 / 0,043 / 0,075 | 544 ms | 890 ms* |
| ESP32 320×240, Sano (externa; flujo de captura) | **Pudrición alta 96,8 %** (error) | 0,968 / 0,012 / 0,020 | 753 ms | 67 ms |

\* Fue la primera inferencia, que incluye el calentamiento. Ya añadí una inferencia de calentamiento al arrancar, así que el tiempo mostrado es el de régimen (≈ 70–90 ms).

**Sobre los resultados:**
- En la tabla, la foto externa de "alta" da 88,2 % y en la evaluación externa daba 86,6 %. La diferencia se debe a que la evaluación usó la caché reducida a 256 px y la herramienta parte del JPEG original.
- **Nunca aparece «Revisión manual».** La confianza < 60 % solo añade el aviso «confianza baja: revisar» junto a la clase.

## 2. Flujo cámara → clasificación (local, sin Render)

```
ESP32-CAM (ESP32CAM_Remota.ino)        PC (WSL)
  GET /capture  ──── JPEG por la LAN ──► capturar_y_clasificar.py
  (no sube nada a la nube)               ├─ guarda el JPEG original + SHA-256
                                         ├─ E3_P2: máscara → recorte → clase + 3 prob. + Grad-CAM
                                         ├─ GET /mediciones (solo lectura) → medición en ±60 s (si el desfase está verificado)
                                         └─ fila en registro_pruebas.csv + panel PNG
```

**Lo que hay que saber del firmware** (revisado, sin modificarlo):
- **Ruta de captura local:** `GET /capture` existe solo en `firmware/ESP32CAM_Remota/ESP32CAM_Remota.ino`; el antiguo `esp32_cam/esp32_cam.ino` no la tiene. Como hoy hubo una captura remota (`/imagenes-directa`), lo más probable es que la placa lleve `ESP32CAM_Remota`. Para confirmarlo, el monitor serie a 115200 debe mostrar «Prueba local: http://esp32cam.local/capture».
- **Resolución:** `FRAMESIZE_VGA` (640 × 480) si hay PSRAM, o `QVGA` (320 × 240) si no la hay.
  - El modelo se entrenó con fotos de **640 × 480**.
  - Las fotos ESP32 externas eran de 320 × 240, lo que hace pensar que se tomaron sin PSRAM o con otro firmware.
  - **Comprueba la resolución en la primera captura** (el script la imprime).
- **Fotograma inicial posiblemente antiguo:** con `fb_count = 1` y `CAMERA_GRAB_WHEN_EMPTY`, el primer fotograma puede ser de antes de la petición. Por eso el script descarta uno (`--descartar 1`).
- **`.local` no resuelve en este PC.** Usa la IP que muestra el monitor serie, o la de la lista DHCP del router.
- **La cámara sigue consultando Render cada 10 s**, pero sin una orden no sube nada. `/capture` se atiende entre consultas: si tarda, el script espera hasta 15 s.

## 3. Temperatura y humedad junto a cada clasificación

**Reglas** (ya implementadas en el flujo local y propuestas para el backend):
1. **La clase y sus probabilidades salen solo de la imagen.** El ambiente se muestra como «Contexto ambiental (no interviene en la clase)».
2. **Asociación con marcas de tiempo verificadas:** se asocia la medición más cercana **dentro de ±60 s**. Si no hay ninguna, se indica «sin medición asociada»; **nunca** se usa la última lectura disponible.
   - **En el backend:** la foto y la medición llevan fechas del **mismo reloj** de MariaDB, así que comparar `imagenes.fecha_hora` con `mediciones.fecha_hora` es válido sin conocer el desfase. Así se auditó producción.
   - **En la demo local:** la hora de captura es la del PC (UTC, sincronizada con NTP) y la de la base de datos tiene un desfase **aún no verificado**. Por eso el script **no asocia nada** hasta ejecutar `--verificar-desfase` con el NodeMCU enviando.
     - Ese modo detecta la llegada de una medición nueva y calcula `fecha_bd − UTC real`, redondeado a horas, con un residuo menor de 5 min.
     - El resultado se guarda en `desfase_verificado.json`, como evidencia.
   - **Hoy no se pudo verificar el desfase** porque el NodeMCU no estaba enviando.
3. **Avisos de lectura fuera de rango:** humedad fuera de 20–90 %, temperatura fuera de 0–50 °C, humedad 0 o temperatura 0 (probable fallo de lectura). Los valores se muestran con su aviso; **no** se corrigen ni se interpretan como riesgo.

**Cambio propuesto para el backend** (no aplicado; necesita tu autorización y un despliegue):

```sql
-- en guardarDiagnostico, en lugar de "ORDER BY fecha_hora DESC LIMIT 1" sin ventana:
SELECT id_medicion, temperatura, humedad, fecha_hora
FROM mediciones
WHERE fecha_hora BETWEEN NOW() - INTERVAL 60 SECOND AND NOW()
ORDER BY fecha_hora DESC LIMIT 1;      -- si no hay fila: id_medicion = NULL ("sin medición")
```

Además, convendría que la API devolviera los avisos de rango del DHT11, calculados al leer (sin cambiar la base de datos), y que Ionic mostrara siempre `clase_propuesta`, con «revisión manual» como aviso adicional.

## 4. Demostración paso a paso

**Preparación (una vez):**
- WSL Ubuntu, con el entorno `python3` (TF 2.21, Keras 3.14).
- La carpeta de trabajo es `ml/modelo_e3_p2`, con el modelo `.keras` copiado en `03_experimentos/final/FINAL_E3_P2/`.

**Paso 1. Herramienta visual** (fotos guardadas; se puede hacer sin hardware):

```
cd ml/modelo_e3_p2
python3 scripts/herramienta_prueba.py
```

Abre `http://127.0.0.1:8765` en el navegador de Windows y pulsa «Elegir fotografías…».

**Resultado esperado:** en unos 1–2 s por foto aparece una tarjeta con la clase y su porcentaje, las tres barras, la imagen original, la entrada 224 × 224 y el Grad-CAM.

**Paso 2. Encender la ESP32-CAM y conocer su IP:** monitor serie a 115200, o la lista DHCP del router. Comprueba en el navegador `http://<IP>/` (debe mostrar «ESP32-CAM activa, esperando ordenes HTTPS») y `http://<IP>/capture` (debe mostrar una foto).

**Paso 3. Encender el NodeMCU y verificar el desfase horario de la base de datos** (una vez por sesión):

```
python3 scripts/capturar_y_clasificar.py --verificar-desfase
```

**Resultado esperado:** «Desfase verificado y guardado», con `desfase_horas` (por ejemplo, +1) y un residuo de pocos segundos. Si dice que no llegó ninguna medición nueva, el NodeMCU no está enviando.

**Paso 4. Captura y clasificación en vivo:** escribe la clase real **antes** de mirar la predicción.

```
python3 scripts/capturar_y_clasificar.py --camara http://<IP> --etiqueta "Sano" --nota "racimo 1, mesa, lámpara"
```

**Resultado esperado** (formato real del script; los valores de la segunda y tercera línea son ilustrativos):

```
2026-12-.. ..:..:.. | esp32cam http://<IP> | 640x480 | captura ~300-1500 ms
Clase predicha: Sano 83.7% | Pudricion Alta 7.9% | Pudricion leve 8.4% | Sano 83.7% | modelo ~70 ms, máscara ~550 ms
Ambiente: {'estado_ambiente': 'asociada', 'id_medicion': ..., 'temperatura': .., 'humedad': .., 'diferencia_s': .., 'avisos_sensor': 'humedad_fuera_de_rango_DHT11(93%>90%)'}
```

- La foto se guarda en `capturas/`, el panel en `paneles/` y la fila en `registro_pruebas.csv`.

**Qué resultados esperar con honestidad:**
- **Racimo suelto sobre la mesa de madera del dataset, con buena luz:** la validación interna dio 0,91 de F1, así que debería acertar la mayoría.
- **"Leve" con poca luz:** suele salir como "Sano".
- **Otras escenas** (caja, mano, viñedo): alrededor del 50 %.
- **Una confianza alta no garantiza el acierto.**

**Paso 5. Resumen de las pruebas:**

```
python3 scripts/resumen_pruebas.py --solo-camara
```

Muestra la matriz de confusión y los aciertos de todas las filas con etiqueta. Con menos de 30 fotos, el script indica que el resultado es solo descriptivo.

## 5. Cómo documentar las pruebas reales para la tesis

1. **Antes de empezar,** fija cuántas fotos tomarás por clase (por ejemplo, 10 de cada una) y en qué condiciones: mesa del dataset, la misma lámpara y la misma distancia.
2. **Escribe la clase real con `--etiqueta` antes de capturar.** Mejor si la asigna QC sin ver la predicción.
3. **No borres ni repitas capturas para conseguir aciertos:** todas las filas cuentan. Si una foto sale mal (borrosa, sin racimo), anótalo en `--nota` y déjala en el registro.
4. **Guarda una foto del montaje** (cámara, racimo, luz) de cada sesión en `evidencias/`.
5. **Informa en la tesis de:**
   - el número de fotos por clase;
   - la matriz de confusión de `resumen_pruebas.py`;
   - los tiempos;
   - los estados del contexto ambiental (asociada o sin medición, y los avisos del DHT11);
   - que es una **demostración funcional con una muestra pequeña**, no una validación del rendimiento.
6. **Conserva el registro sin editar:** `registro_pruebas.csv` guarda la huella SHA-256 de cada foto y del modelo.

## 6. Pendiente (requiere tu acción o autorización)

| Pendiente | Quién y cómo |
|---|---|
| Encender la ESP32-CAM y ejecutar los pasos 2–4 en vivo | Tú, con la placa en la misma red que el PC |
| Verificar el desfase horario de la base de datos | Tú, con el NodeMCU enviando (paso 3) |
| Localizar el firmware real del NodeMCU que envía a `/mediciones` | Tú: el del repositorio solo usa el puerto serie |
| Corregir la asociación en producción (ventana de ±60 s) y mostrar la clase junto a «revisión manual» | Cambio en el backend y en Ionic, con despliegue en Render: **solo con tu autorización** |
| Desactivar mientras tanto `ASOCIAR_MEDICION_IMAGEN` para no asociar datos antiguos | Variable de entorno en Render: **solo con tu autorización** |
| Sustituir el EfficientNetB0 de producción por E3_P2 | No recomendado sin más pruebas; es decisión tuya |
