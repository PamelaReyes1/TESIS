# Integración multimodal propuesta y trazabilidad con la tesis

> Estado: **diseño**. Todavía no se ha modificado el backend, FastAPI ni el frontend.
> No conviene desplegar un modelo multimodal mientras su aporte no se valide con
> sesiones nuevas (ver `DIAGNOSTICO_TECNICO.md`). El único cambio urgente es el parche
> de determinismo de GrabCut (§1.1).

## 1. Cambios por componente

### 1.1 FastAPI (`servicio-ia-uvas/app/preprocessing.py`)
* **Urgente:** añadir `cv2.setRNGSeed(12345)` justo antes de `cv2.grabCut(...)`. Hoy la
  misma foto da tensores distintos en cada llamada; eso también hace inestables la TTA
  y la «comparación sin GrabCut».
* Endpoint nuevo `POST /api/v2/predict` (se mantiene `v1`):
  `multipart/form-data` con `file`, `temperatura_c`, `humedad_pct`,
  `measurement_id`, `measurement_timestamp` y `capture_timestamp`, todos opcionales
  menos `file`.
* Política ante datos ambientales ausentes o no válidos: **no se simulan valores**. Se
  usa el modelo visual de respaldo, validado con la misma partición, y la respuesta
  indica `modalidad_utilizada: "visual"` con el motivo `contexto_ambiental_no_disponible`.

### 1.2 Contrato de respuesta v2

```json
{
  "modelo": "EfficientNetB0_multimodal", "version_modelo": "v3.0.0+<sha12 del .keras>",
  "modalidad_utilizada": "multimodal | visual",
  "clase_propuesta": "Sano", "probabilidades_pct": {"Pudricion Alta": 1.2, "Pudricion leve": 8.1, "Sano": 90.7},
  "confianza_pct": 90.7, "margen_pct": 82.6,
  "estado_decision": "aceptada | revision_manual",
  "motivos_revision": ["confianza_bajo_umbral_validado", "medicion_antigua"],
  "ambiente": {"temperatura_c": 24.1, "humedad_pct": 81.0, "measurement_id": 5123,
               "measurement_timestamp": "2026-12-03T10:15:02-05:00", "antiguedad_s": 4.2,
               "estado_medicion": "valida | antigua | ausente | fuera_de_rango"},
  "riesgo_ambiental": {"nivel": null, "metodo": "no_validado"},
  "advertencia": "Estado visual actual; la confianza no es una probabilidad de pudrición futura"
}
```

`inferenceClient.js/validarRespuestaIA` acepta campos adicionales: es compatible.

### 1.3 Node.js (`telemetria-iot`)
* `guardarDiagnostico`: en lugar de «la última medición», se busca la medición del
  mismo sensor con `fecha_hora <= captura` y antigüedad ≤ 60 s
  (`ORDER BY fecha_hora DESC LIMIT 1` con un `WHERE` temporal). Si no hay, se envía sin
  ambiente.
* **Fotos subidas por el usuario** (`/imagenes-subir`): no se les asocia la medición
  actual, porque la foto puede ser antigua. Van con `modalidad=visual`, salvo que el
  usuario indique una medición verificable.
* Fotos de la ESP32-CAM: la hora de captura es la de recepción en el servidor y se
  asocia la lectura más reciente previa.

### 1.4 MariaDB (migración no destructiva propuesta)
```sql
ALTER TABLE analisis_imagen
  ADD COLUMN IF NOT EXISTS modalidad ENUM('visual','multimodal') NULL,
  ADD COLUMN IF NOT EXISTS version_modelo VARCHAR(80) NULL,
  ADD COLUMN IF NOT EXISTS id_medicion_usada BIGINT NULL,
  ADD COLUMN IF NOT EXISTS antiguedad_medicion_s DECIMAL(8,2) NULL;
ALTER TABLE imagenes
  ADD COLUMN IF NOT EXISTS bunch_id VARCHAR(40) NULL,
  ADD COLUMN IF NOT EXISTS lote_id VARCHAR(40) NULL,
  ADD COLUMN IF NOT EXISTS etiqueta_qc ENUM('Sana','Con deterioro','Podrida') NULL;
```

## 2. Diagramas actualizados (Mermaid, editables)

### Figura 2 propuesta: arquitectura
```mermaid
flowchart LR
  DHT[DHT11 / SHT31] --> NODE[NodeMCU ESP8266]
  NODE -- "HTTPS POST /mediciones (X-Device-Key)" --> API[Backend Node.js]
  CAM[ESP32-CAM OV2640] -- "GET /esp32/orden-pendiente" --> API
  CAM -- "POST /imagenes-directa (JPEG)" --> API
  USR[Usuario Ionic/Angular] -- "Tomar foto / Subir imagen / Historial" --> API
  API <--> DB[(MariaDB: mediciones, imagenes, analisis_imagen, ordenes_captura_esp32)]
  API -- "imagen + T/H + id_medicion + timestamps" --> IA[FastAPI: preprocesamiento + modelo .keras]
  IA -- "clase, probabilidades, modalidad, revisión" --> API
  API --> USR
```

### Figura 5 propuesta: análisis
```mermaid
sequenceDiagram
  participant U as Usuario
  participant B as Backend
  participant D as MariaDB
  participant F as FastAPI
  U->>B: Tomar foto (ESP32) o subir imagen
  B->>D: Medición del sensor con fecha <= captura y antigüedad <= 60 s
  alt Medición válida (solo captura en vivo)
    B->>F: imagen + T + H + id_medicion
    F-->>B: resultado multimodal
  else Sin medición válida o foto subida
    B->>F: imagen
    F-->>B: resultado visual (motivo: contexto ambiental no disponible)
  end
  B->>D: imagenes + analisis_imagen (modalidad, versión, id_medicion_usada)
  B-->>U: clase o "Revisión manual", con motivos y ambiente usado
```

## 3. Matriz de trazabilidad

| Objetivo / requisito | Componente | Archivo | Evidencia | Estado | Cambio necesario | Prueba |
|---|---|---|---|---|---|---|
| OE1 Arquitectura IoT | NodeMCU + DHT11, ESP32-CAM, backend | `nodemcu_dht11.ino`, `firmware/ESP32CAM_Remota`, `server.js` | Rutas `/mediciones`, `/imagenes-directa`, cola de capturas, pruebas `tests/*.test.js` | Parcial: el firmware del NodeMCU en el repo es serie, no Wi-Fi | Versionar el firmware Wi-Fi real; reloj NTP | Prueba de punta a punta con sello temporal |
| OE2 Dataset integrado | Auditoría + manifiesto | `ml/uvas_ml/auditoria.py`, `manifiesto.py` | `manifiesto_multimodal.csv` (1217/1218 con T/H) | Construido; **no apto para generalizar** (una sesión por clase) | Nuevas sesiones con `bunch_id` (protocolo §2) | `particiones --modo por_sesion` debe pasar |
| OE3 Comparar modelos | 6 configuraciones + línea base ambiental | `entrenamiento.py`, `evaluacion.py` | Prueba de humo correcta (6/6); reanudación probada | Implementado | Ejecutar con la partición válida | `comparar` → `seleccion_modelo.json` |
| OE4 Plataforma web | Ionic `home.page` | `telemetria-app/src/app` | Historial, mediciones, captura remota | Parcial: sin login (RF-01/02) ni alertas persistentes (RF-09) | Login con la tabla `usuarios`; tabla `alertas` | Pruebas de UI y de API |
| OE5 Validación en planta | Test externo y ESP32 | `test-final` | — | Pendiente | Sesiones externas en PIAGPRA | Métricas con IC por grupos |
| RF-07 Clasificación | FastAPI | `servicio-ia-uvas/app/inference.py` | Modelo con n_test = 12 | Débil | Parche de GrabCut; modelo nuevo validado | `tests/prueba_equivalencia_fastapi.py` |
| RF-09 Alertas | `calcularRiesgo` | `server.js` | Umbrales sin fuente | Débil | Citar la fuente o marcar como provisionales; persistir en `alertas` | Casos límite T/H |
| RNF-02 Seguridad | Clave de dispositivo, CORS | `server.js` | `iotDeviceAuth.test.js` | Dispositivos sí; usuarios no | Autenticación de usuarios | — |
| RNF-08 Rendimiento | GrabCut + TTA en CPU | FastAPI | GrabCut tarda 3-7 s por foto en CPU (medido) | Revisar | Evaluar `segmentacion=ninguna` si no aporta | Latencia p95 |
