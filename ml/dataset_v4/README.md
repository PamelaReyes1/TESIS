# dataset_v4

Registro de capturas, plan de sesión intercalado y auditoría previa al entrenamiento del dataset v4 (Tesis Pamela).
Protocolo completo y cuadernos: `Pamela Tesis/protocolo_dataset_v4/`.

| Módulo | Uso |
|---|---|
| `esquema.py` | Columnas, valores admitidos y validación de los registros |
| `registro.py` | `RegistroV4` (sesiones, racimos, fotos con SHA-256, mediciones sincronizadas, verificación QC) y `planificar_sesion` |
| `auditoria_v4.py` | `AuditoriaV4` (distribución, racimos y sesiones, duplicados, asociaciones, ambiente, etiquetas, atajos, independencia) y `proponer_particion` |
| `captura_guiada.py` | Captura guiada por la LAN (`GET /capture` de la ESP32-CAM) según el plan, con bitácora reanudable; `RegistroV4.importar_desde_log` la registra |
| `crear_cuadernos.py` | Genera los cuadernos `01_etiquetado_318_fotos_externas.ipynb` y `02_registro_y_auditoria_dataset_v4.ipynb` |

No entrena modelos ni llama al servicio de IA. El dictamen de auditoría nunca autoriza el entrenamiento por sí solo.
