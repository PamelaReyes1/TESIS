# 06_tesis: material final de E3_P2

| Archivo | Contenido |
|---|---|
| `CAPITULO_EXPERIMENTAL_E3_P2.md` | Texto base del capítulo experimental: resultados, limitaciones y conclusiones |
| `verificacion_modelo_final.json` | Archivos, huellas y recarga del modelo |
| `auditoria_procedencia.json` | Procedencia de las 1217 fotos y contaminación entre pliegues |
| `comparacion_antiguo_nuevo.json` | EfficientNetB0 frente a E3_P2 con las mismas 70 fotos (exploratorio) |
| `tablas/` | CSV de rendimiento por clase, matrices, pruebas controladas, errores, fotos de la ESP32 y comparación |
| `figuras/fig1…fig5` | Matrices de confusión, calibración, experimentos P2, comparación con el antiguo y las 16 fotos de la ESP32 |
| `figuras/pares_casi_identicos_entre_pliegues.jpg` | Revisión visual de la posible contaminación |

## Reproducir (WSL, desde `ml/modelo_e3_p2`)

Ninguno de estos scripts entrena modelos.

```
python3 scripts/verificar_modelo_final.py          # recarga y huellas
python3 scripts/auditoria_procedencia.py           # procedencia y contaminación
python3 scripts/hoja_pares_entre_pliegues.py       # figura de pares entre pliegues
python3 scripts/comparar_antiguo_nuevo.py          # registra un acceso al conjunto externo
python3 scripts/figuras_tesis.py                   # tablas y figuras
python3 scripts/herramienta_prueba.py              # herramienta visual: http://127.0.0.1:8765
```

## Nota sobre esta versión publicada

No se incluyen `fig5_esp32_16_fotos_E3_P2.jpg` ni `pares_casi_identicos_entre_pliegues.jpg` porque contienen fotografías
originales, que no son públicas. Sus datos sí están: `tablas/esp32_16_fotos_E3_P2.csv` y `auditoria_procedencia.json`.
Para repetir estos scripts hacen falta los datos privados (ver `../README.md`).
