# 15_etiquetado_externo: instrucciones

Esta carpeta prepara una **evaluación externa real** con 318 fotos: 296 de la plataforma (grupo B) y 22 pruebas históricas (grupo C). Las 19 fotos del grupo D se excluyen porque son casi idénticas a la sesión de Pudrición Alta.

## Archivos

| Archivo | Contenido |
|---|---|
| `manifiesto_externo_ampliado.csv` | Hashes, fecha de captura (tomada del nombre), coincidencias en la BD, estado ambiental, duplicados, grupo de racimo provisional y secuencia temporal |
| `metadatos_bd/*.csv` | Exportación de MariaDB en solo lectura (`imagenes` sin el blob, `mediciones`, `analisis_imagen`, `ordenes_captura_esp32`, `sensores`) |
| `informe_duplicados_pares.csv`, `informe_duplicados_resumen.json` | Duplicados exactos, casi idénticos y parecidos |
| `catalogo_externo.html` | Catálogo por grupo y racimo provisional **sin predicciones**; se abre con doble clic |
| `etiquetas_externas.csv` | Archivo de trabajo del etiquetador (se guarda solo) |
| `PLANTILLA_etiquetas_externas.csv` | Copia vacía de referencia |
| `historial_etiquetado.jsonl` | Auditoría de cada etiqueta y de cada corrección |
| `sesgo_alta/` | Análisis del sesgo hacia Alta: distribuciones, correlaciones, Grad-CAM y oclusión |
| `evaluacion/` | Métricas después del etiquetado |

## Metadatos ambientales: resultado

La BD solo tiene mediciones desde el 20/11/2026. Las fotos de la plataforma son de julio y agosto de 2026. Las 4 fotos con `id_medicion` en la BD se subieron de nuevo 105 a 125 días después de la captura: su medición corresponde al momento de la subida, no al de la foto. Por eso **ninguna foto externa tiene T/H reales**. El multimodal solo puede evaluarse con T/H imputadas, que se informan como escenario hipotético.

## 1. Etiquetar (Jupyter en WSL)

```python
import sys; sys.path.insert(0, "/mnt/c/Users/ASUS/Desktop/tesisPamela-github/ml")
from validacion.etiquetador import Etiquetador
Etiquetador(evaluador="Nombre del evaluador").mostrar()          # todas las fotos
# Etiquetador(evaluador="...", solo_grupo="C").mostrar()         # solo las históricas
```

- Botones: Sano, Pudrición leve, Pudrición alta, Dudoso, No contiene uvas, Calidad insuficiente.
- Marque **verificada_QC** solo cuando la clase la confirme control de calidad con el criterio de PIAGPRA. Si no, deje la etiqueta como **provisional**.
- Escriba `bunch_id` si sabe qué racimo físico es; dos fotos del mismo racimo deben compartirlo. El grupo provisional es solo una sugerencia.
- Se guarda después de cada clic y, al reabrir, continúa en la primera foto sin etiqueta.
- La herramienta **no muestra** las predicciones de los modelos.

## 2. Evaluar (solo después de etiquetar)

```python
from validacion.evaluacion_externa import evaluar_etiquetadas
r = evaluar_etiquetadas(solo_verificadas=True)      # métricas solo con etiquetas QC
r2 = evaluar_etiquetadas(solo_verificadas=False)    # incluye provisionales, se reportan como tales
```

Los grupos B y C se reportan por separado. Las métricas se calculan por foto y por racimo, con intervalos de confianza remuestreando racimos. También se desglosan por dispositivo e iluminación y se compara visual frente a multimodal (este último con T/H imputadas).
