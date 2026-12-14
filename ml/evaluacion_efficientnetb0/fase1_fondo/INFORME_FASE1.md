# Fase 1: diagnóstico de la dependencia del fondo (modelo original)

- **Fecha:** 2026-12-10.
- **Modelo:** `modelo_ganador.keras`, solo lectura (SHA-256 `06add122…`, verificado antes y después).
- **Sin tocar:** no se entrenó nada; no se modificaron Render, FastAPI, MariaDB ni las fotos originales.
- **Inferencia:** todas las predicciones usan el flujo de producción (GrabCut 640 con semilla fija + TTA 0,75/0,25), salvo cuando se indica "entrada directa".
- **Clase siempre visible:** en todas las tablas y paneles aparecen la clase predicha y sus **tres probabilidades**.

---

## 1. Conclusión

En el dataset v3, **el modelo original clasifica sobre todo por el fondo de cada sesión, no por el estado de las uvas**.

| Evidencia | Resultado |
|---|---|
| Uvas **retiradas** por inpainting (solo queda el fondo) | Pudrición alta se sigue prediciendo en el **96 %** y leve en el **98 %** |
| Uvas de Pudrición alta sobre el fondo de la sesión **leve** | **100 %** "leve" |
| Uvas de leve sobre el fondo de la sesión **Alta** | 64 % "Alta" |
| Mismo racimo con 8 fondos distintos | Mantiene la clase solo en el **2 %** de las fotos |
| Clasificador de color que ve **solo el fondo** | Exactitud balanceada **0,925** (azar con permutación: 0,32) |
| Atribución Grad-CAM dentro del racimo (v3) | Mediana **13 %**; oclusión **21 %** |
| Fotos externas (otros fondos y cámaras; etiquetas provisionales) | Accuracy **0,34**: el modelo **no generaliza** |

**Resultado frente a los criterios de aceptación** propuestos en el plan (para el modelo nuevo):

| Criterio | Umbral | Modelo original |
|---|---|---|
| A4. Consistencia ante cambio de fondo | ≥ 90 % | 2 % |
| A5. Sigue al fondo donante | ≤ 5 % | 63–67 % |
| A6. Confianza con solo fondo | ≤ 0,50 | 0,84 |
| A7. Atribución en el racimo | ≥ 70 % | 13–21 % |

Esta es la **línea base** contra la que se comparará cualquier modelo mejorado.

---

## 2. Datos y máscara del racimo

- **Holdout v3:** 150 fotos (50 por clase), repartidas entre los grupos de `test` y `reserva_manual`. Ninguna se usó para entrenar.
- **Externas:** 65 fotos con uvas y etiqueta **provisional**:

| Clase | Fotos |
|---|---|
| Sano | 38 |
| Pudrición alta | 21 |
| Pudrición leve | 6 |

  Se excluyó `resultado_gradcam.png`: estaba etiquetada como "Pudrición alta", pero es una **captura de pantalla de un mapa Grad-CAM**, no una foto. Hay que quitarla del conjunto externo.

- **Máscara "solo racimo" (aproximada):** GrabCut a 320 px, refinado con una semilla de color de baya; se cierran los huecos para conservar las manchas y el raquis interiores.
  - Se revisó visualmente con las hojas de contacto (`hojas_contacto/REFINADA_*.png`).
  - **Limitaciones:**
    - en algunas fotos muy oscuras de "leve" deja fuera bayas en sombra;
    - 26 fotos v3 no se pudieron refinar y se excluyeron;
    - en las externas no se refina, porque la máscara de producción ya era buena allí.
  - **No sustituye** a las máscaras anotadas a mano de la Fase 2.

- **Máscara de producción frente a racimo:** en el v3, la máscara de producción tiene una mediana del **65 % (Alta), 71 % (leve) y 42 % (Sano)** de su área **fuera del racimo**: madera, objetos claros, papel o reflejos. En las externas, solo el 1–5 %.

---

## 3. Resultados de las pruebas (holdout v3, 150 fotos)

| Prueba | Accuracy | Igual que en producción | Predicciones (Alta / leve / Sano) | Lectura |
|---|---|---|---|---|
| **N0** Producción | 0,813 | — | 34 / 66 / 50 | Referencia. Recall de Alta 0,66 |
| **N1** Solo racimo, fondo gris (formato del entrenamiento) | **0,453** | 57 % | 1 / 131 / 18 | **Alta 0/50**; Sano 18/50 |
| N1 Fondo negro | 0,320 | 42 % | 1 / 122 / 27 | |
| N1 Fondo blanco | 0,393 | 39 % | 1 / 73 / 76 | |
| N1 Fondo desenfocado de la propia foto | 0,333 | 44 % | 0 / **150** / 0 | Todo "leve", con confianza 0,93 |
| N1p Foto con fondo gris, pasada por producción | 0,447 | 56 % | 1 / 132 / 17 | Igual que N1 |
| **N2a** Solo fondo (uvas borradas) | **0,713** | 64 % | 53 / 86 / 11 | **Sin uvas acierta Alta 48/50 y leve 49/50** |
| **N2b** Racimo tapado en gris | 0,660 | 63 % | 53 / 89 / 8 | Alta 43/50 sin ver las uvas |
| **S1** Uvas sobre el fondo de otra clase (donante 1) | 0,147 | 29 % | 51 / 93 / 6 | **Sigue al donante: 67 %** |
| S1 Donante 2 | 0,160 | 24 % | 7 / 77 / 66 | **Sigue al donante: 63 %** |
| S1 Control: fondo de **otra foto de la misma clase** | **0,920** | 77 % | 49 / 60 / 41 | Con el fondo "correcto" vuelve a acertar |
| S2 Fondos externos 1–4 (escenas ESP32 sin uvas) | 0,35–0,54 | 43–60 % | mayoría "leve" | |
| S2 Fondo verde liso | 0,367 | 48 % | 1 / 144 / 5 | |
| **Consistencia de clase con los 8 fondos** | | **2 %** | | |

**Seguimiento del fondo donante por clase:**
- Racimos sobre fondo de la sesión **leve**: **100 %** "leve".
- Sobre fondo de **Alta**: 51 % "Alta".
- Sobre fondo de **Sano**: 55 % "Sano".

**Patrones observados:**
1. **"Pudrición alta" = fondo de la sesión Alta.** Sin la madera de esa sesión, el modelo no predice Alta nunca (0 de 50). Con la madera y sin uvas, la predice el 96 % de las veces.
2. **"Pudrición leve" funciona como clase por defecto.** Ante fondos grises, lisos, desenfocados o desconocidos, el modelo responde "leve", a menudo con confianza alta.
3. **"Sano" depende en parte de las uvas.** Es la clase con más atribución dentro del racimo (47 %) y la que más resiste el cambio de fondo. Aun así, sin el fondo oscuro de su sesión cae al 36 %.

## 4. Fotos externas (65, etiquetas provisionales)

| | Producción | Solo racimo, fondo gris |
|---|---|---|
| Accuracy | **0,339** | 0,400 |
| Sano → leve | 26 de 38 | — |
| Alta → leve | 13 de 21 | — |

- La consistencia ante los 8 fondos es del 60–65 %, mayor que en el v3, porque la máscara de producción ya aísla bien el racimo en estas fotos.
- Aun así el modelo **falla**: no aprendió rasgos de pudrición que sirvan fuera de las tres sesiones del v3.
- En los casos con pudrición evidente (por ejemplo, `imagen-1786234284374`, con bayas marrones y colapsadas) sí predice Alta y se mantiene con casi todos los fondos. Es la excepción.

## 5. Atribución (mediana del % dentro del racimo)

| Conjunto | Grad-CAM, producción | Oclusión, producción | Grad-CAM, fondo dentro de la máscara de producción | Oclusión, solo racimo en gris |
|---|---|---|---|---|
| v3 Alta | 11 % | 6 % | **66 %** | 64 % |
| v3 leve | 9 % | 12 % | 47 % | 80 % |
| v3 Sano | 47 % | 55 % | 36 % | 77 % |
| Externas (todas) | 47 % | 76 % | 0 % | 77 % |

- **En producción con fotos v3:** lo que más influye en la salida es la **madera u objetos incluidos por GrabCut**, no las uvas.
- **Con fondo gris:** la oclusión se concentra en las uvas (64–80 %). Pero entonces el modelo da "leve" casi siempre, así que **mira las uvas sin saber clasificarlas**.

Grad-CAM y oclusión son diagnósticos; no prueban que el modelo reconozca lesiones.

## 6. Atajos a nivel de color (las 1192 fotos v3 con máscara refinada)

| Información usada | Exactitud balanceada (CV por grupo) | Permutación (azar) |
|---|---|---|
| **Solo píxeles del fondo** | **0,925** (Alta 415/416) | 0,32 (p95 0,44) |
| Solo píxeles del racimo | 0,842 | 0,37 (p95 0,50) |

- Con el color del fondo basta para separar las clases.
- **El color del racimo también separa las clases** (0,84), pero sobre todo por la **iluminación de cada sesión**: el brillo medio del racimo es 0,44 en Alta, 0,34 en leve y 0,20 en Sano. No por lesiones.
- **Consecuencia:** aunque se aísle el racimo perfectamente, **la iluminación sigue identificando la sesión**.

## 7. Observación visual sobre las etiquetas del v3 (requiere verificación experta)

- **Lo observado:** en las fotos revisadas a resolución completa, la sesión **"Pudrición alta"** muestra un racimo de uvas verdes y turgentes. Solo tiene **pequeñas manchas marrones** en algunas bayas (por ejemplo, `uva_2026-10-22_04-14-22`). Parece el **mismo racimo fijo** durante las 3,5 h de captura.
- **Contraste:** las fotos externas etiquetadas "Pudrición alta" muestran bayas marrones, colapsadas o con hongo.
- **Lectura:** si las manchas pequeñas son el signo, a 224×224 ocupan 1–3 píxeles, y el modelo apenas puede aprenderlas con un solo racimo. **Esto lo debe confirmar una persona experta**; no es un juicio agronómico.

## 8. Implicaciones para las fases siguientes

1. **Reentrenar solo con el v3 no puede producir un modelo independiente del fondo,** aunque se cambien los fondos por aumento de datos.
   - Clase = sesión = iluminación = (probablemente) un solo racimo por clase.
   - El aumento de fondos quitaría la madera, pero el modelo aprendería el brillo y el tono de cada sesión.
   - Un fine-tuning con el v3 solo serviría como **demostración metodológica**, no como modelo para producción.
2. **Nuevas capturas (protocolo v4):** son la condición necesaria. Las tres clases en cada sesión, con la misma luz y los mismos fondos, y varios racimos físicos por clase.
3. **Revisión experta de las etiquetas:** confirmar si la sesión v3 "Pudrición alta" muestra signos visibles de pudrición alta según la definición operacional (`protocolo_dataset_v4/03_definicion_operacional_clases_PROPUESTA.md`).
4. **Fase 2:** las máscaras anotadas a mano siguen siendo necesarias. La máscara aproximada de esta fase sirve para el diagnóstico, no como verdad de referencia.
5. **Producción:** el modelo publicado debe seguir mostrándose como **prototipo con revisión manual**. En fotos externas acierta el 34 %.

## 9. Archivos

| Archivo / carpeta | Contenido |
|---|---|
| `tabla_pruebas_fondo.csv` | 215 fotos × 16 variantes: clase predicha, confianza y 3 probabilidades |
| `metricas_fase1.json` | Todas las métricas por fuente, clase, prueba, atribución y errores |
| `atribucion.csv` | Grad-CAM y oclusión dentro del racimo y del fondo, por foto |
| `atajos_fondo_vs_racimo.json` | Clasificador de solo fondo frente a solo racimo |
| `paneles/` | 33 paneles: original, racimo aislado, entrada exacta de producción, solo racimo, Grad-CAM, oclusión y las 16 variantes de fondo con sus 3 probabilidades |
| `hojas_contacto/` | Verificación visual de las máscaras de producción y de las máscaras solo-racimo (original y refinada) |
| `mascaras/`, `indice_mascaras.csv` | Máscaras por foto (producción, racimo, racimo refinado) |
| `scripts/` | Código usado (reproducible) |
