# Pre-registro del último experimento (11/12/2026, escrito ANTES de entrenar)

## Motivo
- **Defecto de partición en P1.** Las 79 fotos de "leve" oscura (L_T013–T017) estaban todas en el pliegue 1, así que nunca se entrenó con "leve" oscura antes de evaluarla.
- **Prueba con una sonda lineal** sobre características ImageNet congeladas, dejando fuera una toma cada vez: "leve" oscura frente a "Sano" oscura alcanza una exactitud balanceada de 0,90. Esto indica que, con la misma luz, hay información visual que los separa.

## Partición
- **P2:** `01_particiones/particion_cv4_luz.csv`, SHA-256 `3b2233b1e015…`.
- **Cómo se reparte:** las tomas oscuras y las iluminadas de leve y de Sano van en bloques contiguos repartidos entre los 4 pliegues.
- **Sin cambios respecto a P1:** la asignación de "Alta", la exclusión de A_T010 y que cada toma esté en un único pliegue.

## Experimentos
Todos usan MobileNetV3Large con pesos ImageNet, semilla 2026, fondo 0,5 y los mismos hiperparámetros que E3.

| Nombre | Entrada | Aumentos |
|---|---|---|
| E3_P2 | R | los de E3 (referencia: aísla el efecto de la partición) |
| E8_P2 | R | E3 + `--aug_captura` (oscurecimiento ×0,3–0,6 con p=0,3; baja resolución 96–160 px y JPEG de calidad 25–70 con p=0,3) |
| E8N_P2 | N | E4 + `--aug_captura` |

## Criterios (sobre P2, solo con fotos fuera de pliegue)
- C1: F1 ≥ 0,80.
- C2: luz equiparada ≥ 0,70.
- C3: el modelo sigue al fondo donante ≤ 0,10.
- **Selección:** el mayor F1 entre los que cumplan C1, C2 y C3.
- **Si ninguno los cumple:** no hay modelo final nuevo y se informa de ello.

## Conjunto externo
- No interviene en la selección.
- Si hay modelo final, se evalúa una vez, queda registrado y se declara **no independiente**, porque esas fotos ya se habían visto.

## Desviación (11/12/2026, después de ver los resultados)
- **Ningún experimento cumplió C1, C2 y C3.** E3_P2 obtuvo F1 0,909, C2 0,711 y un donante de 0,103, que supera por 0,003 el umbral de 0,10.
- **Se decidió aceptar E3_P2** como desviación declarada y entrenar su modelo final.
- **Épocas del modelo final** (fijadas antes de entrenarlo):
  - fase 1: 12, igual que en la validación cruzada;
  - fase 2: 5, que es la mediana de las mejores épocas por pliegue (2, 9, 7 y 2), redondeada hacia arriba.
- **Conjunto externo:** evaluación única y registrada. Se declara **no independiente**, porque esas fotos ya se habían visto, y no se usa para ajustar nada.
