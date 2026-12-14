#!/bin/bash
# Último experimento pre-registrado (05_diagnostico/PREREGISTRO_P2.md): entrenar en GPU y evaluar en CPU.
S="$(cd "$(dirname "$0")" && pwd)"
C="--arq mobilenetv3large --fondo 0.5 --particion particion_cv4_luz"
bash "$S/lanzar.sh" "E3_P2 $C --entrada R" "E8_P2 $C --entrada R --aug_captura" "E8N_P2 $C --entrada N --aug_captura"
bash "$S/evaluar.sh" E3_P2 E8_P2 E8N_P2
