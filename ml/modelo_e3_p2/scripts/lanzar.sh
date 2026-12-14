#!/bin/bash
# Uso: lanzar.sh "<nombre> <args>" ...   Cada experimento escribe su log; continúa aunque uno falle.
W="${UVAS_E3P2_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"; S="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
mkdir -p "$W/03_experimentos/logs"
for e in "$@"; do
  set -- $e; n=$1; shift
  echo "$(date +%T) INICIO $n" >> "$W/03_experimentos/logs/progreso.txt"
  $PY -u "$S/entrenar_cv.py" --nombre "$n" "$@" > "$W/03_experimentos/logs/$n.log" 2>&1
  echo "$(date +%T) FIN $n (codigo $?) $(grep -h '^pliegue' "$W/03_experimentos/logs/$n.log" | tr '\n' ' ')" >> "$W/03_experimentos/logs/progreso.txt"
done
