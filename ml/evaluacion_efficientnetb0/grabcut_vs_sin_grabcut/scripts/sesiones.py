"""¿Cada clase se fotografió en sesiones distintas? (posible atajo fondo/sesión)."""
import csv, re
from collections import defaultdict, Counter
from datetime import datetime
import os  # noqa: E402
A = os.environ["UVAS_AUDITORIA_DIR"]
inv = list(csv.DictReader(open(f"{A}/inventario_original.csv", encoding="utf-8-sig")))
ses = defaultdict(Counter)
brillo = defaultdict(list)
for r in inv:
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})", r["ruta_original"])
    if not m:
        ses[r["clase"]]["sin_fecha"] += 1
        continue
    ses[r["clase"]][f"{m.group(1)} {m.group(2)}h"] += 1
    brillo[r["clase"]].append(float(r["brillo_promedio"]))
for c, v in ses.items():
    print(c, "| bloques de hora:", len(v), "|", dict(sorted(v.items())))
allh = defaultdict(set)
for c, v in ses.items():
    for k in v:
        allh[k].add(c)
print("bloques de una hora compartidos por >1 clase:", {k: sorted(v) for k, v in allh.items() if len(v) > 1})
import statistics as st
for c, b in brillo.items():
    print(c, "brillo medio", round(st.mean(b), 1), "mediana", round(st.median(b), 1))
