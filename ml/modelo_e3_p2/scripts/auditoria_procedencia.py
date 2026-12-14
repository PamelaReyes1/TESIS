"""Auditoría de procedencia de las 1217 fotos y de contaminación entre pliegues de la partición P2 (modelo E3_P2).
Solo lee; no mueve ni borra nada."""
import json, os, re
from pathlib import Path
import cv2, numpy as np, pandas as pd
from comun_nuevo import W  # noqa: E402
from comun_nuevo import PT  # noqa: E402
D = PT / "dataset"
inv = pd.read_csv(W / "00_auditoria/inventario_dataset.csv")
p2 = pd.read_csv(W / "01_particiones/particion_cv4_luz.csv")[["archivo", "pliegue", "excluida", "oscura"]]
df = inv.merge(p2, on="archivo"); usa = df[df.excluida.isna()].copy()
ext = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); ext = ext[ext.incluida]
r = {}
# 1. archivos en disco frente al inventario
disco = sorted(str(p.relative_to(D)) for p in D.rglob("*") if p.is_file())
r["archivos_en_carpeta_dataset"] = len(disco)
r["extensiones"] = pd.Series([Path(x).suffix.lower() for x in disco]).value_counts().to_dict()
r["subcarpetas"] = pd.Series([Path(x).parts[0] for x in disco]).value_counts().to_dict()
r["inventariadas"] = len(inv); r["excluidas"] = df[df.excluida.notna()].groupby("excluida").size().to_dict()
r["usadas_en_E3_P2"] = len(usa)
patron = re.compile(r"^uva_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d+\.jpg$")
r["nombres_con_patron_de_captura"] = int(inv.archivo.map(lambda a: bool(patron.match(a))).sum())
r["nombres_con_indicios_de_aumento"] = inv.archivo[inv.archivo.str.contains("aug|rot|flip|copy|copia|_\\(\\d\\)", case=False, regex=True)].tolist()
r["resoluciones"] = inv.groupby(["ancho", "alto"]).size().rename(lambda t: f"{t[0]}x{t[1]}").to_dict() if False else \
    {f"{a}x{b}": int(n) for (a, b), n in inv.groupby(["ancho", "alto"]).size().items()}
r["sha256_duplicados_exactos"] = int(inv.sha256.duplicated().sum())
# intervalo entre capturas
inv["t"] = pd.to_datetime(inv.fecha_hora)
r["sesiones"] = {c: dict(n=int(len(g)), inicio=str(g.t.min()), fin=str(g.t.max()), tomas=int(g.toma.nunique()),
                         intervalo_mediano_s=float(g.sort_values("t").t.diff().dt.total_seconds().median()))
                 for c, g in inv.groupby("clase")}
# 2. casi duplicados por pHash
H = np.array([[int(c, 16) >> s & 1 for c in h for s in (3, 2, 1, 0)] for h in usa.phash], np.uint8)
dist = (H[:, None, :] != H[None, :, :]).sum(-1)
pl, cl, tm = usa.pliegue.values, usa.clase.values, usa.toma.values
iu = np.triu_indices(len(usa), 1)
d = dist[iu]; mismo_pl = pl[iu[0]] == pl[iu[1]]; misma_toma = tm[iu[0]] == tm[iu[1]]
for u in (0, 4, 8):
    s = d <= u
    r[f"pares_phash_le{u}"] = dict(total=int(s.sum()), misma_toma=int((s & misma_toma).sum()),
                                   otra_toma_mismo_pliegue=int((s & ~misma_toma & mismo_pl).sum()),
                                   entre_pliegues=int((s & ~mismo_pl).sum()),
                                   entre_pliegues_y_clases=int((s & ~mismo_pl & (cl[iu[0]] != cl[iu[1]])).sum()))
# pares entre pliegues más parecidos, para revisión visual
cand = np.where(~mismo_pl & (d <= 4))[0]
ej = sorted(cand, key=lambda k: d[k])[:12]
r["ejemplos_pares_entre_pliegues"] = [dict(a=usa.archivo.iloc[iu[0][k]], toma_a=tm[iu[0][k]], b=usa.archivo.iloc[iu[1][k]], toma_b=tm[iu[1][k]], dist=int(d[k])) for k in ej]
# 3. cada toma en un único pliegue; tomas contiguas en pliegues distintos (posible mismo racimo físico)
r["toma_en_un_solo_pliegue"] = bool((usa.groupby("toma").pliegue.nunique() == 1).all())
t = usa.groupby("toma").agg(clase=("clase", "first"), pliegue=("pliegue", "first"), ini=("fecha_hora", "min")).sort_values("ini")
fr = 0
for c, g in t.groupby("clase"):
    fr += int((g.pliegue.values[1:] != g.pliegue.values[:-1]).sum())
r["fronteras_entre_tomas_consecutivas_de_pliegue_distinto"] = fr
# 4. externas frente al dataset
he = []
for ruta in ext.ruta:
    im = cv2.imread(ruta); g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
    dc = cv2.dct(g)[:8, :8]; b = (dc > np.median(dc)).flatten().astype(np.uint8); he.append(b)
he = np.array(he)
# pHash del inventario usa el mismo esquema? se recalcula para el dataset con el mismo método para comparar
hd = []
for ruta in usa.ruta:
    im = cv2.imread(ruta); g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
    dc = cv2.dct(g)[:8, :8]; hd.append((dc > np.median(dc)).flatten().astype(np.uint8))
hd = np.array(hd); de = (he[:, None, :] != hd[None, :, :]).sum(-1)
r["externas"] = dict(n=len(ext), sha256_compartidos_con_dataset=int(ext.sha256.isin(inv.sha256).sum()),
                     distancia_phash_minima_al_dataset=int(de.min()), externas_con_distancia_le8=int((de.min(1) <= 8).sum()))
# 5. banco de fondos
r["banco_fondos"] = "120 recortes: mesas vacías (mediana enmascarada de 1 foto por toma de cada sesión, todas las tomas) + fondos sintéticos; no contiene uvas ni fotos externas"
(W / "06_tesis/auditoria_procedencia.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps(r, indent=1, ensure_ascii=False, default=str))
