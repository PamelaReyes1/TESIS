"""Particiones del modelo nuevo (se fijan ANTES de entrenar). Unidad mínima: la toma (disposición del racimo).
Validación cruzada agrupada de 4 pliegues: cada pliegue = un bloque contiguo de tomas de CADA clase.
Pudrición alta: los bloques siguen los racimos visualmente distintos (T001-T007, T008+T010-T011, T009, T012)."""
import hashlib, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from comun_nuevo import W  # noqa: E402
inv = pd.read_csv(W / "00_auditoria/inventario_dataset.csv")
msk = pd.read_csv(W / "02_mascaras/indice_mascaras.csv")
df = inv.merge(msk[["archivo", "frac_mascara2", "quitado_por_fondo", "caja"]], on="archivo")
# --- iluminación: brillo del racimo (dentro de la máscara v2) y de la mesa (fuera)
br_r, br_f, wb = [], [], []
for r in df.itertuples():
    im = cv2.imread(r.ruta); m = cv2.imread(str(W / "02_mascaras/png2" / (Path(r.archivo).stem + ".png")), 0) > 0
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    br_r.append(float(g[m].mean()) if m.any() else np.nan); br_f.append(float(g[~m].mean()))
    f = im[~m].reshape(-1, 3).mean(0); wb.append(float(f[0] / max(f[2], 1)))      # azul/rojo de la mesa (temperatura de color)
df["brillo_racimo"], df["brillo_mesa"], df["azul_rojo_mesa"] = br_r, br_f, wb
# --- exclusiones (se conservan en el inventario)
df["excluida"] = ""
df.loc[df.toma == "A_T010", "excluida"] = "mano en la escena (objeto extraño)"
df["mascara_fiable"] = df.frac_mascara2.between(.02, .6) & (df.quitado_por_fondo < .5)
# --- pliegues
asig = {}
alta = {"A_T001": 4, "A_T002": 4, "A_T003": 4, "A_T004": 4, "A_T005": 4, "A_T006": 4, "A_T007": 4,
        "A_T008": 3, "A_T010": 3, "A_T011": 3, "A_T009": 2, "A_T012": 1}
asig.update(alta)
for c in ("Pudricion leve", "Sano"):
    t = df[df.clase == c].groupby("toma", sort=True).size(); cum = t.cumsum() / t.sum()
    for toma, q in cum.items():
        asig[toma] = min(4, int((q - t[toma] / t.sum() / 2) * 4) + 1)
df["pliegue"] = df.toma.map(asig)
df.to_csv(W / "01_particiones/particion_cv4.csv", index=False, encoding="utf-8-sig")
usa = df[df.excluida == ""]
tab = usa.groupby(["pliegue", "clase"]).size().unstack()
tom = usa.groupby(["pliegue", "clase"]).toma.nunique().unstack()
ilu = df.groupby("toma").agg(clase=("clase", "first"), pliegue=("pliegue", "first"), n=("archivo", "size"), ini=("fecha_hora", "first"),
                             brillo_racimo=("brillo_racimo", "median"), brillo_mesa=("brillo_mesa", "median"),
                             azul_rojo_mesa=("azul_rojo_mesa", "median"), mascara_fiable=("mascara_fiable", "mean")).round(3)
ilu.to_csv(W / "00_auditoria/iluminacion_por_toma.csv", encoding="utf-8-sig")
# huella de la partición
h = hashlib.sha256(df[["archivo", "pliegue", "excluida"]].to_csv(index=False).encode()).hexdigest()
res = dict(sha256_particion=h, fotos_por_pliegue_y_clase=tab.to_dict(), tomas_por_pliegue_y_clase=tom.to_dict(),
           excluidas=df[df.excluida != ""].groupby("excluida").size().to_dict(),
           mascaras_fiables=df.groupby("clase").mascara_fiable.mean().round(3).to_dict(),
           brillo_por_clase=df.groupby("clase")[["brillo_racimo", "brillo_mesa", "azul_rojo_mesa"]].median().round(2).to_dict("index"),
           tomas_por_pliegue={int(k): sorted(v) for k, v in df.groupby("pliegue").toma.unique().items()})
(W / "01_particiones/particion_cv4.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(tab); print(tom); print(json.dumps({k: res[k] for k in ("excluidas", "mascaras_fiables", "brillo_por_clase", "sha256_particion")}, indent=1, ensure_ascii=False))
print(ilu.sort_values(["clase", "ini"]).to_string())
