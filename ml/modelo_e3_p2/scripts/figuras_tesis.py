"""Tablas y figuras del capítulo experimental (solo lee resultados ya calculados; no entrena ni evalúa de nuevo).
Salida: 06_tesis/tablas/*.csv y 06_tesis/figuras/*.png|jpg"""
import json
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from comun_nuevo import W  # noqa: E402
T, F = W / "06_tesis/tablas", W / "06_tesis/figuras"
CL = ["Pudricion Alta", "Pudricion leve", "Sano"]; CC = ["Pudrición alta", "Pudrición leve", "Sano"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
oof = pd.read_csv(W / "03_experimentos/cv/E3_P2/predicciones_fuera_de_pliegue.csv")
ext = pd.read_csv(W / "05_diagnostico/externo_por_origen_FINAL_E3_P2.csv")
mi = json.loads((W / "03_experimentos/cv/E3_P2/metricas.json").read_text(encoding="utf-8"))
me = json.loads((W / "04_evaluacion/final/FINAL_E3_P2/metricas_final.json").read_text(encoding="utf-8"))


def por_clase(df):
    y, p = df.clase_real, df.clase_predicha; f = []
    for c, cc in zip(CL, CC):
        tp = ((y == c) & (p == c)).sum(); pr = tp / max((p == c).sum(), 1); rc = tp / max((y == c).sum(), 1)
        f.append(dict(clase=cc, n=int((y == c).sum()), precision=round(pr, 3), recall=round(rc, 3), f1=round(2 * pr * rc / max(pr + rc, 1e-9), 3)))
    return pd.DataFrame(f)


def matriz(df):
    return pd.crosstab(pd.Categorical(df.clase_real, CL), pd.Categorical(df.clase_predicha, CL), dropna=False).values


# --- tablas de rendimiento
pi, pe = por_clase(oof), por_clase(ext)
pi.to_csv(T / "rendimiento_por_clase_interno_E3_P2.csv", index=False, encoding="utf-8-sig")
pe.to_csv(T / "rendimiento_por_clase_externo_E3_P2.csv", index=False, encoding="utf-8-sig")
for n, df in (("interna", oof), ("externa", ext)):
    pd.DataFrame(matriz(df), index=[f"real {c}" for c in CC], columns=[f"pred {c}" for c in CC]).to_csv(
        T / f"matriz_confusion_{n}_E3_P2.csv", encoding="utf-8-sig")
g = mi["C1_fuera_de_pliegue"]; x = me["externo"]
resumen = pd.DataFrame([
    dict(evaluacion="Interna: validación cruzada agrupada por tomas (P2), fotos no vistas", n=len(oof), exactitud=round(g["accuracy"], 3),
         f1_macro=round(g["f1_macro"], 3), ic95_f1=str([round(v, 3) for v in g["ic95_f1_macro"]]), ece=round(g["ece"], 3), brier=round(g["brier"], 3)),
    dict(evaluacion="Externa exploratoria (70 fotos, etiquetas provisionales, no independiente)", n=len(ext), exactitud=round(x["accuracy"], 3),
         f1_macro=round(x["f1_macro"], 3), ic95_f1=str([round(v, 3) for v in x["ic95_f1_macro"]]), ece=round(x["ece"], 3), brier=round(x["brier"], 3))])
resumen.to_csv(T / "resumen_interno_vs_externo_E3_P2.csv", index=False, encoding="utf-8-sig")
# pruebas controladas internas de E3_P2
ctl = pd.DataFrame([dict(prueba="C2 luz equiparada (exactitud balanceada leve/Sano oscuras)", valor=round(mi["C2_luz_equiparada"]["exactitud_balanceada"], 3),
                         detalle=f"recall leve oscura {mi['C2_luz_equiparada']['recall_leve']:.2f} (n={mi['C2_luz_equiparada']['n_leve']}); Sano oscura {mi['C2_luz_equiparada']['recall_sano']:.2f} (n={mi['C2_luz_equiparada']['n_sano']})")])
tab = pd.read_csv(W / "04_evaluacion/tabla_comparacion_cv.csv").set_index("experimento")
r = tab.loc["E3_P2"]
ctl = pd.concat([ctl, pd.DataFrame([
    dict(prueba="C3 estabilidad ante 8 fondos (misma predicción en todos)", valor=r.C3_estab, detalle="proporción de fotos"),
    dict(prueba="C3 sigue la clase del fondo donante", valor=r.C3_donante, detalle="umbral pre-registrado 0,10"),
    dict(prueba="C4 estabilidad ante re-iluminación", valor=r.C4_luz_estab, detalle=""),
    dict(prueba="C5 atribución Grad-CAM dentro del racimo", valor=r.C5_cam, detalle="fracción media"),
    dict(prueba="Confianza media con solo el fondo (racimo borrado)", valor=r.solo_fondo_conf, detalle="la escena aún aporta información")])])
ctl.to_csv(T / "pruebas_controladas_E3_P2.csv", index=False, encoding="utf-8-sig")
# comparación de experimentos (misma partición dentro de cada bloque)
cols = ["arq", "entrada", "fondo", "luz", "accuracy", "f1_macro", "ic95_f1", "recall_alta", "recall_leve", "recall_sano", "ece", "C2_luz", "C3_estab", "C3_donante", "C4_luz_estab", "C5_cam"]
t2 = tab[cols].copy(); t2.insert(0, "particion", ["P2" if i.endswith("_P2") else "P1" for i in t2.index])
t2.sort_values(["particion", "f1_macro"], ascending=[True, False]).to_csv(T / "comparacion_experimentos_cv.csv", encoding="utf-8-sig")
# --- errores internos por toma
oof["error"] = oof.clase_real != oof.clase_predicha
et = oof.groupby("toma").agg(clase=("clase_real", "first"), pliegue=("pliegue", "first"), n=("archivo", "size"), errores=("error", "sum"),
                             predicho_mas_frecuente_en_error=("clase_predicha", lambda s: s[oof.loc[s.index, "error"]].mode().iat[0] if oof.loc[s.index, "error"].any() else ""),
                             confianza_media_en_error=("confianza", lambda s: round(s[oof.loc[s.index, "error"]].mean(), 3) if oof.loc[s.index, "error"].any() else np.nan))
et["tasa_error"] = (et.errores / et.n).round(3)
et[et.errores > 0].sort_values("errores", ascending=False).to_csv(T / "errores_internos_por_toma_E3_P2.csv", encoding="utf-8-sig")
ext[~ext.acierto].sort_values("confianza", ascending=False).to_csv(T / "errores_externos_E3_P2.csv", index=False, encoding="utf-8-sig")
print("errores internos:", int(oof.error.sum()), "en", int((et.errores > 0).sum()), "de", len(et), "tomas;",
      "5 tomas con más errores:", et.sort_values("errores", ascending=False).head(5)[["errores", "n", "predicho_mas_frecuente_en_error"]].to_dict("index"))

# --- figura 1: matrices de confusión
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
for a, (tit, df) in zip(ax, (("Interna: validación cruzada agrupada (P2)\n1217 fotos no vistas por su modelo de pliegue", oof),
                             ("Externa exploratoria\n70 fotos, etiquetas provisionales", ext))):
    m = matriz(df); pc = m / m.sum(1, keepdims=True)
    a.imshow(pc, cmap="Greens", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{m[i, j]}\n{pc[i, j]:.0%}", ha="center", va="center", color="white" if pc[i, j] > .55 else "black", fontsize=9)
    a.set_xticks(range(3), CC, rotation=15); a.set_yticks(range(3), CC); a.set_xlabel("Clase predicha"); a.set_ylabel("Clase real"); a.set_title(tit, fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig1_matrices_confusion_E3_P2.png", dpi=180); plt.close(fig)

# --- figura 2: calibración
def curva(df, nb=8):
    c = df.confianza.values; ok = (df.clase_real == df.clase_predicha).values; b = np.linspace(1 / 3, 1, nb + 1)
    k = np.clip(np.digitize(c, b) - 1, 0, nb - 1)
    return [(c[k == i].mean(), ok[k == i].mean(), (k == i).sum()) for i in range(nb) if (k == i).sum() >= 3]
fig, a = plt.subplots(figsize=(4.6, 4.2))
a.plot([1 / 3, 1], [1 / 3, 1], ls="--", c="gray", lw=1, label="calibración perfecta")
for (n, df), col in zip((("Interna (P2)", oof), ("Externa exploratoria", ext)), ("#2f6b3b", "#c0392b")):
    cu = curva(df); a.plot([u[0] for u in cu], [u[1] for u in cu], "o-", c=col, label=f"{n}: ECE {(mi['C1_fuera_de_pliegue'] if 'Int' in n else me['externo'])['ece']:.2f}")
a.set_xlabel("Confianza de la clase predicha"); a.set_ylabel("Proporción de aciertos"); a.legend(fontsize=8); a.set_title("Calibración de E3_P2", fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig2_calibracion_E3_P2.png", dpi=180); plt.close(fig)

# --- figura 3: experimentos en P2 (misma partición) y pruebas controladas
p2 = tab.loc[["E3_P2", "E8_P2", "E8N_P2"]]
fig, a = plt.subplots(figsize=(7.5, 3.6)); w = .2; xs = np.arange(3)
for i, (c, lab) in enumerate((("f1_macro", "F1 macro"), ("C2_luz", "C2 luz equiparada"), ("C3_donante", "C3 sigue al fondo donante"), ("C5_cam", "C5 Grad-CAM en racimo"))):
    a.bar(xs + (i - 1.5) * w, p2[c], w, label=lab)
a.axhline(.8, c="gray", ls=":", lw=.8); a.axhline(.1, c="gray", ls=":", lw=.8)
a.set_xticks(xs, ["E3_P2\nrecorte", "E8_P2\nrecorte + aum. ESP32", "E8N_P2\nfondo neutro + aum."]); a.set_ylim(0, 1); a.legend(fontsize=7, ncol=2)
a.set_title("Experimentos con la partición P2 (mismas 1217 fotos y pliegues)", fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig3_experimentos_P2.png", dpi=180); plt.close(fig)

# --- figura 4: antiguo vs nuevo en las mismas 70 fotos
cmp = pd.read_csv(T / "comparacion_antiguo_nuevo_externo.csv")
fig, a = plt.subplots(figsize=(6.5, 3.4)); xs = np.arange(4)
def rec(col):
    v = [(cmp[cmp.clase_real == c][col] == c).mean() for c in CL]
    return v + [(cmp[col] == cmp.clase_real).mean()]
for i, (col, lab, cc) in enumerate((("antiguo_clase", "EfficientNetB0 antiguo", "#9a9a9a"), ("nuevo_clase", "MobileNetV3L E3_P2", "#2f6b3b"))):
    v = rec(col); a.bar(xs + (i - .5) * .36, v, .36, label=lab, color=cc)
    for xx, vv in zip(xs + (i - .5) * .36, v): a.text(xx, vv + .02, f"{vv:.2f}", ha="center", fontsize=7)
n = [int((cmp.clase_real == c).sum()) for c in CL]
a.set_xticks(xs, [f"Recall {c}\n(n={k})" for c, k in zip(CC, n)] + ["Exactitud\n(n=70)"]); a.set_ylim(0, 1.05); a.legend(fontsize=8)
a.set_title("Mismas 70 fotos externas (exploratorio, etiquetas provisionales)", fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig4_antiguo_vs_nuevo_externo.png", dpi=180); plt.close(fig)

# --- figura 5: las 16 fotos ESP32-CAM con la predicción de E3_P2 (paneles ya generados)
pan = W / "04_evaluacion/final/FINAL_E3_P2/paneles_externo"
esp = ext[ext.origen == "esp32"]
ims = []
for rr in esp.itertuples():
    f = next(pan.glob(f"*_{rr.image_id[:60]}.png"))
    im = cv2.imread(str(f)); h = 260; im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h)); ims.append(im)
wmax = max(i.shape[1] for i in ims); ims = [cv2.copyMakeBorder(i, 4, 4, 4, wmax - i.shape[1] + 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
if len(ims) % 2: ims.append(np.full_like(ims[0], 255))
cv2.imwrite(str(F / "fig5_esp32_16_fotos_E3_P2.jpg"), np.vstack([np.hstack(ims[i:i + 2]) for i in range(0, len(ims), 2)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
esp[["image_id", "resolucion", "clase_real", "clase_predicha", "confianza", "acierto", "calidad"] + [f"p_{c}" for c in CL]].to_csv(
    T / "esp32_16_fotos_E3_P2.csv", index=False, encoding="utf-8-sig")
print("figuras y tablas listas")
