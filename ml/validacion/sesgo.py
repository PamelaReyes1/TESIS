"""Análisis del sesgo hacia «Pudricion Alta» en fotos externas (sin etiquetas: observaciones y asociaciones).

Niveles de evidencia que se distinguen en las salidas:
* OBSERVACIÓN: distribución de clases predichas y de características.
* ASOCIACIÓN: correlación entre p(Alta) y características globales; acuerdo con un clasificador de atajo.
* HIPÓTESIS CAUSAL: solo se propone; requiere intervención (fotos controladas) para confirmarse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import comun as C

DIR = C.SALIDA / "15_etiquetado_externo" / "sesgo_alta"
FEATS = ["brillo", "contraste", "saturacion", "tono_medio", "r", "g", "b", "nitidez_laplaciano_640",
         "brillo_borde_fondo", "sat_borde_fondo", "frac_primer_plano_grabcut", "frac_bbox_primer_plano",
         "frac_pixeles_verde_uva", "megapixeles"]
ETQ = {"brillo": "Brillo (gris medio)", "contraste": "Contraste (sd gris)", "saturacion": "Saturación media",
       "tono_medio": "Tono medio (HSV)", "r": "R medio", "g": "G medio", "b": "B medio",
       "nitidez_laplaciano_640": "Nitidez (var. Laplaciano, 640 px)", "brillo_borde_fondo": "Brillo del borde (fondo)",
       "sat_borde_fondo": "Saturación del borde (fondo)", "frac_primer_plano_grabcut": "Fracción primer plano (escala)",
       "frac_bbox_primer_plano": "Fracción del recuadro del primer plano", "frac_pixeles_verde_uva": "Fracción de píxeles verde-uva",
       "megapixeles": "Resolución (MP)"}


def analizar():
    DIR.mkdir(parents=True, exist_ok=True)
    plt = C.plt_tesis()
    f = pd.read_csv(C.SALIDA / "15_etiquetado_externo/caracteristicas_visuales.csv")
    f = f[f.get("error").isna()] if "error" in f else f
    pv = pd.read_csv(C.carpeta(4) / "predicciones_externas_visual.csv").set_index("image_id")
    pm = pd.read_csv(C.carpeta(4) / "predicciones_externas_multimodal.csv")
    pm = pm[pm.escenario_ambiental == "IMPUTADA_media_train"].set_index("image_id")
    ext = f[f.origen.str.startswith("externa")].copy()
    ext["pred_visual"] = ext.image_id.map(pv.clase_predicha); ext["p_alta_visual"] = ext.image_id.map(pv["p_Pudricion Alta"])
    ext["pred_multimodal"] = ext.image_id.map(pm.clase_predicha); ext["p_alta_multimodal"] = ext.image_id.map(pm["p_Pudricion Alta"])
    ds = f[f.origen.str.startswith("dataset")].copy()
    res = {"nivel_evidencia": "observaciones y asociaciones; sin etiquetas verificadas",
           "n_externas": int(len(ext)), "n_muestra_dataset": int(len(ds))}
    # --- OBSERVACIÓN: medianas por origen
    med = f.groupby("origen")[FEATS].median().T
    med.to_csv(DIR / "medianas_caracteristicas_por_origen.csv", encoding="utf-8-sig")
    res["medianas"] = med.round(3).to_dict()
    # distancia estandarizada de cada externa al centroide de cada clase del dataset
    sc = StandardScaler().fit(ds[FEATS])
    Z = sc.transform(ext[FEATS]); cent = {c: sc.transform(ds[ds.origen == f"dataset_{c}"][FEATS]).mean(0) for c in C.CLASES}
    dist = np.stack([np.linalg.norm(Z - cent[c], axis=1) for c in C.CLASES], 1)
    ext["clase_centroide_mas_cercano"] = [C.CLASES[k] for k in dist.argmin(1)]
    res["externas_por_centroide_mas_cercano"] = ext.clase_centroide_mas_cercano.value_counts().to_dict()
    # --- ASOCIACIÓN 1: clasificador de ATAJO con características globales del dataset (no de la red)
    glob = ["brillo", "contraste", "saturacion", "tono_medio", "r", "g", "b", "brillo_borde_fondo", "sat_borde_fondo"]
    atajo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    atajo.fit(ds[glob], ds.origen.str.replace("dataset_", ""))
    ext["pred_atajo_global"] = atajo.predict(ext[glob])
    res["clasificador_atajo_global"] = {
        "variables": glob, "entrenado_con": "muestra del dataset (180 fotos, 60 por clase)",
        "acc_en_su_propia_muestra": float(atajo.score(ds[glob], ds.origen.str.replace("dataset_", ""))),
        "predicciones_en_externas": ext.pred_atajo_global.value_counts().to_dict(),
        "acuerdo_con_cnn_visual": float((ext.pred_atajo_global == ext.pred_visual).mean()),
        "acuerdo_con_cnn_multimodal": float((ext.pred_atajo_global == ext.pred_multimodal).mean()),
        "acuerdo_cnn_visual_vs_multimodal": float((ext.pred_visual == ext.pred_multimodal).mean())}
    # --- ASOCIACIÓN 2: correlación de p(Alta) con cada característica
    cor = []
    for k in FEATS:
        for clave in ("visual", "multimodal"):
            s = ext[[k, f"p_alta_{clave}"]].dropna()
            rho, p = spearmanr(s[k], s[f"p_alta_{clave}"])
            cor.append({"caracteristica": k, "modelo": clave, "spearman_rho": rho, "p_valor": p, "n": len(s)})
    cor = pd.DataFrame(cor)
    cor.to_csv(DIR / "correlacion_p_alta_vs_caracteristicas.csv", index=False, encoding="utf-8-sig")
    res["correlaciones_mas_fuertes_visual"] = (cor[cor.modelo == "visual"].assign(a=lambda d: d.spearman_rho.abs())
                                               .sort_values("a", ascending=False).head(6)
                                               [["caracteristica", "spearman_rho", "p_valor"]].round(4).to_dict(orient="records"))
    ext.to_csv(DIR / "externas_caracteristicas_y_predicciones.csv", index=False, encoding="utf-8-sig")
    # --- figuras de distribución
    orden = [f"dataset_{c}" for c in C.CLASES] + ["externa_B", "externa_C"]
    colores = {"dataset_Pudricion Alta": "#b2182b", "dataset_Pudricion leve": "#ef8a62", "dataset_Sano": "#1a9850",
               "externa_B": "#2166ac", "externa_C": "#762a83"}
    fig, axs = plt.subplots(4, 4, figsize=(17, 16)); axs = axs.ravel(); fig.subplots_adjust(hspace=.55, wspace=.3)
    for ax, k in zip(axs, FEATS):
        datos = [f[f.origen == o][k].dropna() for o in orden]
        bp = ax.boxplot(datos, tick_labels=[o.replace("dataset_", "DS ").replace("Pudricion ", "").replace("externa_", "Ext ") for o in orden],
                        patch_artist=True, showfliers=False)
        for patch, o in zip(bp["boxes"], orden):
            patch.set_facecolor(colores[o]); patch.set_alpha(.6)
        ax.set_title(ETQ[k], fontsize=9); ax.tick_params(axis="x", rotation=30, labelsize=7)
    for ax in axs[len(FEATS):]:
        ax.axis("off")
    fig.suptitle("Características globales: dataset (por clase) frente a fotos externas B y C — OBSERVACIÓN")
    C.guardar_fig(fig, DIR / "distribuciones_dataset_vs_externas.png")
    # dispersión brillo-saturación coloreada por predicción
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for ax, clave in zip(axs, ("visual", "multimodal")):
        for o in orden[:3]:
            s = f[f.origen == o]; ax.scatter(s.brillo, s.saturacion, s=12, c=colores[o], alpha=.5, label=o.replace("dataset_", "dataset "))
        for c, mk in zip(C.CLASES, ["X", "^", "o"]):
            s = ext[ext[f"pred_{clave}"] == c]
            ax.scatter(s.brillo, s.saturacion, s=28, marker=mk, facecolors="none", edgecolors=colores[f"dataset_{c}"],
                       label=f"externa → {c}")
        ax.set(xlabel="Brillo medio", ylabel="Saturación media", title=f"{C.NOMBRE[clave]}: externas según clase predicha")
        ax.legend(fontsize=7)
    C.guardar_fig(fig, DIR / "brillo_saturacion_externas_vs_dataset.png")
    # ejemplos: externas → Alta con mayor confianza junto a fotos Alta del dataset
    top = ext[ext.pred_visual == "Pudricion Alta"].sort_values("p_alta_visual", ascending=False).head(8)
    amp = pd.read_csv(C.SALIDA / "15_etiquetado_externo/manifiesto_externo_ampliado.csv").set_index("image_id")
    dsA = pd.read_csv(C.SALIDA / "15_etiquetado_externo/caracteristicas_visuales.csv")
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    rutasA = df[df.class_label == "Pudricion Alta"].image_path.iloc[::80].head(4).tolist()
    rutasS = df[df.class_label == "Sano"].image_path.iloc[::80].head(4).tolist()
    fig, axs = plt.subplots(2, 8, figsize=(20, 5.4))
    for ax, (_, r) in zip(axs[0], top.iterrows()):
        ax.imshow(C.cargar_rgb(amp.loc[r.image_id, "image_path"])); ax.set_title(f"Ext {r.image_id[-14:]}\np(Alta)={r.p_alta_visual:.2f}", fontsize=7)
    for ax, (ruta, t) in zip(axs[1], [(p, "DS Alta") for p in rutasA] + [(p, "DS Sano") for p in rutasS]):
        ax.imshow(C.cargar_rgb(ruta)); ax.set_title(t, fontsize=8)
    for ax in axs.ravel():
        ax.axis("off")
    fig.suptitle("Arriba: externas clasificadas como Alta con más confianza (etiqueta NO verificada). Abajo: fotos del dataset")
    C.guardar_fig(fig, DIR / "ejemplos_externas_alta_vs_dataset.png")
    # Grad-CAM externas (si existe)
    for clave in ("visual", "multimodal"):
        g = DIR / f"gradcam_oclusion_externas_{clave}.csv"
        if g.exists():
            d = pd.read_csv(g)
            res[f"gradcam_externas_{clave}"] = d.groupby("clase_predicha")[
                ["area_primer_plano_frac", "gradcam_en_primer_plano_frac", "oclusion_en_primer_plano_frac"]].median().round(3).to_dict()
    C.a_json(res, DIR / "resumen_sesgo_alta.json")
    return res
